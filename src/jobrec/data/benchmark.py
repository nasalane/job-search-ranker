"""Build the evaluation benchmark: queries + graded ground-truth relevance.

Two query types are generated:
  * ``profile`` — a user persona (desired role, skill set, location, seniority,
    remote/salary prefs). Models the recommendation task.
  * ``text``    — a free-text search string of mixed difficulty. Models search.

Ground truth is a transparent **utility model** (see ``RelevanceModel``):

    gate    = 1.0 (same standardized category) | 0.4 (same role family) | 0.0
    quality = weighted blend of skill Jaccard, location, seniority, salary fit
    utility = gate * (0.5 + 0.5 * quality)          # in [0, 1]
    grade   = bucketed utility in {0, 1, 2, 3}, with a minimum-quality gate

Crucially, the candidate's *category/family* — the dominant term in the label —
is **never exposed to the ranker as a feature**. The system must recover it from
text + skills + structured signals, so category-anchored relevance is leak-free.
The skill/location/seniority terms overlap with model features by construction;
we audit that coupling with feature ablations and with text-only baselines
(BM25 / dense) that cannot see any structured signal. See EVAL_PROTOCOL.md.
"""
from __future__ import annotations

import pickle
import random
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from ..config import CFG
from ..features.skills import SkillIndex

# Fit weights. Skill fit dominates so relevance is *selective* (a small set of
# genuinely-matching jobs) rather than "the whole role family". Location /
# seniority / salary act as bonuses that are 0 when the user states no
# preference, so they never inflate relevance on their own.
W_SKILL, W_LOC, W_SEN, W_SAL = 0.90, 0.06, 0.02, 0.02
GRADE_THRESHOLDS = (0.70, 0.55, 0.40)  # utility -> grades 3, 2, 1 (else 0)

ROLE_PHRASES = {
    "Data Analyst": "data analyst",
    "Senior Data Analyst": "senior data analyst",
    "Business Analyst": "business analyst",
    "Data Scientist": "data scientist",
    "Senior Data Scientist": "senior data scientist",
    "Machine Learning Engineer": "machine learning engineer",
    "Data Engineer": "data engineer",
    "Senior Data Engineer": "senior data engineer",
    "Cloud Engineer": "cloud engineer",
    "Software Engineer": "software engineer",
}
SENIORITY_WORDS = {0: "intern", 1: "junior", 2: "", 3: "senior", 4: "lead",
                   5: "principal", 6: "director"}


@dataclass
class Query:
    qid: str
    qtype: str                       # "profile" | "text"
    query_text: str                  # consumed by retrievers
    skills: list[str] = field(default_factory=list)
    location: str = ""
    country: str = ""
    remote: bool | None = None
    seniority: int = 2
    min_salary: float | None = None
    target_category: str = ""        # GOLD metadata — not a model feature
    target_family: str = ""
    relevant: dict[int, int] = field(default_factory=dict)  # job_id -> grade

    def to_record(self) -> dict:
        d = asdict(self)
        d["relevant"] = {int(k): int(v) for k, v in self.relevant.items()}
        return d


class RelevanceModel:
    """Vectorized utility -> graded relevance over the whole corpus."""

    def __init__(self, corpus: pd.DataFrame, skill_index: SkillIndex):
        self.corpus = corpus
        self.skills = skill_index
        self.category = corpus["category"].to_numpy()
        self.family = corpus["family"].to_numpy()
        self.seniority = corpus["seniority"].to_numpy().astype(float)
        self.remote = corpus["remote"].to_numpy().astype(bool)
        self.salary = corpus["salary"].to_numpy().astype(float)
        self.loc = corpus["location"].str.lower().to_numpy()
        self.ctry = corpus["country"].str.lower().to_numpy()

    def _location_bonus(self, q: Query) -> np.ndarray:
        """0 when the user states no location/remote preference (a bonus only)."""
        if q.remote is True:
            return self.remote.astype(np.float32)
        if q.location:
            loc = q.location.lower().split(",")[0]
            m = np.array([loc in x for x in self.loc], dtype=np.float32)
            if q.country:
                same_ctry = (self.ctry == q.country.lower()).astype(np.float32)
                m = np.maximum(m, 0.4 * same_ctry)
            return m
        return np.zeros(len(self.category), dtype=np.float32)

    def compute(self, q: Query) -> np.ndarray:
        gate = np.where(self.category == q.target_category, 1.0,
                        np.where(self.family == q.target_family, 0.5, 0.0)).astype(np.float32)

        # Fraction of the user's (IDF-weighted) skills present in each job.
        skill = self.skills.weighted_overlap(q.skills)
        loc = self._location_bonus(q)
        sen = 1.0 - np.minimum(1.0, np.abs(self.seniority - q.seniority) / 3.0)
        if q.min_salary:
            sal = np.where(np.isnan(self.salary), 0.0,
                           (self.salary >= q.min_salary).astype(np.float32))
        else:
            sal = np.zeros(len(self.category), dtype=np.float32)

        fit = W_SKILL * skill + W_LOC * loc + W_SEN * sen + W_SAL * sal
        utility = gate * fit

        grade = np.zeros(len(self.category), dtype=np.int8)
        t3, t2, t1 = GRADE_THRESHOLDS
        grade[utility >= t1] = 1
        grade[utility >= t2] = 2
        grade[utility >= t3] = 3
        return grade


# --------------------------------------------------------------------------- #
# Query generation
# --------------------------------------------------------------------------- #
def _category_skill_pools(corpus: pd.DataFrame) -> dict[str, list[tuple[str, int]]]:
    pools: dict[str, list[tuple[str, int]]] = {}
    for cat, grp in corpus.groupby("category"):
        counts: dict[str, int] = {}
        for sk in grp["skills"]:
            for s in sk:
                counts[s] = counts.get(s, 0) + 1
        pools[cat] = sorted(counts.items(), key=lambda x: -x[1])[:40]
    return pools


def _sample_skills(pool: list[tuple[str, int]], rng: random.Random, k: int) -> list[str]:
    names = [s for s, _ in pool]
    weights = [c for _, c in pool]
    k = min(k, len(names))
    chosen: list[str] = []
    names, weights = list(names), list(weights)
    for _ in range(k):
        if not names:
            break
        i = rng.choices(range(len(names)), weights=weights, k=1)[0]
        chosen.append(names.pop(i))
        weights.pop(i)
    return chosen


def _make_profile(qid: str, cat: str, family_of, pools, corpus, rng) -> Query:
    skills = _sample_skills(pools[cat], rng, rng.randint(4, 8))
    seniority = 3 if "Senior" in cat else rng.choice([1, 2, 2, 3])
    remote = True if rng.random() < 0.25 else None
    location, country = "", ""
    if remote is None and rng.random() < 0.6:
        sample = corpus[corpus["category"] == cat].sample(1, random_state=rng.randint(0, 1 << 30)).iloc[0]
        location, country = sample["location"], sample["country"]
    min_salary = None
    cat_sal = corpus.loc[corpus["category"] == cat, "salary"].dropna()
    if len(cat_sal) > 20 and rng.random() < 0.4:
        min_salary = float(np.percentile(cat_sal, 40))
    role = ROLE_PHRASES[cat]
    query_text = f"{role} " + " ".join(skills[:3])
    return Query(qid=qid, qtype="profile", query_text=query_text, skills=skills,
                 location=location, country=country, remote=remote,
                 seniority=seniority, min_salary=min_salary,
                 target_category=cat, target_family=family_of(cat))


def _make_text_query(qid: str, cat: str, family_of, pools, corpus, rng) -> Query:
    skills = _sample_skills(pools[cat], rng, rng.randint(2, 5))
    role = ROLE_PHRASES[cat]
    seniority = 3 if "Senior" in cat else rng.choice([1, 2, 2, 3])
    remote = True if rng.random() < 0.2 else None
    location, country = "", ""
    template = rng.choice(["role_skills", "skills_only", "senior_role_loc", "remote_role"])
    if template == "role_skills":
        query_text = f"{role} " + " ".join(skills[:2])
    elif template == "skills_only":            # hardest: no role stated
        query_text = " ".join(skills) + " jobs"
    elif template == "senior_role_loc":
        sample = corpus[corpus["category"] == cat].sample(1, random_state=rng.randint(0, 1 << 30)).iloc[0]
        location, country = sample["location"], sample["country"]
        sw = SENIORITY_WORDS.get(seniority, "")
        query_text = f"{sw} {role} in {location} " + " ".join(skills[:1])
    else:
        remote = True
        query_text = f"remote {role} " + " ".join(skills[:2])
    return Query(qid=qid, qtype="text", query_text=query_text.strip(), skills=skills,
                 location=location, country=country, remote=remote,
                 seniority=seniority, min_salary=None,
                 target_category=cat, target_family=family_of(cat))


def _benchmark_path() -> Path:
    return CFG.get_path("processed_dir") / "benchmark.pkl"


def load_benchmark() -> dict:
    """Load the benchmark, reconstructing Query objects from plain records."""
    with open(_benchmark_path(), "rb") as fh:
        raw = pickle.load(fh)
    queries = {qid: Query(**rec) for qid, rec in raw["queries"].items()}
    return {"queries": queries, "split": raw["split"], "skill_index": raw["skill_index"]}


def build_benchmark(corpus: pd.DataFrame | None = None, force: bool = False):
    out = _benchmark_path()
    if out.exists() and not force:
        return load_benchmark()

    from .load import build_corpus
    from .taxonomy import family_of

    if corpus is None:
        corpus = build_corpus()
    rng = random.Random(CFG["seed"])
    np.random.seed(CFG["seed"])

    skill_index = SkillIndex.build(list(corpus["skills"]))
    relmodel = RelevanceModel(corpus, skill_index)
    pools = _category_skill_pools(corpus)
    categories = sorted(ROLE_PHRASES)

    n_prof = CFG.benchmark["n_profile_queries"]
    n_text = CFG.benchmark["n_text_queries"]
    queries: list[Query] = []

    for i in range(n_prof):
        cat = categories[i % len(categories)] if i < len(categories) else rng.choice(categories)
        queries.append(_make_profile(f"p{i:04d}", cat, family_of, pools, corpus, rng))
    for i in range(n_text):
        cat = rng.choice(categories)
        queries.append(_make_text_query(f"t{i:04d}", cat, family_of, pools, corpus, rng))

    # Compute graded relevance against the full corpus (no pooling bias).
    job_ids = corpus["job_id"].to_numpy()
    n_rel = []
    for q in queries:
        grades = relmodel.compute(q)
        nz = np.nonzero(grades)[0]
        q.relevant = {int(job_ids[i]): int(grades[i]) for i in nz}
        n_rel.append(len(nz))

    # Deterministic train/test split (stratified by qtype).
    rng2 = random.Random(CFG["seed"] + 1)
    test_frac = CFG.benchmark["test_size"]
    split = {"train": [], "test": []}
    for qt in ("profile", "text"):
        ids = [q.qid for q in queries if q.qtype == qt]
        rng2.shuffle(ids)
        cut = int(len(ids) * (1 - test_frac))
        split["train"] += ids[:cut]
        split["test"] += ids[cut:]

    bench = {
        "queries": {q.qid: q.to_record() for q in queries},
        "split": split,
        "skill_index": skill_index,
    }
    with open(out, "wb") as fh:
        pickle.dump(bench, fh)

    n_rel = np.array(n_rel)
    print(f"[benchmark] {len(queries)} queries "
          f"({n_prof} profile / {n_text} text)")
    print(f"[benchmark] relevant-set size: "
          f"min={n_rel.min()} median={int(np.median(n_rel))} "
          f"mean={n_rel.mean():.0f} max={n_rel.max()} "
          f"(#queries with 0 relevant: {(n_rel == 0).sum()})")
    print(f"[benchmark] train={len(split['train'])} test={len(split['test'])}")
    return load_benchmark()


if __name__ == "__main__":
    build_benchmark(force=True)
