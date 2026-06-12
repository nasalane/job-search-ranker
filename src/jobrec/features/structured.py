"""Structured (query, job) features fed to the learned ranker.

Deliberately *excludes* the candidate's standardized category/family — the
quantity the relevance label is anchored on — so the ranker must recover fit
from observable signals (retrieval scores, skill overlap, seniority, location,
recency, ...). These same features power the explanation layer.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .skills import SkillIndex
from ..rank.retrievers import tokenize

# Ordered feature names — this list defines the model's input layout and the
# labels used in SHAP / natural-language explanations.
FEATURE_NAMES = [
    "bm25_score", "bm25_rr", "dense_score", "dense_rr", "hybrid_score",
    "skill_overlap", "skill_jaccard", "skill_weighted",
    "n_query_skills", "n_job_skills", "title_overlap",
    "seniority_diff", "seniority_job",
    "location_match", "country_match", "remote_match",
    "salary_norm", "salary_meets", "recency", "no_degree",
]

# Human-readable phrasing used by the NL explainer.
FEATURE_LABELS = {
    "bm25_score": "keyword match", "dense_score": "semantic similarity",
    "hybrid_score": "overall text match",
    "skill_overlap": "shared skills", "skill_jaccard": "skill set similarity",
    "skill_weighted": "coverage of your key skills",
    "title_overlap": "title match", "seniority_diff": "seniority fit",
    "location_match": "location match", "country_match": "country match",
    "remote_match": "remote match", "salary_meets": "meets salary expectation",
    "recency": "posting freshness", "no_degree": "no degree required",
}


@dataclass
class FeatureContext:
    """Corpus-derived arrays, indexed by job_id (== corpus row position)."""
    skill_index: SkillIndex
    seniority: np.ndarray
    remote: np.ndarray
    salary: np.ndarray
    salary_med: float
    salary_scale: float
    location: np.ndarray
    country: np.ndarray
    title_tokens: list[set]
    age_days: np.ndarray
    age_scale: float
    no_degree: np.ndarray
    n_job_skills: np.ndarray

    @classmethod
    def build(cls, corpus: pd.DataFrame, skill_index: SkillIndex | None = None) -> "FeatureContext":
        skill_index = skill_index or SkillIndex.build(list(corpus["skills"]))
        salary = corpus["salary"].to_numpy().astype(float)
        finite = salary[np.isfinite(salary)]
        salary_med = float(np.median(finite)) if finite.size else 0.0
        salary_scale = float(np.percentile(finite, 90)) if finite.size else 1.0
        dates = pd.to_datetime(corpus["posted_date"], errors="coerce")
        ref = dates.max()
        age = (ref - dates).dt.days.to_numpy().astype(float)
        age_med = np.nanmedian(age) if np.isfinite(age).any() else 0.0
        age = np.where(np.isfinite(age), age, age_med)
        return cls(
            skill_index=skill_index,
            seniority=corpus["seniority"].to_numpy().astype(float),
            remote=corpus["remote"].to_numpy().astype(bool),
            salary=salary, salary_med=salary_med, salary_scale=salary_scale or 1.0,
            location=corpus["location"].str.lower().to_numpy(),
            country=corpus["country"].str.lower().to_numpy(),
            title_tokens=[set(tokenize(t)) for t in corpus["title"]],
            age_days=age, age_scale=float(age.max() or 1.0),
            no_degree=corpus["no_degree"].to_numpy().astype(float),
            n_job_skills=skill_index.job_counts,
        )


class FeatureBuilder:
    def __init__(self, ctx: FeatureContext):
        self.ctx = ctx

    def build(self, query, job_ids: list[int],
              subscores: dict[str, dict[int, float]]) -> np.ndarray:
        """Return an (n_candidates, n_features) matrix for one query."""
        ctx = self.ctx
        ids = np.asarray(job_ids, dtype=int)
        n = len(ids)

        bm25 = subscores.get("bm25", {})
        dense = subscores.get("dense", {})
        hybrid = subscores.get("hybrid", {})

        def ranks(d):
            order = sorted(d, key=lambda j: -d[j])
            return {j: r for r, j in enumerate(order)}
        bm_rank, de_rank = ranks(bm25), ranks(dense)

        # Skill features over the full corpus, then sliced to candidates.
        jac_all = ctx.skill_index.jaccard(query.skills)
        ovl_all = ctx.skill_index.overlap_counts(query.skills)
        wovl_all = ctx.skill_index.weighted_overlap(query.skills)
        n_qsk = len([s for s in set(query.skills) if s in ctx.skill_index.vocab])

        qtok = set(tokenize(query.query_text))
        loc_pref = query.location.lower().split(",")[0] if query.location else ""
        ctry_pref = query.country.lower() if query.country else ""

        X = np.zeros((n, len(FEATURE_NAMES)), dtype=np.float32)
        for r, jid in enumerate(ids):
            title_ov = (len(qtok & ctx.title_tokens[jid]) / len(qtok | ctx.title_tokens[jid])
                        if qtok and ctx.title_tokens[jid] else 0.0)
            loc_match = 1.0 if loc_pref and loc_pref in ctx.location[jid] else 0.0
            ctry_match = 1.0 if ctry_pref and ctry_pref == ctx.country[jid] else 0.0
            if query.remote is True:
                rem = 1.0 if ctx.remote[jid] else 0.0
            else:
                rem = 0.0
            sal = ctx.salary[jid]
            sal_norm = (sal if np.isfinite(sal) else ctx.salary_med) / ctx.salary_scale
            sal_meets = (1.0 if query.min_salary and np.isfinite(sal)
                         and sal >= query.min_salary else 0.0)
            X[r] = [
                bm25.get(jid, 0.0), 1.0 / (bm_rank.get(jid, 10**6) + 1),
                dense.get(jid, 0.0), 1.0 / (de_rank.get(jid, 10**6) + 1),
                hybrid.get(jid, 0.0),
                ovl_all[jid], jac_all[jid], wovl_all[jid],
                n_qsk, ctx.n_job_skills[jid], title_ov,
                abs(ctx.seniority[jid] - query.seniority), ctx.seniority[jid],
                loc_match, ctry_match, rem,
                sal_norm, sal_meets,
                1.0 - ctx.age_days[jid] / ctx.age_scale, ctx.no_degree[jid],
            ]
        return X
