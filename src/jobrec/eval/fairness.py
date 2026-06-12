"""Fairness audit for the recommender.

Job recommendation is a legally-sensitive domain (e.g. EEOC guidance, NYC Local
Law 144 on automated employment decision tools), so a credible system has to
report *who it works well for* and *what it over-exposes* — not just average
accuracy. We audit three complementary axes:

1. **Quality-of-service fairness (consumer side)** — is ranking quality (NDCG@k,
   hit@k) equal across user segments? We segment by query type, target role, and
   seniority band. Seniority is used as a transparent **proxy for age**, a
   protected attribute, since the data carries no real demographics.

2. **Disparate impact (four-fifths rule)** — treating "received ≥1 ideal
   (grade-3) job in the top-k" as a positive outcome, is the selection rate
   across the seniority groups within the 80% ratio the EEOC uses as a screen?

3. **Provider-side exposure fairness** — do recommendations over-expose large
   employers and starve the long tail? We tier employers by posting volume and
   compare each tier's exposure share to its availability share.

All numbers are descriptive audits, not guarantees; the point is that the system
*measures* these and surfaces disparities.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from ..config import CFG
from . import metrics as M


def seniority_band(level: int) -> str:
    return "junior" if level <= 1 else ("mid" if level == 2 else "senior")


def _group_stats(df: pd.DataFrame, by: str, metric: str) -> dict:
    g = df.groupby(by)[metric].agg(["mean", "count"])
    groups = {str(k): {"mean": float(v["mean"]), "n": int(v["count"])}
              for k, v in g.iterrows()}
    means = [v["mean"] for v in groups.values()]
    gap = float(max(means) - min(means)) if means else 0.0
    ratio = float(min(means) / max(means)) if means and max(means) > 0 else 1.0
    return {"groups": groups, "disparity_gap": gap, "min_max_ratio": ratio}


def quality_of_service(records: pd.DataFrame, metric: str = "ndcg@10") -> dict:
    """Per-segment ranking quality + disparity, for several segmentations."""
    return {
        seg: _group_stats(records, seg, metric)
        for seg in ("qtype", "category", "seniority_band")
    }


def disparate_impact(records: pd.DataFrame, group: str = "seniority_band",
                     outcome: str = "got_ideal") -> dict:
    """Four-fifths-rule screen on a positive-outcome rate across groups."""
    g = records.groupby(group)[outcome].mean()
    rates = {str(k): float(v) for k, v in g.items()}
    if not rates:
        return {"selection_rates": {}, "impact_ratio": 1.0, "passes_80pct_rule": True}
    ratio = min(rates.values()) / max(rates.values()) if max(rates.values()) > 0 else 1.0
    return {"selection_rates": rates, "impact_ratio": float(ratio),
            "passes_80pct_rule": bool(ratio >= 0.8),
            "reference": "EEOC four-fifths rule (screening heuristic)"}


def exposure_fairness(rec_lists: list[list[int]], corpus: pd.DataFrame,
                      k: int = 10) -> dict:
    """Employer-tier exposure vs availability + recommendation concentration."""
    company = corpus["company"].fillna("").to_numpy()
    counts = pd.Series(company).value_counts()
    # Tier each employer by posting volume.
    hi, lo = counts.quantile(0.9), counts.quantile(0.5)

    def tier_of(c: str) -> str:
        n = counts.get(c, 0)
        return "head" if n >= hi else ("tail" if n <= lo else "torso")

    job_tier = np.array([tier_of(c) for c in company])
    avail = pd.Series(job_tier).value_counts(normalize=True).to_dict()

    slots = [j for lst in rec_lists for j in lst[:k]]
    exp = pd.Series([job_tier[j] for j in slots]).value_counts(normalize=True).to_dict()

    tiers = ["head", "torso", "tail"]
    exposure = {t: {"availability_share": float(avail.get(t, 0.0)),
                    "exposure_share": float(exp.get(t, 0.0)),
                    "exposure_over_availability": float(
                        exp.get(t, 0.0) / avail.get(t, 1e-9))}
                for t in tiers}

    # Concentration: share of all recommendation slots held by the top employers.
    rec_companies = pd.Series([company[j] for j in slots])
    top10 = rec_companies.value_counts(normalize=True).head(10).sum()
    return {"employer_tiers": exposure,
            "top10_employer_exposure_share": float(top10),
            "unique_employers_recommended": int(rec_companies.nunique())}


def run_fairness_audit(system, test_ids=None, k: int = 10) -> dict:
    """Recompute the learned system's rankings on test queries and audit them."""
    bench = system.bench
    queries = bench["queries"]
    test_ids = test_ids or bench["split"]["test"]
    k_values = CFG.eval["k_values"]

    recs, rows = [], []
    for qid in test_ids:
        q = queries[qid]
        ranked = system.pipeline.rank_ids(q, top_k=50)
        recs.append(ranked)
        m = M.evaluate_ranking(ranked, q.relevant, k_values)
        got_ideal = any(q.relevant.get(j, 0) == 3 for j in ranked[:k])
        rows.append({"qid": qid, "qtype": q.qtype, "category": q.target_category,
                     "seniority_band": seniority_band(q.seniority),
                     "ndcg@10": m["ndcg@10"], "hit@10": m["hit@10"],
                     "got_ideal": int(got_ideal)})
    records = pd.DataFrame(rows)

    return {
        "k": k,
        "quality_of_service": quality_of_service(records, "ndcg@10"),
        "disparate_impact": disparate_impact(records, "seniority_band", "got_ideal"),
        "provider_exposure": exposure_fairness(recs, system.corpus, k),
    }
