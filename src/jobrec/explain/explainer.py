"""Explainability: per-recommendation SHAP attributions + NL "why this job".

Two complementary views of every recommendation:
  * **Attributions** — SHAP values on the LambdaMART ranker decompose the score
    into per-feature contributions (which signals pushed this job up/down).
  * **Reasons** — short human-readable sentences grounded in the *matched
    signals* (shared skills, seniority/location fit, freshness), ordered by the
    attribution magnitude so the prose and the numbers agree.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from ..features.structured import FEATURE_LABELS, FEATURE_NAMES


class JobExplainer:
    def __init__(self, ranker, corpus: pd.DataFrame):
        self.ranker = ranker
        self.corpus = corpus
        self._explainer = None

    def _shap(self):
        if self._explainer is None:
            import shap
            self._explainer = shap.TreeExplainer(self.ranker.model)
        return self._explainer

    def attributions(self, features: np.ndarray) -> dict[str, float]:
        """SHAP contribution of each feature to this job's ranking score."""
        sv = self._shap().shap_values(features.reshape(1, -1))
        sv = np.asarray(sv).reshape(-1)
        return dict(zip(FEATURE_NAMES, sv.tolist()))

    def matched_skills(self, query, job_id: int) -> list[str]:
        job_skills = set(self.corpus.iloc[job_id]["skills"])
        return [s for s in query.skills if s in job_skills]

    def explain(self, query, job_id: int, features: np.ndarray,
                top_n: int = 4) -> dict:
        row = self.corpus.iloc[job_id]
        attr = self.attributions(features)
        feat = dict(zip(FEATURE_NAMES, features.tolist()))
        matched = self.matched_skills(query, job_id)

        # Rank positive contributors for the prose.
        pos = sorted([(f, v) for f, v in attr.items() if v > 0], key=lambda x: -x[1])
        reasons: list[str] = []
        seen: set[str] = set()
        for f, _ in pos:
            r = self._phrase(f, feat, matched, query, row)
            if r and r not in seen:
                seen.add(r)
                reasons.append(r)
            if len(reasons) >= top_n:
                break

        return {
            "job_id": int(job_id),
            "title": row["title"],
            "company": row["company"],
            "location": row["location"],
            "category": row["category"],
            "matched_skills": matched,
            "reasons": reasons,
            "attributions": dict(sorted(attr.items(), key=lambda x: -abs(x[1]))),
        }

    @staticmethod
    def _phrase(feature: str, feat: dict, matched: list[str], query, row) -> str | None:
        v = feat.get(feature, 0.0)
        if feature in ("skill_weighted", "skill_overlap", "skill_jaccard"):
            if matched:
                shown = ", ".join(matched[:5])
                return f"Matches {len(matched)} of your skills ({shown})"
            return None
        if feature == "title_overlap" and v > 0:
            return f"Job title aligns with your search (“{row['title'][:60]}”)"
        if feature in ("hybrid_score", "bm25_score", "dense_score", "bm25_rr", "dense_rr"):
            return "Strong overall text match to your query"
        if feature == "seniority_diff" and v <= 1:
            return "Seniority level fits your profile"
        if feature == "location_match" and v > 0:
            return f"Located in your preferred area ({row['location']})"
        if feature == "country_match" and v > 0:
            return f"In your preferred country ({row['country']})"
        if feature == "remote_match" and v > 0:
            return "Offers remote work as you requested"
        if feature == "salary_meets" and v > 0:
            return "Meets your salary expectation"
        if feature == "recency" and v > 0.8:
            return "Recently posted"
        if feature == "no_degree" and v > 0:
            return "No degree required"
        return None

    def explain_ranking(self, query, ranked: list[dict], top_n: int = 5) -> list[dict]:
        return [self.explain(query, r["job_id"], r["features"]) for r in ranked[:top_n]]
