"""Explanation-quality metrics for the SHAP-based explanations.

We treat the ranker score as the quantity being explained and test whether the
attributions are *faithful* to it (do the features they highlight actually drive
the score?) and *stable* (do small query perturbations leave them roughly
unchanged?). These are standard XAI diagnostics adapted to ranking.
"""
from __future__ import annotations

import numpy as np
from scipy import stats

from ..features.structured import FEATURE_NAMES


def _mask(x: np.ndarray, idx, baseline: np.ndarray) -> np.ndarray:
    z = x.copy()
    z[idx] = baseline[idx]
    return z


def faithfulness(ranker, explainer, query, ranked: list[dict],
                 baseline: np.ndarray, k: int = 3) -> dict:
    """Comprehensiveness & sufficiency of the top-k attributed features.

    comprehensiveness = score(full) - score(top-k features removed)   [higher↑]
    sufficiency       = score(full) - score(only top-k kept)          [lower↑ better]
    Averaged over the supplied recommendations.
    """
    comp, suff = [], []
    all_idx = np.arange(len(FEATURE_NAMES))
    for r in ranked:
        x = np.asarray(r["features"], float)
        full = float(ranker.predict(x.reshape(1, -1))[0])
        attr = explainer.attributions(x)
        order = np.argsort(-np.abs(np.array([attr[f] for f in FEATURE_NAMES])))
        top = order[:k]
        rest = np.setdiff1d(all_idx, top)
        removed = float(ranker.predict(_mask(x, top, baseline).reshape(1, -1))[0])
        kept = float(ranker.predict(_mask(x, rest, baseline).reshape(1, -1))[0])
        comp.append(full - removed)
        suff.append(full - kept)
    return {"comprehensiveness": float(np.mean(comp)),
            "sufficiency": float(np.mean(suff)),
            "n": len(ranked)}


def stability(explainer, pipeline, query, job_features: dict[int, np.ndarray],
              k: int = 3, n_perturb: int = 3, seed: int = 0) -> float:
    """Mean Jaccard overlap of the top-k attributed features between the original
    query and queries with one skill dropped. 1.0 = perfectly stable."""
    import copy
    rng = np.random.default_rng(seed)

    def topk_feats(x):
        attr = explainer.attributions(np.asarray(x, float))
        order = np.argsort(-np.abs(np.array([attr[f] for f in FEATURE_NAMES])))
        return set(order[:k].tolist())

    base_sets = {jid: topk_feats(x) for jid, x in job_features.items()}
    if len(query.skills) < 2:
        return 1.0

    overlaps = []
    for _ in range(n_perturb):
        q2 = copy.copy(query)
        drop = rng.integers(0, len(query.skills))
        q2.skills = [s for i, s in enumerate(query.skills) if i != drop]
        ids = list(job_features.keys())
        _, sub = pipeline.candidates(q2, max(ids and 100 or 100, 100))
        X2 = pipeline.fb.build(q2, ids, sub)
        for x2, jid in zip(X2, ids):
            s2 = topk_feats(x2)
            s1 = base_sets[jid]
            union = s1 | s2
            overlaps.append(len(s1 & s2) / len(union) if union else 1.0)
    return float(np.mean(overlaps)) if overlaps else 1.0


def attribution_rank_agreement(explainer, ranked: list[dict],
                               importances: dict[str, float]) -> float:
    """Spearman correlation between mean |SHAP| feature ranking and the model's
    global gain importances — a sanity check that local explanations agree with
    global model behavior."""
    if not ranked:
        return 0.0
    mean_abs = np.zeros(len(FEATURE_NAMES))
    for r in ranked:
        a = explainer.attributions(np.asarray(r["features"], float))
        mean_abs += np.abs(np.array([a[f] for f in FEATURE_NAMES]))
    mean_abs /= len(ranked)
    glob = np.array([importances.get(f, 0.0) for f in FEATURE_NAMES], float)
    if mean_abs.std() == 0 or glob.std() == 0:
        return 0.0
    return float(stats.spearmanr(mean_abs, glob).statistic)
