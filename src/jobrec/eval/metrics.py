"""Ranking metrics for retrieval / recommendation evaluation.

All functions take a ranked list of item ids (best first) and a ``gold`` mapping
``item_id -> graded relevance`` (0 = irrelevant; higher = more relevant). Binary
metrics treat any grade > 0 as relevant. Each function is small and independently
unit-tested against hand-computed values in ``tests/test_metrics.py``.
"""
from __future__ import annotations

from typing import Mapping, Sequence

import numpy as np

Gold = Mapping[int, float]


def _gains(ranking: Sequence[int], gold: Gold, k: int | None) -> np.ndarray:
    r = ranking[:k] if k else ranking
    return np.array([gold.get(i, 0.0) for i in r], dtype=float)


# --------------------------------------------------------------------------- #
# Graded
# --------------------------------------------------------------------------- #
def dcg(ranking: Sequence[int], gold: Gold, k: int | None = None) -> float:
    """Discounted Cumulative Gain with the (2**rel - 1) gain formulation."""
    g = _gains(ranking, gold, k)
    if g.size == 0:
        return 0.0
    discounts = 1.0 / np.log2(np.arange(2, g.size + 2))
    return float(((2 ** g - 1) * discounts).sum())


def ndcg(ranking: Sequence[int], gold: Gold, k: int | None = None) -> float:
    """Normalized DCG@k. 1.0 = the ideal ordering of all relevant items."""
    actual = dcg(ranking, gold, k)
    ideal_order = sorted(gold.values(), reverse=True)
    ideal_ids = list(range(len(ideal_order)))
    ideal_gold = dict(zip(ideal_ids, ideal_order))
    best = dcg(ideal_ids, ideal_gold, k)
    return float(actual / best) if best > 0 else 0.0


# --------------------------------------------------------------------------- #
# Binary (any positive grade counts as relevant)
# --------------------------------------------------------------------------- #
def _rel_binary(ranking: Sequence[int], gold: Gold, k: int | None) -> np.ndarray:
    return (_gains(ranking, gold, k) > 0).astype(float)


def precision_at_k(ranking: Sequence[int], gold: Gold, k: int) -> float:
    rel = _rel_binary(ranking, gold, k)
    return float(rel.sum() / k) if k > 0 else 0.0


def recall_at_k(ranking: Sequence[int], gold: Gold, k: int) -> float:
    n_rel = sum(1 for v in gold.values() if v > 0)
    if n_rel == 0:
        return 0.0
    return float(_rel_binary(ranking, gold, k).sum() / n_rel)


def hit_rate_at_k(ranking: Sequence[int], gold: Gold, k: int) -> float:
    """1.0 if at least one relevant item appears in the top-k (a.k.a. Success@k)."""
    return float(_rel_binary(ranking, gold, k).sum() > 0)


def reciprocal_rank(ranking: Sequence[int], gold: Gold, k: int | None = None) -> float:
    rel = _rel_binary(ranking, gold, k)
    hits = np.nonzero(rel)[0]
    return float(1.0 / (hits[0] + 1)) if hits.size else 0.0


def average_precision(ranking: Sequence[int], gold: Gold, k: int | None = None) -> float:
    """AP@k: mean of precision@i over the ranks i where a relevant item is hit,
    normalized by min(#relevant, k)."""
    rel = _rel_binary(ranking, gold, k)
    if rel.sum() == 0:
        return 0.0
    csum = np.cumsum(rel)
    ranks = np.arange(1, rel.size + 1)
    prec_at_hits = (csum / ranks) * rel
    n_rel = sum(1 for v in gold.values() if v > 0)
    denom = min(n_rel, k) if k else n_rel
    return float(prec_at_hits.sum() / denom) if denom else 0.0


def r_precision(ranking: Sequence[int], gold: Gold) -> float:
    """Precision at R, where R = number of relevant items for the query."""
    r = sum(1 for v in gold.values() if v > 0)
    if r == 0:
        return 0.0
    return float(_rel_binary(ranking, gold, r).sum() / r)


# --------------------------------------------------------------------------- #
# Convenience: compute a bundle of metrics for one ranking.
# --------------------------------------------------------------------------- #
def evaluate_ranking(ranking: Sequence[int], gold: Gold,
                     k_values: Sequence[int]) -> dict[str, float]:
    out: dict[str, float] = {}
    for k in k_values:
        out[f"ndcg@{k}"] = ndcg(ranking, gold, k)
        out[f"precision@{k}"] = precision_at_k(ranking, gold, k)
        out[f"recall@{k}"] = recall_at_k(ranking, gold, k)
        out[f"hit@{k}"] = hit_rate_at_k(ranking, gold, k)
        out[f"map@{k}"] = average_precision(ranking, gold, k)
    out["mrr"] = reciprocal_rank(ranking, gold)
    out["r_precision"] = r_precision(ranking, gold)
    return out
