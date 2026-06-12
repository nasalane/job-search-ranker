"""Beyond-accuracy metrics: diversity, novelty, coverage, serendipity.

A recommender can score well on accuracy yet be redundant, popularity-biased,
or cover little of the catalog. These metrics quantify those failure modes.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def intra_list_diversity(item_ids: list[int], embeddings: np.ndarray) -> float:
    """ILD = mean pairwise (1 - cosine) over the recommended list. Higher = more
    varied. Embeddings are assumed L2-normalized (cosine == dot)."""
    if len(item_ids) < 2:
        return 0.0
    E = embeddings[item_ids]
    sims = E @ E.T
    iu = np.triu_indices(len(item_ids), k=1)
    return float(1.0 - sims[iu].mean())


def category_entropy(item_ids: list[int], categories: np.ndarray) -> float:
    """Shannon entropy (bits) of the category distribution in the list."""
    if not item_ids:
        return 0.0
    cats = categories[item_ids]
    _, counts = np.unique(cats, return_counts=True)
    p = counts / counts.sum()
    return float(-(p * np.log2(p)).sum())


def novelty(item_ids: list[int], pop: np.ndarray) -> float:
    """Mean self-information -log2(popularity). ``pop`` is a per-item popularity
    in (0, 1]; rarely-surfaced items are more novel."""
    if not item_ids:
        return 0.0
    p = np.clip(pop[item_ids], 1e-9, 1.0)
    return float(np.mean(-np.log2(p)))


def serendipity(item_ids: list[int], gold: dict, baseline_topk: set[int]) -> float:
    """Fraction of the list that is both relevant and *unexpected* (not in a
    primitive popularity/lexical baseline's top-k)."""
    if not item_ids:
        return 0.0
    hits = sum(1 for j in item_ids
               if gold.get(j, 0) > 0 and j not in baseline_topk)
    return float(hits / len(item_ids))


def catalog_coverage(all_lists: list[list[int]], n_catalog: int) -> float:
    """Fraction of the catalog that appears in at least one recommendation list."""
    seen = set()
    for lst in all_lists:
        seen.update(lst)
    return float(len(seen) / n_catalog) if n_catalog else 0.0


def gini_concentration(all_lists: list[list[int]], n_catalog: int) -> float:
    """Gini of recommendation frequency across the catalog. 0 = every item shown
    equally; ->1 = a few items dominate (popularity bias)."""
    counts = np.zeros(n_catalog)
    for lst in all_lists:
        for j in lst:
            counts[j] += 1
    counts = np.sort(counts)
    n = counts.size
    if counts.sum() == 0:
        return 0.0
    idx = np.arange(1, n + 1)
    return float((np.sum((2 * idx - n - 1) * counts)) / (n * counts.sum()))


def build_popularity(rankings: list[list[int]], n_catalog: int) -> np.ndarray:
    """Interaction-free popularity proxy: how often each item is surfaced across
    queries (Laplace-smoothed), normalized to (0, 1]."""
    counts = np.ones(n_catalog)  # Laplace prior
    for r in rankings:
        for j in r:
            counts[j] += 1
    return counts / counts.max()
