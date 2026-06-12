"""End-to-end ranking pipeline: retrieve candidates -> build features -> rerank.

The same object serves three modes:
  * ``candidates`` — hybrid retrieval producing a reranking pool + sub-scores.
  * ``rank``       — full learned reranking (or hybrid fallback if no ranker).
  * feature export for training and for the explanation layer.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from ..config import CFG
from ..features.structured import FeatureBuilder, FeatureContext
from .retrievers import BM25Retriever, DenseRetriever, HybridRetriever


class RankingPipeline:
    def __init__(self, corpus: pd.DataFrame, retrievers: dict,
                 feature_builder: FeatureBuilder, ranker=None):
        self.corpus = corpus
        self.bm25: BM25Retriever = retrievers["bm25"]
        self.dense: DenseRetriever = retrievers["dense"]
        self.fb = feature_builder
        self.ranker = ranker
        self.rrf_k = 60

    @classmethod
    def build(cls, corpus, skill_index=None, ranker=None) -> "RankingPipeline":
        from .retrievers import build_retrievers
        retrievers = build_retrievers(corpus)
        ctx = FeatureContext.build(corpus, skill_index)
        return cls(corpus, retrievers, FeatureBuilder(ctx), ranker)

    def candidates(self, query, depth: int,
                   allowed: set[int] | None = None) -> tuple[list[int], dict]:
        # When restricting to a subset (e.g. a time era) we retrieve deeper so the
        # post-filter pool still reaches `depth`.
        m = CFG.retrieval["bm25_top_k"] if allowed is None else min(len(self.corpus), 1500)
        bm = self.bm25.search(query.query_text, m)
        de = self.dense.search(query.query_text, m)
        if allowed is not None:
            bm = [(j, s) for j, s in bm if j in allowed]
            de = [(j, s) for j, s in de if j in allowed]
        sub = {"bm25": dict(bm), "dense": dict(de)}
        fused = HybridRetriever._rrf([bm, de], self.rrf_k)
        sub["hybrid"] = fused
        ordered = sorted(fused, key=lambda j: -fused[j])[:depth]
        return ordered, sub

    def rank(self, query, depth: int | None = None, top_k: int | None = None,
             allowed: set[int] | None = None):
        """Return list of dicts: {job_id, score, features} best-first."""
        depth = depth or CFG.ranker["rerank_depth"]
        ids, sub = self.candidates(query, depth, allowed)
        if not ids:
            return []
        X = self.fb.build(query, ids, sub)
        if self.ranker is not None:
            scores = self.ranker.predict(X)
        else:  # hybrid-only fallback
            scores = np.array([sub["hybrid"][j] for j in ids])
        order = np.argsort(-scores)
        out = [{"job_id": int(ids[i]), "score": float(scores[i]), "features": X[i]}
               for i in order]
        return out[:top_k] if top_k else out

    def rank_ids(self, query, depth=None, top_k=None, allowed=None) -> list[int]:
        return [r["job_id"] for r in self.rank(query, depth, top_k, allowed)]
