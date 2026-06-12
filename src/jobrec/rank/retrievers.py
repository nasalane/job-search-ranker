"""Candidate retrieval: lexical (BM25), dense (embeddings), and hybrid fusion.

Each retriever returns a list of ``(job_id, score)`` ordered best-first. The
hybrid retriever fuses the two candidate lists, by default with Reciprocal Rank
Fusion (RRF) which is scale-free and robust to the different score ranges of
BM25 vs. cosine similarity.
"""
from __future__ import annotations

import hashlib
import re
from pathlib import Path

import numpy as np
import pandas as pd

from ..config import CFG

_TOKEN = re.compile(r"[a-z0-9+#.]+")


def tokenize(text: str) -> list[str]:
    return _TOKEN.findall(text.lower())


# --------------------------------------------------------------------------- #
# Lexical
# --------------------------------------------------------------------------- #
class BM25Retriever:
    name = "bm25"

    def __init__(self):
        self.bm25 = None
        self.job_ids: np.ndarray | None = None

    def index(self, corpus: pd.DataFrame) -> "BM25Retriever":
        from rank_bm25 import BM25Okapi

        self.job_ids = corpus["job_id"].to_numpy()
        self.bm25 = BM25Okapi([tokenize(t) for t in corpus["text"]])
        return self

    def search(self, query_text: str, top_k: int) -> list[tuple[int, float]]:
        scores = self.bm25.get_scores(tokenize(query_text))
        idx = np.argpartition(-scores, min(top_k, len(scores) - 1))[:top_k]
        idx = idx[np.argsort(-scores[idx])]
        return [(int(self.job_ids[i]), float(scores[i])) for i in idx if scores[i] > 0]


# --------------------------------------------------------------------------- #
# Dense
# --------------------------------------------------------------------------- #
class DenseRetriever:
    name = "dense"

    def __init__(self, model_name: str | None = None):
        self.model_name = model_name or CFG.retrieval["dense_model"]
        self.model = None
        self.emb: np.ndarray | None = None      # (n_jobs, dim) L2-normalized
        self.job_ids: np.ndarray | None = None

    def _load_model(self):
        if self.model is None:
            from sentence_transformers import SentenceTransformer

            self.model = SentenceTransformer(self.model_name)
        return self.model

    def _cache_path(self, corpus: pd.DataFrame) -> Path:
        h = hashlib.md5(
            (self.model_name + str(len(corpus)) + str(corpus["job_id"].iloc[-1])).encode()
        ).hexdigest()[:10]
        return CFG.get_path("artifacts_dir") / f"emb_{h}.npy"

    def index(self, corpus: pd.DataFrame) -> "DenseRetriever":
        self.job_ids = corpus["job_id"].to_numpy()
        cache = self._cache_path(corpus)
        if cache.exists():
            self.emb = np.load(cache)
            print(f"[dense] loaded cached embeddings {self.emb.shape} <- {cache.name}")
            return self
        model = self._load_model()
        print(f"[dense] encoding {len(corpus):,} docs with {self.model_name} ...")
        emb = model.encode(
            list(corpus["text"]), batch_size=256, show_progress_bar=True,
            normalize_embeddings=True, convert_to_numpy=True,
        ).astype(np.float32)
        self.emb = emb
        np.save(cache, emb)
        print(f"[dense] cached embeddings -> {cache.name}")
        return self

    def encode_query(self, query_text: str) -> np.ndarray:
        model = self._load_model()
        return model.encode([query_text], normalize_embeddings=True,
                            convert_to_numpy=True).astype(np.float32)[0]

    def search(self, query_text: str, top_k: int) -> list[tuple[int, float]]:
        q = self.encode_query(query_text)
        scores = self.emb @ q                      # cosine (already normalized)
        idx = np.argpartition(-scores, min(top_k, len(scores) - 1))[:top_k]
        idx = idx[np.argsort(-scores[idx])]
        return [(int(self.job_ids[i]), float(scores[i])) for i in idx]


class FaissDenseRetriever(DenseRetriever):
    """Approximate nearest-neighbor dense retrieval via a FAISS HNSW index.

    Brute-force dense search is O(N·d) per query; at catalogue scale (millions of
    jobs) that's infeasible online. HNSW gives sub-linear, ~1 ms search with high
    recall, which is the production retrieval path. We reuse the same cached
    embeddings as the exact retriever, so accuracy parity can be measured.
    """
    name = "dense_faiss"

    def __init__(self, model_name: str | None = None, hnsw_m: int = 32,
                 ef_construction: int = 200, ef_search: int = 128):
        super().__init__(model_name)
        self.hnsw_m, self.ef_construction, self.ef_search = hnsw_m, ef_construction, ef_search
        self.faiss_index = None

    def index(self, corpus: pd.DataFrame) -> "FaissDenseRetriever":
        import faiss

        super().index(corpus)  # builds/loads self.emb + self.job_ids
        d = self.emb.shape[1]
        index = faiss.IndexHNSWFlat(d, self.hnsw_m, faiss.METRIC_INNER_PRODUCT)
        index.hnsw.efConstruction = self.ef_construction
        index.add(self.emb)
        index.hnsw.efSearch = self.ef_search
        self.faiss_index = index
        print(f"[dense_faiss] HNSW index built (M={self.hnsw_m}, "
              f"efSearch={self.ef_search}) over {self.emb.shape[0]:,} vectors")
        return self

    def search(self, query_text: str, top_k: int) -> list[tuple[int, float]]:
        q = self.encode_query(query_text).reshape(1, -1)
        scores, idx = self.faiss_index.search(q, top_k)
        return [(int(self.job_ids[i]), float(s))
                for s, i in zip(scores[0], idx[0]) if i >= 0]


# --------------------------------------------------------------------------- #
# Hybrid
# --------------------------------------------------------------------------- #
class HybridRetriever:
    name = "hybrid"

    def __init__(self, bm25: BM25Retriever, dense: DenseRetriever,
                 fusion: str | None = None, alpha: float | None = None,
                 rrf_k: int = 60):
        self.bm25 = bm25
        self.dense = dense
        self.fusion = fusion or CFG.retrieval["fusion"]
        self.alpha = CFG.retrieval["hybrid_alpha"] if alpha is None else alpha
        self.rrf_k = rrf_k

    def index(self, corpus: pd.DataFrame) -> "HybridRetriever":
        self.bm25.index(corpus)
        self.dense.index(corpus)
        return self

    @staticmethod
    def _rrf(rankings: list[list[tuple[int, float]]], k: int) -> dict[int, float]:
        fused: dict[int, float] = {}
        for ranking in rankings:
            for rank, (jid, _) in enumerate(ranking):
                fused[jid] = fused.get(jid, 0.0) + 1.0 / (k + rank + 1)
        return fused

    @staticmethod
    def _minmax(ranking: list[tuple[int, float]]) -> dict[int, float]:
        if not ranking:
            return {}
        scores = np.array([s for _, s in ranking])
        lo, hi = scores.min(), scores.max()
        rng = (hi - lo) or 1.0
        return {jid: float((s - lo) / rng) for jid, s in ranking}

    def search(self, query_text: str, top_k: int,
               per_retriever_k: int | None = None) -> list[tuple[int, float]]:
        m = per_retriever_k or max(top_k, CFG.retrieval["bm25_top_k"])
        bm = self.bm25.search(query_text, m)
        de = self.dense.search(query_text, m)
        if self.fusion == "rrf":
            fused = self._rrf([bm, de], self.rrf_k)
        else:  # linear over min-max normalized scores
            nb, nd = self._minmax(bm), self._minmax(de)
            keys = set(nb) | set(nd)
            fused = {j: self.alpha * nd.get(j, 0.0) + (1 - self.alpha) * nb.get(j, 0.0)
                     for j in keys}
        ranked = sorted(fused.items(), key=lambda x: -x[1])[:top_k]
        return [(int(j), float(s)) for j, s in ranked]


def build_retrievers(corpus: pd.DataFrame) -> dict[str, object]:
    """Index all retrievers once and return them keyed by name."""
    bm25 = BM25Retriever().index(corpus)
    dense = DenseRetriever().index(corpus)
    hybrid = HybridRetriever(bm25, dense)
    return {"bm25": bm25, "dense": dense, "hybrid": hybrid}
