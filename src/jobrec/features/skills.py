"""Sparse skill representation shared by the benchmark and the ranker.

A binary jobs x skill-vocabulary matrix lets us compute skill overlap
(intersection, Jaccard, weighted overlap) against a query's skill set for the
entire corpus in a couple of vectorized operations.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import scipy.sparse as sp


@dataclass
class SkillIndex:
    vocab: dict[str, int]           # skill -> column
    matrix: sp.csr_matrix           # (n_jobs, n_skills) binary
    job_counts: np.ndarray          # |skills| per job
    idf: np.ndarray                 # inverse doc freq per skill (for weighting)

    @classmethod
    def build(cls, skill_lists: list[list[str]]) -> "SkillIndex":
        vocab: dict[str, int] = {}
        rows, cols = [], []
        for i, skills in enumerate(skill_lists):
            for s in set(skills):
                j = vocab.setdefault(s, len(vocab))
                rows.append(i)
                cols.append(j)
        n, m = len(skill_lists), len(vocab)
        data = np.ones(len(rows), dtype=np.float32)
        mat = sp.csr_matrix((data, (rows, cols)), shape=(n, m), dtype=np.float32)
        job_counts = np.asarray(mat.sum(axis=1)).ravel()
        df = np.asarray((mat > 0).sum(axis=0)).ravel()
        idf = np.log((n + 1) / (df + 1)) + 1.0
        return cls(vocab=vocab, matrix=mat.tocsr(), job_counts=job_counts, idf=idf)

    def query_vector(self, skills: list[str]) -> sp.csr_matrix:
        cols = [self.vocab[s] for s in set(skills) if s in self.vocab]
        data = np.ones(len(cols), dtype=np.float32)
        rows = np.zeros(len(cols), dtype=int)
        return sp.csr_matrix(
            (data, (rows, cols)), shape=(1, self.matrix.shape[1]), dtype=np.float32
        )

    def overlap_counts(self, skills: list[str]) -> np.ndarray:
        """Number of shared skills between the query and every job."""
        qv = self.query_vector(skills)
        return np.asarray(self.matrix.dot(qv.T).todense()).ravel()

    def jaccard(self, skills: list[str]) -> np.ndarray:
        inter = self.overlap_counts(skills)
        q = float(len([s for s in set(skills) if s in self.vocab]))
        union = self.job_counts + q - inter
        with np.errstate(divide="ignore", invalid="ignore"):
            jac = np.where(union > 0, inter / union, 0.0)
        return jac.astype(np.float32)

    def weighted_overlap(self, skills: list[str]) -> np.ndarray:
        """IDF-weighted shared-skill mass — rare matched skills count more."""
        cols = [self.vocab[s] for s in set(skills) if s in self.vocab]
        if not cols:
            return np.zeros(self.matrix.shape[0], dtype=np.float32)
        w = np.zeros(self.matrix.shape[1], dtype=np.float32)
        w[cols] = self.idf[cols]
        qv = sp.csr_matrix(w.reshape(1, -1))
        denom = self.idf[cols].sum() or 1.0
        return np.asarray(self.matrix.dot(qv.T).todense()).ravel() / denom
