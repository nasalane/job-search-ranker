"""Learned fusion ranker — LightGBM LambdaMART (objective=lambdarank).

Trains on the reranking pool of each *training* query, with graded relevance as
the target and one group per query. A small amount of grade-3 "ideal" positives
missed by retrieval are added during training only, so the model learns the
feature -> ideal-fit mapping it then applies to in-pool candidates.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from ..config import CFG
from ..features.structured import FEATURE_NAMES


class LearnedRanker:
    def __init__(self, drop_features: list[str] | None = None):
        self.model = None
        self.feature_names = list(FEATURE_NAMES)
        # Columns zeroed for ablation studies (e.g. auditing skill-label coupling).
        self.drop_idx = [FEATURE_NAMES.index(f) for f in (drop_features or [])]

    def _apply_mask(self, X: np.ndarray) -> np.ndarray:
        if self.drop_idx:
            X = X.copy()
            X[:, self.drop_idx] = 0.0
        return X

    # ------------------------------------------------------------------ #
    def _training_data(self, pipeline, bench, train_ids, augment_ideal=20,
                       allowed=None):
        Xs, ys, groups = [], [], []
        depth = CFG.ranker["rerank_depth"]
        for qid in train_ids:
            q = bench["queries"][qid]
            ids, sub = pipeline.candidates(q, depth, allowed)
            present = set(ids)
            if augment_ideal:
                missed_ideal = [j for j, g in q.relevant.items()
                                if g == 3 and j not in present
                                and (allowed is None or j in allowed)][:augment_ideal]
                ids = ids + missed_ideal
            if not ids:
                continue
            labels = [int(q.relevant.get(j, 0)) for j in ids]
            if sum(labels) == 0:        # no signal in this group; skip
                continue
            Xs.append(pipeline.fb.build(q, ids, sub))
            ys.extend(labels)
            groups.append(len(ids))
        return self._apply_mask(np.vstack(Xs)), np.array(ys), groups

    def train(self, pipeline, bench, train_ids, valid_ids=None, allowed=None):
        import lightgbm as lgb

        X, y, groups = self._training_data(pipeline, bench, train_ids, allowed=allowed)
        params = dict(
            objective="lambdarank", metric="ndcg",
            n_estimators=CFG.ranker["n_estimators"],
            learning_rate=CFG.ranker["learning_rate"],
            num_leaves=CFG.ranker["num_leaves"],
            min_child_samples=20, subsample=0.9, colsample_bytree=0.9,
            random_state=CFG["seed"], n_jobs=-1, verbosity=-1,
            label_gain=[0, 1, 3, 7],  # gain per grade (0,1,2,3)
        )
        self.model = lgb.LGBMRanker(**params)
        fit_kw = dict(group=groups, eval_at=[10])
        if valid_ids:
            Xv, yv, gv = self._training_data(pipeline, bench, valid_ids,
                                             augment_ideal=0, allowed=allowed)
            fit_kw.update(eval_set=[(Xv, yv)], eval_group=[gv],
                          callbacks=[lgb.early_stopping(40, verbose=False),
                                     lgb.log_evaluation(0)])
        self.model.fit(X, y, **fit_kw)
        print(f"[ranker] trained on {len(groups)} queries, "
              f"{X.shape[0]} examples, {X.shape[1]} features")
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        return self.model.predict(self._apply_mask(X))

    def feature_importance(self) -> dict[str, float]:
        imp = self.model.feature_importances_
        return dict(sorted(zip(self.feature_names, imp.tolist()),
                           key=lambda x: -x[1]))

    # ------------------------------------------------------------------ #
    def save(self, path: str | Path | None = None) -> Path:
        import joblib
        path = Path(path) if path else CFG.get_path("artifacts_dir") / "ranker.joblib"
        joblib.dump(self.model, path)
        return path

    @classmethod
    def load(cls, path: str | Path | None = None) -> "LearnedRanker":
        import joblib
        path = Path(path) if path else CFG.get_path("artifacts_dir") / "ranker.joblib"
        obj = cls()
        obj.model = joblib.load(path)
        return obj
