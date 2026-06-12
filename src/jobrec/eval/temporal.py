"""Temporal-generalization evaluation.

A random train/test split lets the *same* job postings appear in training and
test, so a model can memorize item-level quirks. In production, new jobs arrive
continuously and must be ranked having never been seen at train time. This
module splits the **corpus by posting date**:

    train era  = jobs posted on/before the cutoff quantile of `posted_date`
    test  era  = jobs posted after it  (strictly newer, disjoint items)

The ranker is trained with candidate pools drawn only from the train era and
evaluated against test-era candidates and test-era relevance. If the learned
ranker still beats the baselines here, the gains are not an artifact of a leaky
random split.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from ..config import CFG
from ..rank.ranker import LearnedRanker
from . import metrics as M
from .significance import paired_test


def temporal_eras(corpus: pd.DataFrame, cutoff_q: float = 0.8) -> dict:
    """Split job_ids into train/test eras by `posted_date` quantile."""
    dates = pd.to_datetime(corpus["posted_date"], errors="coerce")
    valid = dates.dropna()
    cutoff = valid.quantile(cutoff_q)
    job_ids = corpus["job_id"].to_numpy()
    # Jobs with an unknown date go to the train era (conservative).
    is_test = (dates > cutoff).fillna(False).to_numpy()
    return {
        "cutoff": cutoff,
        "train_ids": set(int(j) for j in job_ids[~is_test]),
        "test_ids": set(int(j) for j in job_ids[is_test]),
        "n_train": int((~is_test).sum()),
        "n_test": int(is_test.sum()),
    }


def _gold_in(gold: dict, allowed: set[int]) -> dict:
    return {j: g for j, g in gold.items() if j in allowed}


def run_temporal_evaluation(system, cutoff_q: float = 0.8) -> dict:
    bench = system.bench
    queries = bench["queries"]
    eras = temporal_eras(system.corpus, cutoff_q)
    train_era = eras["train_ids"]
    test_era = eras["test_ids"]
    k_values = CFG.eval["k_values"]
    primary = CFG.eval["primary_metric"]

    # Train a ranker that only ever sees train-era candidates.
    train = bench["split"]["train"]
    cut = int(len(train) * 0.8)
    print(f"[temporal] cutoff={eras['cutoff']}  train-era jobs={eras['n_train']}  "
          f"test-era jobs={eras['n_test']}")
    ranker = LearnedRanker().train(system.pipeline, bench, train[:cut],
                                   valid_ids=train[cut:], allowed=train_era)

    pipe = system.pipeline
    test_qids = bench["split"]["test"]

    def learned_fn(q):
        saved = pipe.ranker
        pipe.ranker = ranker
        out = pipe.rank_ids(q, top_k=50, allowed=test_era)
        pipe.ranker = saved
        return out

    def bm25_fn(q):
        ids, _ = pipe.candidates(q, 50, allowed=test_era)
        return ids

    rows = {"Learned (temporal)": [], "Hybrid (temporal)": []}
    for qid in test_qids:
        q = queries[qid]
        gold = _gold_in(q.relevant, test_era)
        if not gold:
            continue
        rows["Learned (temporal)"].append(M.evaluate_ranking(learned_fn(q), gold, k_values))
        rows["Hybrid (temporal)"].append(M.evaluate_ranking(bm25_fn(q), gold, k_values))

    summary = {}
    for name, lst in rows.items():
        df = pd.DataFrame(lst)
        summary[name] = {c: float(df[c].mean()) for c in df.columns}
    sig = paired_test(
        [r[primary] for r in rows["Learned (temporal)"]],
        [r[primary] for r in rows["Hybrid (temporal)"]],
        CFG.eval["bootstrap_samples"], CFG["seed"],
    )
    return {
        "cutoff": str(eras["cutoff"]), "cutoff_quantile": cutoff_q,
        "n_train_era_jobs": eras["n_train"], "n_test_era_jobs": eras["n_test"],
        "n_eval_queries": len(rows["Learned (temporal)"]),
        "metrics": summary, "significance": sig, "primary_metric": primary,
    }
