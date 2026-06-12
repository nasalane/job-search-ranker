"""Unit tests for the fairness audit and temporal-split helpers."""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

import pandas as pd
import pytest

from jobrec.eval.fairness import seniority_band, disparate_impact, _group_stats
from jobrec.eval.temporal import temporal_eras


def test_seniority_band():
    assert seniority_band(0) == "junior"
    assert seniority_band(1) == "junior"
    assert seniority_band(2) == "mid"
    assert seniority_band(5) == "senior"


def test_group_stats_disparity():
    df = pd.DataFrame({"g": ["a", "a", "b", "b"], "m": [1.0, 1.0, 0.5, 0.5]})
    s = _group_stats(df, "g", "m")
    assert s["disparity_gap"] == pytest.approx(0.5)
    assert s["min_max_ratio"] == pytest.approx(0.5)


def test_disparate_impact_four_fifths():
    # group A: 100% positive, group B: 70% -> ratio 0.7 < 0.8 -> fails
    df = pd.DataFrame({
        "seniority_band": ["a"] * 10 + ["b"] * 10,
        "got_ideal": [1] * 10 + [1] * 7 + [0] * 3,
    })
    di = disparate_impact(df, "seniority_band", "got_ideal")
    assert di["impact_ratio"] == pytest.approx(0.7)
    assert di["passes_80pct_rule"] is False


def test_temporal_eras_split():
    corpus = pd.DataFrame({
        "job_id": range(10),
        "posted_date": pd.to_datetime(
            ["2023-01-%02d" % (d + 1) for d in range(10)]),
    })
    eras = temporal_eras(corpus, cutoff_q=0.8)
    # train/test are disjoint and cover the corpus
    assert eras["train_ids"].isdisjoint(eras["test_ids"])
    assert eras["n_train"] + eras["n_test"] == 10
    assert eras["n_test"] >= 1  # newest jobs held out
