"""Unit tests for ranking metrics, checked against hand-computed values."""
import math
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

import pytest

from jobrec.eval import metrics as M


# Ranking of item ids, with a graded-relevance gold map.
RANKING = [10, 20, 30, 40, 50]
GOLD = {10: 3, 30: 2, 50: 1, 99: 1}  # 99 is relevant but not retrieved


def test_precision_at_k():
    # top-3 = [10(rel), 20(no), 30(rel)] -> 2/3
    assert M.precision_at_k(RANKING, GOLD, 3) == pytest.approx(2 / 3)
    assert M.precision_at_k(RANKING, GOLD, 5) == pytest.approx(3 / 5)


def test_recall_at_k():
    # 4 relevant total (10,30,50,99). top-3 hits 2 -> 0.5
    assert M.recall_at_k(RANKING, GOLD, 3) == pytest.approx(2 / 4)
    assert M.recall_at_k(RANKING, GOLD, 5) == pytest.approx(3 / 4)


def test_hit_rate():
    assert M.hit_rate_at_k(RANKING, GOLD, 1) == 1.0      # 10 is relevant
    assert M.hit_rate_at_k([20, 40], GOLD, 2) == 0.0     # none relevant


def test_reciprocal_rank():
    assert M.reciprocal_rank(RANKING, GOLD) == pytest.approx(1.0)        # rank 1
    assert M.reciprocal_rank([20, 30, 10], GOLD) == pytest.approx(1 / 2)  # rank 2


def test_average_precision():
    # rel vector over top-5: [1,0,1,0,1]; precisions at hits: 1/1, 2/3, 3/5
    # denom = min(#rel=4, k=5) = 4
    expected = (1.0 + 2 / 3 + 3 / 5) / 4
    assert M.average_precision(RANKING, GOLD, 5) == pytest.approx(expected)


def test_dcg_and_ndcg():
    # gains over top-5: [3,0,2,0,1], using (2^g - 1) and 1/log2(rank+1)
    g = [3, 0, 2, 0, 1]
    disc = [1 / math.log2(i + 2) for i in range(5)]
    expected_dcg = sum((2 ** gi - 1) * di for gi, di in zip(g, disc))
    assert M.dcg(RANKING, GOLD, 5) == pytest.approx(expected_dcg)

    # ideal ordering of all 4 relevant grades: [3,2,1,1]
    ideal_g = [3, 2, 1, 1, 0]
    ideal_dcg = sum((2 ** gi - 1) * di for gi, di in zip(ideal_g, disc))
    assert M.ndcg(RANKING, GOLD, 5) == pytest.approx(expected_dcg / ideal_dcg)


def test_ndcg_perfect_and_empty():
    perfect = [10, 30, 50]
    gold = {10: 3, 30: 2, 50: 1}
    assert M.ndcg(perfect, gold, 3) == pytest.approx(1.0)
    assert M.ndcg([1, 2, 3], {}, 3) == 0.0          # no relevant items
    assert M.recall_at_k([1, 2], {}, 2) == 0.0


def test_r_precision():
    # R = 4 relevant; top-4 = [10,20,30,40] -> 2 relevant -> 2/4
    assert M.r_precision(RANKING, GOLD) == pytest.approx(2 / 4)


def test_evaluate_ranking_bundle():
    out = M.evaluate_ranking(RANKING, GOLD, [1, 3, 5])
    assert out["ndcg@1"] == pytest.approx(1.0)       # top item is most relevant
    assert out["hit@1"] == 1.0
    assert set(out) >= {"mrr", "r_precision", "ndcg@5", "map@3", "recall@5"}
