"""Unit tests for the skill index and the graded relevance model."""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

import numpy as np
import pandas as pd
import pytest

from jobrec.features.skills import SkillIndex
from jobrec.data.benchmark import Query, RelevanceModel


def test_skill_index_overlap_and_jaccard():
    idx = SkillIndex.build([["python", "sql"], ["python", "java"], ["go"]])
    ov = idx.overlap_counts(["python", "sql"])
    assert ov.tolist() == [2, 1, 0]
    jac = idx.jaccard(["python", "sql"])
    assert jac[0] == pytest.approx(1.0)          # identical sets
    assert jac[1] == pytest.approx(1 / 3)        # {py} / {py,sql,java}
    assert jac[2] == pytest.approx(0.0)


def test_weighted_overlap_fraction():
    idx = SkillIndex.build([["python", "sql", "rare"], ["python"]])
    w = idx.weighted_overlap(["python", "rare"])
    # job0 has both query skills -> full coverage; job1 only the common one
    assert w[0] == pytest.approx(1.0)
    assert 0.0 < w[1] < 1.0


def _toy_corpus():
    return pd.DataFrame({
        "category": ["Data Engineer", "Senior Data Engineer", "Data Analyst"],
        "family": ["engineering", "engineering", "analyst"],
        "seniority": [2, 3, 2],
        "remote": [False, True, False],
        "salary": [120000.0, 150000.0, 90000.0],
        "location": ["New York, NY", "Austin, TX", "New York, NY"],
        "country": ["United States"] * 3,
        "skills": [["python", "spark", "aws"], ["python", "aws"], ["sql", "excel"]],
    })


def test_relevance_grading():
    corpus = _toy_corpus()
    si = SkillIndex.build(list(corpus["skills"]))
    rm = RelevanceModel(corpus, si)
    q = Query(qid="q", qtype="profile", query_text="data engineer python spark aws",
              skills=["python", "spark", "aws"], seniority=2,
              target_category="Data Engineer", target_family="engineering")
    grades = rm.compute(q)
    # exact category + full skill coverage -> top grade
    assert grades[0] == 3
    # adjacent family is down-weighted (0.5x gate) so it ranks strictly below
    # the exact-category match, and a different family is never relevant.
    assert grades[1] < grades[0]
    assert grades[2] == 0
    # within-family ordering: with full skill coverage the senior job clears the bar
    q.skills = ["python", "aws"]
    assert rm.compute(q)[1] >= 1
