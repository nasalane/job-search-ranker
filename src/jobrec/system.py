"""Assemble the full recommendation system once and share it everywhere.

Used by the evaluation harness, the CLI scripts and the serving layer so the
corpus, retrievers, feature pipeline, ranker and explainer are all built (and
cached) consistently.
"""
from __future__ import annotations

from types import SimpleNamespace

from .config import CFG
from .data.benchmark import load_benchmark
from .data.load import build_corpus
from .explain.explainer import JobExplainer
from .features.structured import FeatureBuilder, FeatureContext
from .rank.pipeline import RankingPipeline
from .rank.ranker import LearnedRanker
from .rank.retrievers import build_retrievers


def build_system(train_if_missing: bool = True) -> SimpleNamespace:
    corpus = build_corpus()
    bench = load_benchmark()
    retrievers = build_retrievers(corpus)
    ctx = FeatureContext.build(corpus, bench["skill_index"])
    fb = FeatureBuilder(ctx)

    ranker_path = CFG.get_path("artifacts_dir") / "ranker.joblib"
    pipe = RankingPipeline(corpus, retrievers, fb, ranker=None)
    if ranker_path.exists():
        ranker = LearnedRanker.load(ranker_path)
    elif train_if_missing:
        print("[system] no saved ranker — training on the train split ...")
        train = bench["split"]["train"]
        cut = int(len(train) * 0.8)
        ranker = LearnedRanker().train(pipe, bench, train[:cut], valid_ids=train[cut:])
        ranker.save(ranker_path)
    else:
        ranker = None
    pipe.ranker = ranker

    explainer = JobExplainer(ranker, corpus) if ranker else None
    return SimpleNamespace(
        corpus=corpus, bench=bench, retrievers=retrievers,
        feature_builder=fb, ranker=ranker, pipeline=pipe, explainer=explainer,
    )
