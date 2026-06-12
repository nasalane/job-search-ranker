"""Index retrievers (encodes/caches embeddings) and train the LambdaMART ranker."""
import _bootstrap  # noqa: F401

from jobrec.config import CFG
from jobrec.data.benchmark import load_benchmark
from jobrec.data.load import build_corpus
from jobrec.features.structured import FeatureBuilder, FeatureContext
from jobrec.rank.pipeline import RankingPipeline
from jobrec.rank.ranker import LearnedRanker
from jobrec.rank.retrievers import build_retrievers

if __name__ == "__main__":
    corpus = build_corpus()
    bench = load_benchmark()
    retrievers = build_retrievers(corpus)
    fb = FeatureBuilder(FeatureContext.build(corpus, bench["skill_index"]))
    pipe = RankingPipeline(corpus, retrievers, fb, ranker=None)

    train = bench["split"]["train"]
    cut = int(len(train) * 0.8)
    ranker = LearnedRanker().train(pipe, bench, train[:cut], valid_ids=train[cut:])
    path = ranker.save()
    print(f"[train] saved ranker -> {path}")
    print("[train] top features:")
    for f, v in list(ranker.feature_importance().items())[:10]:
        print(f"   {f:18s} {v}")
