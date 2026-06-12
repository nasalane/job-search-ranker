"""Download the dataset, build the corpus, and construct the benchmark."""
import _bootstrap  # noqa: F401

from jobrec.data.load import build_corpus
from jobrec.data.benchmark import build_benchmark

if __name__ == "__main__":
    corpus = build_corpus(force=False)
    build_benchmark(corpus, force=True)
