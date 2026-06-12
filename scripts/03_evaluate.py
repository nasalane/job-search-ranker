"""Run the full evaluation harness and write artifacts/report.{json,md}."""
import _bootstrap  # noqa: F401

from jobrec.eval.harness import run_full_evaluation

if __name__ == "__main__":
    run_full_evaluation()
