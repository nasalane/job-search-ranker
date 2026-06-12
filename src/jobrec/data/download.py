"""Download the public job-postings dataset from the Hugging Face Hub.

Source: ``lukebarousse/data_jobs`` — ~785k real job postings scraped from
Google Jobs, with standardized titles (``job_title_short``), an extracted skill
list (``job_skills``), location, salary, schedule and remote flags. The
standardized title gives us category labels that are *independent of the free
text* we index, which is what makes a leak-free relevance benchmark possible.

We stream a shuffled prefix so the corpus is reproducible and laptop-sized
without pulling all 785k rows.
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd

from ..config import CFG


def download_raw(force: bool = False) -> Path:
    out = CFG.get_path("raw_dir") / "jobs_raw.parquet"
    if out.exists() and not force:
        print(f"[download] cached -> {out} ({out.stat().st_size/1e6:.1f} MB)")
        return out

    from datasets import load_dataset

    name = CFG.data["hf_dataset"]
    max_rows = CFG.data.get("max_rows")
    print(f"[download] streaming {name} (max_rows={max_rows}) ...")

    ds = load_dataset(name, split="train", streaming=True)
    if max_rows:
        # Shuffle a buffer for a representative sample, then take a prefix.
        ds = ds.shuffle(seed=CFG["seed"], buffer_size=min(50_000, max_rows * 2))
        ds = ds.take(max_rows)

    rows = list(ds)
    df = pd.DataFrame(rows)
    df.to_parquet(out, index=False)
    print(f"[download] wrote {len(df):,} rows -> {out}")
    return out


if __name__ == "__main__":
    download_raw()
