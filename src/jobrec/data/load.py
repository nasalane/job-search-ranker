"""Clean and normalize the raw postings into a tidy corpus.

Output columns (one row per job, ``job_id`` as a stable index):
    job_id, title, category, family, seniority, skills (list[str]),
    location, country, remote, schedule, salary, no_degree, company,
    posted_date, text (concatenated field used for lexical/dense indexing)
"""
from __future__ import annotations

import ast
import re
from pathlib import Path

import numpy as np
import pandas as pd

from ..config import CFG
from .taxonomy import family_of, parse_seniority


def _parse_skills(val) -> list[str]:
    if isinstance(val, (list, tuple, np.ndarray)):
        return [str(s).strip().lower() for s in val if str(s).strip()]
    if isinstance(val, str) and val.strip():
        try:
            parsed = ast.literal_eval(val)
            if isinstance(parsed, (list, tuple)):
                return [str(s).strip().lower() for s in parsed if str(s).strip()]
        except (ValueError, SyntaxError):
            return [s.strip().lower() for s in re.split(r"[,;]", val) if s.strip()]
    return []


def _coalesce_salary(row) -> float | None:
    if pd.notna(row.get("salary_year_avg")):
        return float(row["salary_year_avg"])
    if pd.notna(row.get("salary_hour_avg")):
        return float(row["salary_hour_avg"]) * 2080.0  # 40h * 52w
    return None


def build_corpus(force: bool = False) -> pd.DataFrame:
    out = CFG.get_path("processed_dir") / "corpus.parquet"
    if out.exists() and not force:
        print(f"[load] cached -> {out}")
        return pd.read_parquet(out)

    raw_path = CFG.get_path("raw_dir") / "jobs_raw.parquet"
    if not raw_path.exists():
        from .download import download_raw

        download_raw()
    df = pd.read_parquet(raw_path)
    print(f"[load] raw rows: {len(df):,}")

    df["skills"] = df["job_skills"].apply(_parse_skills)
    if CFG.data.get("require_skills", True):
        min_skills = CFG.data.get("min_skills", 2)
        df = df[df["skills"].apply(len) >= min_skills].copy()
        print(f"[load] rows with >= {min_skills} skills: {len(df):,}")

    df = df[df["job_title_short"].notna()].copy()

    out_df = pd.DataFrame()
    out_df["title"] = df["job_title"].fillna(df["job_title_short"]).astype(str)
    out_df["category"] = df["job_title_short"].astype(str)
    out_df["family"] = out_df["category"].apply(family_of)
    out_df["seniority"] = out_df["title"].apply(parse_seniority)
    out_df["skills"] = df["skills"].values
    out_df["location"] = df.get("job_location", pd.Series(dtype=str)).fillna("").astype(str)
    out_df["country"] = df.get("job_country", pd.Series(dtype=str)).fillna("").astype(str)
    out_df["remote"] = df.get("job_work_from_home", pd.Series(False)).fillna(False).astype(bool)
    out_df["schedule"] = df.get("job_schedule_type", pd.Series(dtype=str)).fillna("").astype(str)
    out_df["salary"] = df.apply(_coalesce_salary, axis=1)
    out_df["no_degree"] = df.get("job_no_degree_mention", pd.Series(False)).fillna(False).astype(bool)
    out_df["company"] = df.get("company_name", pd.Series(dtype=str)).fillna("").astype(str)
    out_df["posted_date"] = pd.to_datetime(
        df.get("job_posted_date"), errors="coerce"
    )

    # Indexing text: title + skills + company. Skills repeated lightly so that
    # lexical models can match on them without overwhelming the title signal.
    out_df["text"] = (
        out_df["title"]
        + " . "
        + out_df["skills"].apply(lambda s: " ".join(s))
        + " . "
        + out_df["company"]
    )

    out_df = out_df.reset_index(drop=True)
    out_df.insert(0, "job_id", out_df.index.astype(int))
    out_df.to_parquet(out, index=False)
    print(f"[load] wrote corpus: {len(out_df):,} jobs -> {out}")
    print(f"[load] categories:\n{out_df['category'].value_counts()}")
    return out_df


if __name__ == "__main__":
    build_corpus(force=True)
