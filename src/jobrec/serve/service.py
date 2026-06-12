"""Serving logic shared by the API and the Streamlit UI.

Wraps the assembled system into ``search`` (free-text) and ``recommend``
(structured profile) calls that each return ranked jobs with explanations.
"""
from __future__ import annotations

from functools import lru_cache

from ..data.benchmark import Query
from ..rank.retrievers import tokenize


@lru_cache(maxsize=1)
def get_system():
    from ..system import build_system
    return build_system()


def _query_from_text(text: str, skills=None, location="", remote=None,
                     seniority=2, min_salary=None) -> Query:
    skills = skills or [t for t in tokenize(text)]
    return Query(qid="live", qtype="text", query_text=text, skills=list(skills),
                 location=location or "", remote=remote, seniority=seniority,
                 min_salary=min_salary)


def _result(system, query, ranked) -> list[dict]:
    out = []
    for r in ranked:
        if system.explainer is not None:
            e = system.explainer.explain(query, r["job_id"], r["features"])
        else:
            row = system.corpus.iloc[r["job_id"]]
            e = {"job_id": r["job_id"], "title": row["title"],
                 "company": row["company"], "location": row["location"],
                 "category": row["category"], "matched_skills": [], "reasons": [],
                 "attributions": {}}
        row = system.corpus.iloc[r["job_id"]]
        e.update({"score": r["score"], "skills": list(row["skills"]),
                  "remote": bool(row["remote"]), "seniority": int(row["seniority"])})
        out.append(e)
    return out


def search(text: str, k: int = 10) -> list[dict]:
    system = get_system()
    q = _query_from_text(text)
    ranked = system.pipeline.rank(q, top_k=k)
    return _result(system, q, ranked)


def recommend(skills: list[str], desired_role: str = "", location: str = "",
              remote: bool | None = None, seniority: int = 2,
              min_salary: float | None = None, k: int = 10) -> list[dict]:
    system = get_system()
    qtext = (desired_role + " " + " ".join(skills[:3])).strip()
    q = Query(qid="live", qtype="profile", query_text=qtext, skills=list(skills),
              location=location, remote=remote, seniority=seniority,
              min_salary=min_salary, target_category=desired_role)
    ranked = system.pipeline.rank(q, top_k=k)
    return _result(system, q, ranked)
