"""Occupation taxonomy used for graded relevance and seniority parsing.

The dataset's ``job_title_short`` field is a small set of standardized roles.
We group related roles into families so a candidate from an *adjacent* role can
receive partial (graded) relevance rather than a hard 0/1 label — this makes
NDCG meaningful and reflects how a real seeker views "close" roles.
"""
from __future__ import annotations

# Role families. Roles in the same family are considered adjacent.
CATEGORY_GROUPS: dict[str, str] = {
    "Data Analyst": "analyst",
    "Senior Data Analyst": "analyst",
    "Business Analyst": "analyst",
    "Data Scientist": "science",
    "Senior Data Scientist": "science",
    "Machine Learning Engineer": "science",
    "Data Engineer": "engineering",
    "Senior Data Engineer": "engineering",
    "Cloud Engineer": "engineering",
    "Software Engineer": "engineering",
}

# Seniority signal parsed from the full title text.
SENIORITY_LEVELS: dict[str, int] = {
    "intern": 0,
    "junior": 1,
    "associate": 1,
    "entry": 1,
    "mid": 2,
    "": 2,  # default / unspecified
    "senior": 3,
    "sr": 3,
    "lead": 4,
    "staff": 4,
    "principal": 5,
    "manager": 4,
    "head": 5,
    "director": 6,
}

SENIORITY_KEYWORDS = [
    ("principal", 5),
    ("director", 6),
    ("head of", 5),
    ("staff", 4),
    ("lead", 4),
    ("manager", 4),
    ("senior", 3),
    ("sr.", 3),
    ("sr ", 3),
    ("junior", 1),
    ("jr.", 1),
    ("associate", 1),
    ("entry", 1),
    ("intern", 0),
]


def family_of(category: str) -> str:
    return CATEGORY_GROUPS.get(category, "other")


def parse_seniority(title: str) -> int:
    """Return an ordinal seniority level (0=intern ... 6=director)."""
    t = (title or "").lower()
    for kw, level in SENIORITY_KEYWORDS:
        if kw in t:
            return level
    return 2  # mid-level default
