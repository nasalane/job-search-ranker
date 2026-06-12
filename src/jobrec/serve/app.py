"""Streamlit demo UI for the explainable job recommender.

Run with:  PYTHONPATH=src streamlit run src/jobrec/serve/app.py
"""
from __future__ import annotations

import os
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", ".."))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "..", "src"))

import pandas as pd
import streamlit as st

from jobrec.serve import service

st.set_page_config(page_title="Explainable Job Recommender", layout="wide")
st.title("Explainable Job Recommender")


@st.cache_resource
def _system():
    s = service.get_system()
    # Warm the query encoder so the first user query reflects steady-state latency.
    try:
        s.retrievers["dense"].encode_query("warmup")
    except Exception:
        pass
    return s


with st.spinner("Loading model + corpus (first run encodes/loads embeddings)…"):
    _system()


def timed_call(fn, *args, **kwargs):
    """Run a service call and return (results, elapsed_ms)."""
    t0 = time.perf_counter()
    results = fn(*args, **kwargs)
    return results, (time.perf_counter() - t0) * 1000.0


def show_latency(results, elapsed_ms):
    c1, c2, c3 = st.columns(3)
    c1.metric("Inference time", f"{elapsed_ms:.0f} ms")
    c2.metric("Throughput", f"{1000.0 / elapsed_ms:.0f} q/s" if elapsed_ms else "—")
    c3.metric("Results", len(results))
    st.caption("End-to-end: hybrid retrieval → 20 features → LambdaMART rerank → "
               "SHAP explanations (single CPU core).")

mode = st.sidebar.radio("Mode", ["Search (free text)", "Recommend (profile)"])
k = st.sidebar.slider("Results", 3, 20, 8)


def render(results):
    for i, r in enumerate(results, 1):
        with st.container(border=True):
            c1, c2 = st.columns([3, 1])
            c1.markdown(f"**{i}. {r['title']}** — {r['company'] or 'Unknown'}  \n"
                        f"`{r['category']}` · {r['location'] or 'n/a'}"
                        f"{' · 🏠 remote' if r['remote'] else ''}")
            c2.metric("score", f"{r['score']:.2f}")
            if r["reasons"]:
                st.markdown("**Why this job:**")
                for reason in r["reasons"]:
                    st.markdown(f"- {reason}")
            if r["matched_skills"]:
                st.caption("Matched skills: " + ", ".join(r["matched_skills"]))
            if r["attributions"]:
                attr = pd.Series(r["attributions"]).sort_values()
                top = pd.concat([attr.head(4), attr.tail(4)]).drop_duplicates()
                st.bar_chart(top, horizontal=True)


if mode.startswith("Search"):
    q = st.text_input("Search jobs", "senior data engineer aws spark snowflake")
    if st.button("Search", type="primary") and q.strip():
        results, elapsed = timed_call(service.search, q, k)
        show_latency(results, elapsed)
        render(results)
else:
    skills = st.text_input("Your skills (comma separated)", "python, sql, spark, aws")
    role = st.text_input("Desired role", "data engineer")
    col1, col2, col3 = st.columns(3)
    location = col1.text_input("Location (optional)", "")
    remote = col2.checkbox("Remote only")
    seniority = col3.select_slider("Seniority",
                                   options=[0, 1, 2, 3, 4, 5, 6], value=3)
    if st.button("Recommend", type="primary"):
        skill_list = [s.strip().lower() for s in skills.split(",") if s.strip()]
        results, elapsed = timed_call(
            service.recommend, skills=skill_list, desired_role=role,
            location=location, remote=remote or None, seniority=seniority, k=k)
        show_latency(results, elapsed)
        render(results)
