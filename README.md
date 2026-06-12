# Job Recommendation System

A hybrid **search + recommendation** engine over real job postings that ranks
jobs for a user (profile *or* free-text query), explains every recommendation,
and is evaluated **rigorously**: held-out queries, bootstrap confidence
intervals, paired significance tests, ablations, and beyond-accuracy + XAI
metrics.

```mermaid
flowchart LR

    %% Input
    Q([User Query / Profile])

    %% Retrieval Layer
    subgraph RET["Retrieval Layer"]
        BM25["BM25<br/>Lexical Search"]
        DENSE["MiniLM<br/>Dense Retrieval"]
    end

    %% Candidate Generation
    POOL["Hybrid Candidate Pool<br/>RRF Fusion (Top 100 Jobs)"]

    %% Feature Engineering Layer
    subgraph FE["Feature Engineering Layer"]
        FEAT["20+ Ranking Features<br/>• Skill overlap<br/>• Seniority match<br/>• Location fit<br/>• Salary fit<br/>• Recency<br/>• BM25 score<br/>• Embedding similarity<br/>• Experience match<br/>• Company signals"]
    end

    %% Ranking Layer
    subgraph RL["Ranking Layer"]
        RANK["LightGBM LambdaMART<br/>Learning-to-Rank"]
    end

    %% Output
    TOPK["Top-K Ranked Jobs"]

    %% Explainability Layer
    subgraph EXP["Explanation Layer"]
        SHAP["SHAP Attributions<br/>Feature Importance"]
        WHY["Natural-Language<br/>Why-this-Job Explanation"]
    end

    %% Flow
    Q --> BM25
    Q --> DENSE

    BM25 --> POOL
    DENSE --> POOL

    POOL --> FEAT
    FEAT --> RANK

    RANK --> TOPK

    TOPK --> SHAP
    TOPK --> WHY

    %% Styling
    classDef query fill:#FFE082,stroke:#F57F17,color:#000,stroke-width:2px;
    classDef retrieval fill:#90CAF9,stroke:#1565C0,color:#000,stroke-width:2px;
    classDef candidate fill:#B39DDB,stroke:#512DA8,color:#000,stroke-width:2px;
    classDef feature fill:#A5D6A7,stroke:#2E7D32,color:#000,stroke-width:2px;
    classDef ranking fill:#FFAB91,stroke:#D84315,color:#000,stroke-width:2px;
    classDef output fill:#CE93D8,stroke:#6A1B9A,color:#000,stroke-width:2px;
    classDef explain fill:#FFF59D,stroke:#F9A825,color:#000,stroke-width:2px;

    class Q query;
    class BM25,DENSE retrieval;
    class POOL candidate;
    class FEAT feature;
    class RANK ranking;
    class TOPK output;
    class SHAP,WHY explain;
```

## Results (held-out test set, 300 queries)

| System | NDCG@10 | MAP@10 | MRR | Recall@20 |
|---|---|---|---|---|
| BM25 | 0.202 | 0.342 | 0.621 | 0.037 |
| Dense (MiniLM) | 0.112 | 0.179 | 0.452 | 0.017 |
| Hybrid (RRF) | 0.188 | 0.303 | 0.573 | 0.031 |
| **Learned (LambdaMART)** | **0.476** | **0.686** | **0.912** | **0.061** |
| Learned − skills *(ablation)* | 0.347 | 0.533 | 0.821 | 0.051 |

The learned ranker beats every baseline with **p ≈ 1e-46** (Wilcoxon, paired)
and Cohen's dₖ ≈ 1.3. The ablation — which removes the skill features — still
beats the baselines, confirming the gains are **not** an artifact of how
relevance is defined. Full numbers, CIs, beyond-accuracy and explanation-quality
metrics are in [`artifacts/report.md`](artifacts/report.md) after you run eval.

### Robustness & responsible ML

- **Temporal generalization** — split the corpus by posting date and train only on
  *older* jobs: the ranker still scores **NDCG@10 0.496 vs 0.195** (hybrid) on
  strictly newer, unseen postings (Δ +0.301, p≈1e-44). This rules out the leakage
  a random split could hide.
- **Fairness audit** (job recs are legally sensitive — EEOC, NYC Local Law 144):
  quality-of-service parity across user segments, an EEOC **four-fifths-rule**
  disparate-impact screen (seniority as an age proxy; impact ratio 0.89 → passes),
  and provider-side **exposure fairness** across employer tiers. The audit also
  surfaces a *real* weakness — NDCG varies 0.55× across roles — which is the point.
- **Scale** — a FAISS **HNSW** ANN retriever keeps dense search ~flat as the
  catalogue grows (1.6 ms at 1M vectors vs 13.6 ms brute force, ~99.6% recall).

## Data

Public dataset [`lukebarousse/data_jobs`](https://huggingface.co/datasets/lukebarousse/data_jobs)
— ~785k real postings scraped from Google Jobs (we sample 60k → ~45k after
cleaning). The standardized role (`job_title_short`) provides category labels;
`job_skills`, location, salary, schedule and remote flags provide structured
signals and explanation material.

Because the dataset has no real click/apply labels, relevance is a transparent
**graded utility model** anchored on the candidate's category/family (a label
the ranker never sees) plus skill/location/seniority fit. The methodology and
its leakage safeguards are documented in [EVAL_PROTOCOL.md](EVAL_PROTOCOL.md).

## Quickstart

```bash
make install                 # pip install -r requirements.txt
# macOS: LightGBM needs OpenMP  ->  brew install libomp

make data                    # download + corpus + benchmark   (~1–2 min)
make train                   # encode embeddings + train ranker (~1 min)
make eval                    # full evaluation -> artifacts/report.md
make test                    # unit tests (metrics + relevance)

make ui                      # Streamlit demo at localhost:8501
make api                     # FastAPI at localhost:8000  (POST /search, /recommend)
```

Example API call:

```bash
curl -s localhost:8000/recommend -H 'content-type: application/json' -d '{
  "skills": ["python","sql","spark","aws"], "desired_role":"data engineer",
  "seniority": 3, "k": 5}' | jq '.results[].reasons'
```

## Scale & latency

End-to-end ranking is **~30 ms/query** (p50) single-core — hybrid retrieval → 20
features → LambdaMART → SHAP. For catalogue scale, an optional FAISS HNSW index
(`FaissDenseRetriever`) replaces brute-force dense search; HNSW latency stays
roughly constant while brute force grows linearly:

| Catalogue size | Brute-force dense | FAISS HNSW | Speedup |
| --- | --- | --- | --- |
| 45k | 0.6 ms | 0.7 ms | 1× |
| 200k | 2.8 ms | 1.1 ms | 2.5× |
| 1M | 13.6 ms | 1.6 ms | 8× |

ANN recall vs exact top-10 is **0.996** — essentially lossless. Brute force is the
default so the reported metrics are exact; switch to ANN for production scale.
(FAISS + Torch both ship OpenMP — set `KMP_DUPLICATE_LIB_OK=TRUE` on macOS.)



## Configuration

All knobs live in [`config.yaml`](config.yaml): corpus size, retrieval depths and
the dense model, ranker hyper-parameters, benchmark sizes/thresholds, and
evaluation `k` values / bootstrap settings.

## Tools

![Python](https://img.shields.io/badge/Python-3776AB?style=for-the-badge&logo=python&logoColor=white)
![NumPy](https://img.shields.io/badge/NumPy-013243?style=for-the-badge&logo=numpy&logoColor=white)
![Pandas](https://img.shields.io/badge/Pandas-150458?style=for-the-badge&logo=pandas&logoColor=white)
![SciPy](https://img.shields.io/badge/SciPy-8CAAE6?style=for-the-badge&logo=scipy&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-F7931E?style=for-the-badge&logo=scikit-learn&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white)
![Hugging Face](https://img.shields.io/badge/Hugging%20Face-FFD21E?style=for-the-badge&logo=huggingface&logoColor=black)
![Sentence Transformers](https://img.shields.io/badge/Sentence--Transformers-0A9EDC?style=for-the-badge&logoColor=white)
![LightGBM](https://img.shields.io/badge/LightGBM-9ACD32?style=for-the-badge&logoColor=white)
![SHAP](https://img.shields.io/badge/SHAP-2C3E50?style=for-the-badge&logoColor=white)
![BM25](https://img.shields.io/badge/rank__bm25-5C5C5C?style=for-the-badge&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-009688?style=for-the-badge&logo=fastapi&logoColor=white)
![Uvicorn](https://img.shields.io/badge/Uvicorn-2094F3?style=for-the-badge&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white)
![pytest](https://img.shields.io/badge/pytest-0A9EDC?style=for-the-badge&logo=pytest&logoColor=white)
