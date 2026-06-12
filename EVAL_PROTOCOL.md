# Evaluation Protocol

This document states exactly how the system is evaluated and why the results are
trustworthy. The guiding principle: **be transparent about a semi-synthetic
benchmark, and lean on comparative rigor (baselines + ablations + significance)
rather than on absolute numbers.**

## 1. The relevance problem

The public dataset has rich content but **no observed user→job labels** (clicks,
applies). So a ground-truth relevance signal has to be constructed. We use a
transparent, fully-specified **graded utility model** rather than a black box.

For a query `q` (a user profile or a search string with an intended role) and a
candidate job `j`:

```
gate(q,j)    = 1.0   if  j.category == q.target_category      # exact role
             = 0.5   if  j.family   == q.target_family        # adjacent role
             = 0.0   otherwise

skill(q,j)   = IDF-weighted fraction of q's skills present in j   ∈ [0,1]
loc/sen/sal  = location, seniority, salary fit bonuses (0 when no preference)

fit(q,j)     = 0.90·skill + 0.06·loc + 0.02·sen + 0.02·sal
utility(q,j) = gate · fit
grade(q,j)   = 3 if utility ≥ 0.70 ; 2 if ≥ 0.55 ; 1 if ≥ 0.40 ; else 0
```

This yields graded relevance in `{0,1,2,3}`. Because relevance is computed
**against the entire corpus**, there is *no pooling bias* — Recall is defined
against the complete relevant set. Tuned thresholds give a realistic
recommendation setting: median ≈ 320 relevant and ≈ 14 "ideal" (grade-3) jobs
per query (no empty queries).

## 2. Why this is leak-free where it matters

The dominant term in the label is the candidate's **category/family**
(`job_title_short`). That label is **never given to the ranker as a feature**
(see `features/structured.py::FEATURE_NAMES` — there is no category feature). The
ranker must *recover* role fit from observable signals (text-match scores, skill
overlap, seniority, location, recency). So category-anchored relevance is a
genuine ranking task, not a lookup.

The skill / location / seniority terms in the label **do** overlap with model
features by construction. We do not hide this — we audit it (§4) and we report
text-only baselines (BM25, dense) that cannot see any structured signal.

## 3. Splits and queries

- **600 queries**: 400 profile (recommendation) + 200 free-text (search), the
  latter of mixed difficulty (some omit the role entirely → skills-only).
- **Deterministic 50/50 train/test split**, stratified by query type. The ranker
  trains only on train queries; all reported metrics are on the held-out test
  queries. Seeds are fixed (`config.yaml: seed`).
- **Temporal generalization split** (`eval/temporal.py`) — the corpus is also
  split *by posting date* (80th-percentile cutoff): the ranker trains with
  candidate pools drawn only from older "train-era" jobs and is evaluated against
  strictly newer, disjoint "test-era" jobs it never saw. This is the realistic
  deployment regime (new postings arrive continuously) and removes any item-level
  leakage a random split could permit. The learned ranker still wins decisively
  here (NDCG@10 0.50 vs 0.20, p≈1e-44).

## 4. What we measure

**Accuracy** — NDCG@{1,5,10,20} (graded, `2^rel−1` gains), MAP@10, MRR,
Precision@k, Recall@k, HitRate@k, R-precision. Each reported as a mean with a
**95% percentile-bootstrap CI** over per-query values.

**Significance** — systems are compared **paired** on the same queries with a
Wilcoxon signed-rank test, a bootstrap CI on the mean difference, and Cohen's
dₖ effect size. A comparison is "significant" only if `p < 0.05` *and* the
difference CI excludes 0.

**Ablation (leakage audit)** — a second ranker is trained with the skill
features removed (`Learned − skills`). It still beats every baseline, and the
full ranker beats it significantly — so the headline gains are not an artifact
of the skill↔label coupling.

**Beyond-accuracy** (@10) — intra-list diversity (ILD over embeddings), category
entropy, novelty (self-information vs. an interaction-free popularity proxy),
serendipity (relevant *and* unexpected vs. a BM25 baseline), catalog coverage,
and Gini concentration (popularity bias).

**Explanation quality** —
- *Comprehensiveness*: score drop when the top-3 SHAP-attributed features are
  masked (higher = attributions are faithful).
- *Sufficiency*: score gap when only the top-3 are kept (≈0 = they suffice).
- *Stability*: Jaccard of the top-3 attributed features under query perturbation
  (drop one skill); higher = more robust.
- *Global↔local agreement*: Spearman between mean |SHAP| and the model's gain
  importances.

**Fairness** (`eval/fairness.py`) — three axes, since job recommendation is a
legally-sensitive domain:

- *Quality-of-service*: NDCG@10 across user segments (query type, target role,
  seniority band), reported with the disparity gap and min/max ratio.
- *Disparate impact*: an EEOC **four-fifths-rule** screen on the rate of
  receiving ≥1 ideal job, by seniority band (used as a transparent **age proxy**,
  since the data has no real demographics).
- *Provider exposure*: employers tiered by posting volume; exposure share vs.
  availability share to detect long-tail starvation and concentration.

These are descriptive audits, not guarantees — the value is that the system
*measures* disparities (and indeed surfaces one: NDCG varies ~0.55× across roles).

## 5. Reproducing

```bash
make data && make train && make eval     # -> artifacts/report.{json,md}
make test                                # metric implementations are unit-tested
```

Everything is seeded; embeddings and the trained ranker are cached under
`artifacts/`.

## 6. Limitations & extensions

- Relevance is **constructed**, not observed. Absolute scores are less meaningful
  than the **relative** comparisons, ablations, and significance tests.
- The data layer is intentionally pluggable: dropping in a dataset with real
  apply/click labels (e.g. the CareerBuilder Job Recommendation Challenge) would
  let the same metrics, ranker and explanations report **observed-label** numbers
  with no code changes beyond the loader.
- The corpus is data/analytics roles only (~10 categories), which keeps the
  benchmark clean and laptop-sized; broadening the dataset broadens coverage.
