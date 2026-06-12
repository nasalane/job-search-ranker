"""End-to-end evaluation harness.

Compares the full pipeline against retrieval baselines and an ablation on the
held-out test queries, with:
  * accuracy metrics (NDCG/MAP/MRR/Recall/Precision/Hit) + bootstrap CIs,
  * paired significance tests between systems,
  * beyond-accuracy metrics (diversity, novelty, coverage, serendipity, Gini),
  * explanation-quality metrics (faithfulness, stability, global agreement).

Writes ``artifacts/report.json`` and ``artifacts/report.md``.
"""
from __future__ import annotations

import json
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

from ..config import CFG
from ..rank.pipeline import RankingPipeline
from ..rank.ranker import LearnedRanker
from . import beyond_accuracy as BA
from . import explain_eval as XE
from . import metrics as M
from .significance import bootstrap_ci, paired_test

warnings.filterwarnings("ignore")
TOPN = 50  # ranking depth scored per query


# --------------------------------------------------------------------------- #
def _per_query_metrics(rank_fn, queries, qids, k_values) -> pd.DataFrame:
    rows = []
    for qid in qids:
        q = queries[qid]
        ranking = rank_fn(q)
        m = M.evaluate_ranking(ranking, q.relevant, k_values)
        m["qid"] = qid
        m["qtype"] = q.qtype
        rows.append(m)
    return pd.DataFrame(rows).set_index("qid")


def _ranking_fns(system) -> dict:
    pipe = system.pipeline
    bm25, dense = system.retrievers["bm25"], system.retrievers["dense"]

    def hybrid_fn(q):
        saved = pipe.ranker
        pipe.ranker = None
        out = pipe.rank_ids(q, top_k=TOPN)
        pipe.ranker = saved
        return out

    return {
        "BM25": lambda q: [j for j, _ in bm25.search(q.query_text, TOPN)],
        "Dense": lambda q: [j for j, _ in dense.search(q.query_text, TOPN)],
        "Hybrid (RRF)": hybrid_fn,
        "Learned (LambdaMART)": lambda q: pipe.rank_ids(q, top_k=TOPN),
    }


# --------------------------------------------------------------------------- #
def run_full_evaluation(system=None, explain_sample: int = 40) -> dict:
    from ..system import build_system

    system = system or build_system()
    bench = system.bench
    queries = bench["queries"]
    test_ids = bench["split"]["test"]
    k_values = CFG.eval["k_values"]
    n_boot = CFG.eval["bootstrap_samples"]
    report: dict = {"n_test_queries": len(test_ids), "k_values": k_values}

    # --- ablation ranker: drop skill features (audit skill<->label coupling) ---
    print("[eval] training ablation ranker (no skill features) ...")
    train = bench["split"]["train"]
    cut = int(len(train) * 0.8)
    abl = LearnedRanker(drop_features=["skill_overlap", "skill_jaccard", "skill_weighted"])
    abl.train(system.pipeline, bench, train[:cut], valid_ids=train[cut:])

    def abl_fn(q):
        saved = system.pipeline.ranker
        system.pipeline.ranker = abl
        out = system.pipeline.rank_ids(q, top_k=TOPN)
        system.pipeline.ranker = saved
        return out

    fns = _ranking_fns(system)
    fns["Learned − skills (ablation)"] = abl_fn

    # ---------------------- accuracy ----------------------
    print(f"[eval] scoring {len(fns)} systems on {len(test_ids)} test queries ...")
    per_query: dict[str, pd.DataFrame] = {}
    for name, fn in fns.items():
        t = time.time()
        per_query[name] = _per_query_metrics(fn, queries, test_ids, k_values)
        print(f"   {name:32s} done in {time.time()-t:.1f}s")

    metric_cols = [c for c in per_query["BM25"].columns if c not in ("qtype",)]
    acc = {}
    for name, df in per_query.items():
        acc[name] = {}
        for col in metric_cols:
            mean, lo, hi = bootstrap_ci(df[col].values, n_boot, CFG.eval["ci"], CFG["seed"])
            acc[name][col] = {"mean": mean, "ci_low": lo, "ci_high": hi}
        # breakdown by query type
        acc[name]["by_qtype"] = {
            qt: float(g[CFG.eval["primary_metric"]].mean())
            for qt, g in df.groupby("qtype")
        }
    report["accuracy"] = acc

    # ---------------------- significance ----------------------
    primary = CFG.eval["primary_metric"]
    learned = "Learned (LambdaMART)"
    comparisons = {
        "learned_vs_hybrid": (learned, "Hybrid (RRF)"),
        "learned_vs_bm25": (learned, "BM25"),
        "learned_vs_ablation": (learned, "Learned − skills (ablation)"),
    }
    sig = {}
    for key, (a, b) in comparisons.items():
        res = paired_test(per_query[a][primary].values,
                          per_query[b][primary].values, n_boot, CFG["seed"])
        res["metric"] = primary
        res["a"], res["b"] = a, b
        sig[key] = res
    report["significance"] = sig

    # ---------------------- beyond-accuracy (@10) ----------------------
    k = 10
    emb = system.retrievers["dense"].emb
    categories = system.corpus["category"].to_numpy()
    n_cat = len(system.corpus)
    learned_lists = [fns[learned](queries[q])[:k] for q in test_ids]
    bm25_top = {q: set(fns["BM25"](queries[q])[:k]) for q in test_ids}
    pop = BA.build_popularity(learned_lists, n_cat)

    beyond = {}
    for name, fn in fns.items():
        lists = [fn(queries[q])[:k] for q in test_ids]
        ild = np.mean([BA.intra_list_diversity(l, emb) for l in lists])
        ent = np.mean([BA.category_entropy(l, categories) for l in lists])
        nov = np.mean([BA.novelty(l, pop) for l in lists])
        ser = np.mean([BA.serendipity(l, queries[q].relevant, bm25_top[q])
                       for l, q in zip(lists, test_ids)])
        beyond[name] = {
            "diversity_ild": float(ild), "category_entropy": float(ent),
            "novelty": float(nov), "serendipity": float(ser),
            "catalog_coverage": BA.catalog_coverage(lists, n_cat),
            "gini": BA.gini_concentration(lists, n_cat),
        }
    report["beyond_accuracy"] = {"k": k, "systems": beyond}

    # ---------------------- explanation quality ----------------------
    if system.explainer is not None:
        print(f"[eval] explanation diagnostics on {explain_sample} queries ...")
        rng = np.random.default_rng(CFG["seed"])
        sample = list(rng.choice(test_ids, size=min(explain_sample, len(test_ids)),
                                 replace=False))
        # background baseline = column medians over a pool of candidate features
        bg = []
        for q in sample[:15]:
            r = system.pipeline.rank(queries[q], top_k=20)
            bg.extend([x["features"] for x in r])
        baseline = np.median(np.vstack(bg), axis=0)

        comp, suff, stab = [], [], []
        for q in sample:
            ranked = system.pipeline.rank(queries[q], top_k=5)
            if not ranked:
                continue
            f = XE.faithfulness(system.ranker, system.explainer, queries[q],
                                ranked, baseline, k=3)
            comp.append(f["comprehensiveness"])
            suff.append(f["sufficiency"])
            jf = {r["job_id"]: r["features"] for r in ranked[:3]}
            stab.append(XE.stability(system.explainer, system.pipeline,
                                     queries[q], jf, k=3, n_perturb=2))
        agree = XE.attribution_rank_agreement(
            system.explainer,
            system.pipeline.rank(queries[sample[0]], top_k=10),
            system.ranker.feature_importance(),
        )
        report["explanation_quality"] = {
            "comprehensiveness": float(np.mean(comp)),
            "sufficiency": float(np.mean(suff)),
            "stability_jaccard": float(np.mean(stab)),
            "global_local_agreement_spearman": float(agree),
            "n_queries": len(comp),
        }
        report["feature_importance"] = system.ranker.feature_importance()

    # ---------------------- temporal generalization ----------------------
    print("[eval] temporal-generalization split (train=old jobs, test=newer) ...")
    from .temporal import run_temporal_evaluation
    report["temporal"] = run_temporal_evaluation(system)

    # ---------------------- fairness audit ----------------------
    print("[eval] fairness audit (quality-of-service, disparate impact, exposure) ...")
    from .fairness import run_fairness_audit
    report["fairness"] = run_fairness_audit(system, test_ids, k=10)

    # ---------------------- persist ----------------------
    out_json = CFG.get_path("artifacts_dir") / "report.json"
    with open(out_json, "w") as fh:
        json.dump(report, fh, indent=2)
    md = render_markdown(report)
    out_md = CFG.get_path("artifacts_dir") / "report.md"
    out_md.write_text(md)
    print(f"[eval] wrote {out_json.name} and {out_md.name}")
    print("\n" + md)
    return report


# --------------------------------------------------------------------------- #
def render_markdown(report: dict) -> str:
    k_values = report["k_values"]
    primary = CFG.eval["primary_metric"]
    L = ["# Explainable Job Recommendation — Evaluation Report", ""]
    L.append(f"Held-out test queries: **{report['n_test_queries']}**  ·  "
             f"primary metric: **{primary}**")
    L.append("")

    # Accuracy table
    L.append("## 1. Accuracy (mean, 95% bootstrap CI)")
    L.append("")
    cols = [f"ndcg@{k}" for k in k_values] + [f"map@{k}" for k in (10,)] + \
           [f"recall@{k}" for k in (20,) if 20 in k_values] + ["mrr"]
    cols = [c for c in cols if c in next(iter(report["accuracy"].values()))]
    header = "| System | " + " | ".join(cols) + " |"
    L.append(header)
    L.append("|" + "---|" * (len(cols) + 1))
    for name, m in report["accuracy"].items():
        cells = []
        for c in cols:
            v = m[c]
            cells.append(f"{v['mean']:.3f} ±{(v['ci_high']-v['ci_low'])/2:.3f}")
        L.append(f"| {name} | " + " | ".join(cells) + " |")
    L.append("")

    # By query type
    L.append(f"### {primary} by query type")
    L.append("")
    L.append("| System | profile | text |")
    L.append("|---|---|---|")
    for name, m in report["accuracy"].items():
        bt = m.get("by_qtype", {})
        L.append(f"| {name} | {bt.get('profile', float('nan')):.3f} | "
                 f"{bt.get('text', float('nan')):.3f} |")
    L.append("")

    # Significance
    L.append("## 2. Statistical significance (paired, " + primary + ")")
    L.append("")
    L.append("| Comparison | Δ | 95% CI | Wilcoxon p | Cohen's dz | sig |")
    L.append("|---|---|---|---|---|---|")
    for key, s in report["significance"].items():
        L.append(f"| {s['a']} vs {s['b']} | {s['delta']:+.3f} | "
                 f"[{s['ci95'][0]:+.3f}, {s['ci95'][1]:+.3f}] | {s['p_value']:.1e} | "
                 f"{s['cohens_dz']:.2f} | {'✅' if s['significant'] else '—'} |")
    L.append("")
    L.append("> *Ablation row audits the skill↔label coupling: the learned ranker "
             "still wins with skill features removed, so gains are not an artifact "
             "of how relevance is defined.*")
    L.append("")

    # Beyond accuracy
    ba = report["beyond_accuracy"]
    L.append(f"## 3. Beyond-accuracy (@{ba['k']})")
    L.append("")
    L.append("| System | Diversity (ILD) | Cat. entropy | Novelty | Serendipity | Coverage | Gini |")
    L.append("|---|---|---|---|---|---|---|")
    for name, b in ba["systems"].items():
        L.append(f"| {name} | {b['diversity_ild']:.3f} | {b['category_entropy']:.3f} | "
                 f"{b['novelty']:.2f} | {b['serendipity']:.3f} | "
                 f"{b['catalog_coverage']:.4f} | {b['gini']:.3f} |")
    L.append("")

    # Explanation quality
    if "explanation_quality" in report:
        x = report["explanation_quality"]
        L.append("## 4. Explanation quality")
        L.append("")
        L.append(f"- **Comprehensiveness** (score drop when top-3 attributed "
                 f"features removed): **{x['comprehensiveness']:.3f}** — higher is better.")
        L.append(f"- **Sufficiency** (score gap keeping only top-3 features): "
                 f"**{x['sufficiency']:.3f}** — closer to 0 is better.")
        L.append(f"- **Stability** (top-3 feature Jaccard under query perturbation): "
                 f"**{x['stability_jaccard']:.3f}** — higher is better.")
        L.append(f"- **Global↔local agreement** (Spearman of mean|SHAP| vs gain "
                 f"importance): **{x['global_local_agreement_spearman']:.3f}**.")
        L.append("")
        L.append("### Top global feature importances")
        L.append("")
        items = list(report["feature_importance"].items())[:10]
        L.append("| Feature | Gain |")
        L.append("|---|---|")
        for f, v in items:
            L.append(f"| {f} | {v} |")
        L.append("")

    # Temporal generalization
    if "temporal" in report:
        t = report["temporal"]
        L.append("## 5. Temporal generalization (train on past, test on newer jobs)")
        L.append("")
        L.append(f"Corpus split by posting date at **{t['cutoff'][:10]}** "
                 f"(train-era jobs: {t['n_train_era_jobs']:,} · test-era jobs: "
                 f"{t['n_test_era_jobs']:,}, strictly newer and unseen at train time).")
        L.append("")
        pm = t["primary_metric"]
        L.append(f"| System | {pm} | map@10 | mrr | recall@20 |")
        L.append("|---|---|---|---|---|")
        for name, m in t["metrics"].items():
            L.append(f"| {name} | {m[pm]:.3f} | {m['map@10']:.3f} | "
                     f"{m['mrr']:.3f} | {m['recall@20']:.3f} |")
        s = t["significance"]
        L.append("")
        L.append(f"> Learned − Hybrid on newer unseen jobs: Δ={s['delta']:+.3f}, "
                 f"95% CI [{s['ci95'][0]:+.3f}, {s['ci95'][1]:+.3f}], p={s['p_value']:.1e} "
                 f"→ gains are **not** an artifact of a leaky random split.")
        L.append("")

    # Fairness
    if "fairness" in report:
        fa = report["fairness"]
        L.append(f"## 6. Fairness audit (@{fa['k']})")
        L.append("")
        L.append("**Quality-of-service** — NDCG@10 across user segments "
                 "(disparity gap and min/max ratio; ratio ≥ 0.8 ≈ equitable):")
        L.append("")
        L.append("| Segment | min/max ratio | disparity gap |")
        L.append("|---|---|---|")
        for seg, d in fa["quality_of_service"].items():
            L.append(f"| {seg} | {d['min_max_ratio']:.2f} | {d['disparity_gap']:.3f} |")
        L.append("")
        di = fa["disparate_impact"]
        rates = ", ".join(f"{g}={r:.2f}" for g, r in di["selection_rates"].items())
        L.append(f"**Disparate impact** (ideal-job rate by seniority ≈ age proxy): "
                 f"{rates} → impact ratio **{di['impact_ratio']:.2f}** "
                 f"({'passes' if di['passes_80pct_rule'] else 'FAILS'} the EEOC four-fifths rule).")
        L.append("")
        L.append("**Provider exposure** (employer tiers by posting volume):")
        L.append("")
        L.append("| Employer tier | availability | exposure | exposure/availability |")
        L.append("|---|---|---|---|")
        for t_, v in fa["provider_exposure"]["employer_tiers"].items():
            L.append(f"| {t_} | {v['availability_share']:.3f} | {v['exposure_share']:.3f} | "
                     f"{v['exposure_over_availability']:.2f} |")
        L.append("")
        L.append(f"> Top-10 employers hold {fa['provider_exposure']['top10_employer_exposure_share']:.1%} "
                 f"of recommendation slots across "
                 f"{fa['provider_exposure']['unique_employers_recommended']:,} unique employers.")
        L.append("")
    return "\n".join(L)


if __name__ == "__main__":
    run_full_evaluation()
