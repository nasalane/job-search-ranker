"""Statistical significance & uncertainty for evaluation metrics.

Per-query metric values let us put confidence intervals on the mean and run
paired tests between systems (the same queries scored by both), which is the
correct, higher-powered design for ranking comparisons.
"""
from __future__ import annotations

import numpy as np
from scipy import stats


def bootstrap_ci(values, n_boot: int = 1000, ci: float = 0.95,
                 seed: int = 42) -> tuple[float, float, float]:
    """Percentile bootstrap CI for the mean. Returns (mean, low, high)."""
    v = np.asarray(values, dtype=float)
    if v.size == 0:
        return 0.0, 0.0, 0.0
    rng = np.random.default_rng(seed)
    means = v[rng.integers(0, v.size, size=(n_boot, v.size))].mean(axis=1)
    lo, hi = np.percentile(means, [(1 - ci) / 2 * 100, (1 + ci) / 2 * 100])
    return float(v.mean()), float(lo), float(hi)


def paired_test(a, b, n_boot: int = 1000, seed: int = 42) -> dict:
    """Compare two systems on per-query metric arrays ``a`` and ``b`` (aligned).

    Reports the mean difference (a - b), a bootstrap CI on that difference, a
    Wilcoxon signed-rank p-value (non-parametric, paired), and Cohen's d_z.
    """
    a, b = np.asarray(a, float), np.asarray(b, float)
    assert a.shape == b.shape, "paired arrays must align by query"
    d = a - b
    rng = np.random.default_rng(seed)
    boot = d[rng.integers(0, d.size, size=(n_boot, d.size))].mean(axis=1)
    lo, hi = np.percentile(boot, [2.5, 97.5])

    if np.allclose(d, 0):
        p = 1.0
    else:
        try:
            p = float(stats.wilcoxon(a, b, zero_method="zsplit").pvalue)
        except ValueError:
            p = float(stats.ttest_rel(a, b).pvalue)
    dz = float(d.mean() / d.std(ddof=1)) if d.std(ddof=1) > 0 else 0.0
    return {
        "mean_a": float(a.mean()), "mean_b": float(b.mean()),
        "delta": float(d.mean()), "ci95": (float(lo), float(hi)),
        "p_value": p, "cohens_dz": dz,
        "significant": bool(p < 0.05 and (lo > 0 or hi < 0)),
    }
