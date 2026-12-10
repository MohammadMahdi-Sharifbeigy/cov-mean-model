"""Statistics for Figure 2 and supplementary figure 5, computed exactly as in mean-cov-model.ipynb.

Run from the project root with the project environment:
    env/Scripts/python.exe R/export_stats.py

Writes to R/data/:
  stats_folds.csv        fold-level metrics (mean over units per fold), as in the notebook's boxplots
  stats_pairwise.csv     every model pair per step and metric, as in plot_statistics_heatmap
  stats_improvement.csv  share of units significantly improved, as in plot_model_metric_improvement,
                         for the comparisons in the notebook's COMPARISON_CONFIG only
"""
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy import stats
from scipy.stats import wilcoxon
from statsmodels.stats.multitest import multipletests

ROOT = Path(__file__).resolve().parents[1]
os.chdir(ROOT)
OUT = ROOT / "R" / "data"
OUT.mkdir(parents=True, exist_ok=True)

STEPS = ["step1", "step2", "step3", "step4", "step5", "step6"]
# Model order of plot_statistics_heatmap
ITEMS = ["Zero / Identity", "Baseline / Identity", "Conditional / Identity", "Conditional / Shared", "Baseline / Shared"]
HIGHER_IS_BETTER = {"pearson": True, "pearson_pooled": True, "r2": True, "mse": False}
THRESHOLDS = {"pearson": 0.015, "pearson_pooled": 0.015, "r2": 0.01, "mse": 0.01}
COMPARISON_CONFIG = {
    "step1": [("Baseline / Identity", "Zero / Identity")],
    "step2": [("Baseline / Identity", "Zero / Identity"), ("Conditional / Identity", "Baseline / Identity")],
    "step3": [("Conditional / Identity", "Baseline / Identity"), ("Conditional / Shared", "Conditional / Identity")],
    "step4": [("Conditional / Shared", "Conditional / Identity"), ("Baseline / Shared", "Conditional / Identity"),
              ("Conditional / Shared", "Baseline / Shared")],
    "step5": [("Conditional / Shared", "Conditional / Identity"), ("Conditional / Shared", "Baseline / Shared")],
    "step6": [("Conditional / Shared", "Conditional / Identity"), ("Conditional / Shared", "Baseline / Shared")],
}

# ---------------------------------------------------------------- fold-level metrics
# As notebook cell 104: per fold, np.nanmean over the per-unit lists of per-trial validation metrics that the training
# loop restores from fold_<k>_raw_arrays_others.pt (fm['corr'], fm['r2'], fm['mse']); pearson_pooled as cell 105:
# pearson_across_trials_others.csv averaged over units per fold.
MODELS = ["Zero / Identity", "Baseline / Identity", "Baseline / Shared", "Conditional / Identity", "Conditional / Shared"]
rows = []
for step in STEPS:
    for label in MODELS:
        d = f"metrics_csv/synthetic/{step}/{label.replace(' ', '_').replace('/', '-')}"
        for fold in range(10):
            raw = torch.load(f"{d}/fold_{fold}_raw_arrays_others.pt", weights_only=False, map_location="cpu")
            rows.append({"step": step, "model_label": label, "fold": fold,
                         "pearson": np.nanmean(raw["corr_valid"]), "r2": np.nanmean(raw["r2_valid"]),
                         "mse": np.nanmean(raw["mse_valid"])})
folds = pd.DataFrame(rows)
pooled = (pd.read_csv("metrics_csv/synthetic/pearson_across_trials_others.csv")
          .groupby(["step", "model_label", "fold"], as_index=False)["pearson_pooled"].mean())
folds = folds.merge(pooled, on=["step", "model_label", "fold"], how="left")
folds.to_csv(OUT / "stats_folds.csv", index=False)
print(f"wrote R/data/stats_folds.csv ({len(folds)} rows)")

# ---------------------------------------------------------------- pairwise tests (plot_statistics_heatmap)
rows = []
for step in STEPS:
    for metric in HIGHER_IS_BETTER:
        pivot = folds[folds["step"] == step].pivot(index="fold", columns="model_label", values=metric)
        n = len(ITEMS)
        raw_p = np.full((n, n), np.nan)
        eff = np.zeros((n, n))
        nd = np.zeros((n, n), dtype=bool)
        for i in range(n):
            for j in range(n):
                if i == j:
                    continue
                pair = pivot[[ITEMS[i], ITEMS[j]]].dropna()
                a, b = pair[ITEMS[i]].values, pair[ITEMS[j]].values
                if len(a) < 5:
                    continue
                delta = np.mean(a) - np.mean(b)
                if abs(delta) < THRESHOLDS[metric]:
                    nd[i, j] = True
                    continue
                eff[i, j] = delta
                if i > j:
                    d = a - b
                    if np.all(d == 0):
                        p = 1.0
                    else:
                        try:
                            _, p = stats.wilcoxon(a, b, alternative="two-sided")
                        except Exception:
                            p = np.nan
                    raw_p[i, j] = p
        lower = np.tril(np.ones((n, n), bool), k=-1)
        vec = raw_p[lower]
        valid = ~np.isnan(vec)
        adj = np.full((n, n), np.nan)
        tmp = vec.copy()
        if valid.any():
            tmp[valid] = multipletests(vec[valid], alpha=0.05, method="fdr_bh")[1]
        adj[lower] = tmp
        for i in range(n):
            for j in range(i + 1, n):
                adj[i, j] = adj[j, i]
                raw_p[i, j] = raw_p[j, i]
        sign = 1.0 if HIGHER_IS_BETTER[metric] else -1.0
        for i in range(n):
            for j in range(n):
                if i != j:
                    rows.append({"step": step, "metric": metric, "row": ITEMS[i], "col": ITEMS[j],
                                 "delta": eff[i, j], "advantage": sign * eff[i, j], "nd": nd[i, j],
                                 "p_raw": raw_p[i, j], "p_adj": adj[i, j]})
pd.DataFrame(rows).to_csv(OUT / "stats_pairwise.csv", index=False)
print(f"wrote R/data/stats_pairwise.csv ({len(rows)} rows)")

# ---------------------------------------------------------------- improvement (plot_model_metric_improvement)
def pool_metric(step, label, key):
    """All folds' per-unit per-trial values -> (n_units, total_trials), as _pool_metric in the notebook."""
    d = f"metrics_csv/synthetic/{step}/{label.replace(' ', '_').replace('/', '-')}"
    arrays = [np.array(torch.load(f"{d}/fold_{k}_raw_arrays_others.pt", weights_only=False,
                                  map_location="cpu")[key], dtype=float) for k in range(10)]
    return np.concatenate(arrays, axis=1)


rows = []
for step, pairs in COMPARISON_CONFIG.items():
    for y_label, x_label in pairs:
        for metric, key in [("mse", "mse_valid"), ("pearson", "corr_valid"), ("r2", "r2_valid")]:
            base, model = pool_metric(step, x_label, key), pool_metric(step, y_label, key)
            pvals, better = [], []
            for u in range(base.shape[0]):
                b, m = base[u], model[u]
                if metric in ("pearson", "r2"):
                    b, m = np.nan_to_num(b, nan=0.0), np.nan_to_num(m, nan=0.0)
                try:
                    _, p = wilcoxon(b, m)
                except ValueError:
                    p = 1.0
                pvals.append(p)
                better.append(np.nanmean(m) < np.nanmean(b) if metric == "mse" else np.nanmean(m) > np.nanmean(b))
            # get_proportions of plot_model_metric_improvement
            reject = multipletests(np.nan_to_num(pvals, nan=1.0), alpha=0.05, method="fdr_bh")[0]
            sig = sum(1 for rejected, b in zip(reject, better) if rejected and b)
            total = len(pvals)
            # the notebook's "no significant improvement" split by the same test: rejected but not better = worse
            worse = sum(1 for rejected, b in zip(reject, better) if rejected and not b)
            rows.append({"step": step, "model": y_label, "reference": x_label, "metric": metric,
                         "significant": sig / total, "no_significant_improvement": (total - sig) / total,
                         "significantly_worse": worse / total, "not_significant": (total - sig - worse) / total})
    print(f"  {step}: improvement done")
pd.DataFrame(rows).to_csv(OUT / "stats_improvement.csv", index=False)
print(f"wrote R/data/stats_improvement.csv ({len(rows)} rows)")
