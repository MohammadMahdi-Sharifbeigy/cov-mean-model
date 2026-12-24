from __future__ import annotations

import os
import time
from pathlib import Path

import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F

from scipy.stats import wilcoxon
from sklearn.decomposition import PCA

import traceback
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

import math
from typing import Tuple, Optional
from scipy import stats
from statsmodels.stats.multitest import multipletests
from matplotlib.colors import LinearSegmentedColormap

_MODEL_COLORS = {
'Zero / Identity': '#A9A9A9', # Gray
'Baseline / Identity': '#4878CF', # Blue
'Baseline / Shared': '#9B59B6', # Amethyst - great alternative for better differentiation
'Conditional / Identity': '#E87B2C', # Dark Orange
'Conditional / Shared': '#6ACC65', # Green
}

_COND_HUE = {
"real": "#0F8B8D", # teal
"step0": "#B5179E", # magenta
"step1": "#3A0CA3", # indigo
"step2": "#F77F00", # amber
"step2b": "#D62828", # crimson
"step3": "#8AC926", # apple green
"step3b": "#FFCA3A", # warm gold
"step4": "#4361EE", # royal blue (changed to contrast with teal and pink)
"step5": "#7209B7", # Deep Violet - very distinctive and fits the theme
"step6": "#06D6A0", # Emerald green - beta-factor synthetic covariance
}

def save_figure(fig, file_name, file_path, ext=".png", transparent=False, **savefig_kwargs):
    file_path = Path(file_path)
    file_path.mkdir(parents=True, exist_ok=True)
    dpi = savefig_kwargs.pop("dpi", 100)

    # Windows can briefly refuse to open a file that another process (virus scanner, file watcher) is reading; retry a few times
    for attempt in range(5):
        try:
            fig.savefig(
                file_path / f"{file_name}{ext}",
                dpi=dpi,
                bbox_inches="tight",
                pad_inches=0.25,
                transparent=transparent,
                **savefig_kwargs,
            )
            break
        except OSError:
            if attempt == 4:
                raise
            time.sleep(0.5 * (attempt + 1))

    plt.close(fig)

    return file_path


def save_shap_plot(make_plot, title, file_name, file_path, figsize=(10, 6)):
    plt.close("all")

    plot_result = make_plot()

    if hasattr(plot_result, "figure"):
        fig = plot_result.figure
        ax = plot_result
    else:
        fig = plt.gcf()
        ax = plt.gca()

    ax.set_title(title, pad=20)
    fig.canvas.draw()

    return save_figure(fig, file_name, file_path)

def p_to_stars(p: float) -> str:
    """Convert a p-value to significance stars."""
    if p is None or p != p:
        return "n.s."
    return "***" if p < 0.001 else "**" if p < 0.01 else "*" if p < 0.05 else "n.s."


def _hue_cmap(hex_color: str):
    """White -> hue LinearSegmentedColormap for a single-hue raster panel."""
    return LinearSegmentedColormap.from_list("_h", ["#FFFFFF", hex_color])

def set_pub_style():
    sns.set_theme(style="ticks", context="paper")
    plt.rcParams.update({
        "font.family": "sans-serif",
        "axes.titlesize": 12,
        "axes.labelsize": 11,
        "xtick.labelsize": 9,
        "ytick.labelsize": 9,
        "legend.fontsize": 9,
        "figure.titlesize": 13,
    })

def aggregate(X, axis, method="mean"):
    X = np.asarray(X)

    dist_names = {"normal", "uniform", "exponential", "gamma", "beta", "poisson", "nb"}

    if method in dist_names:
        def _sim_1d(v):
            v = np.asarray(v).reshape(-1)
            v = v[np.isfinite(v)]
            if len(v) == 0:
                return np.nan
            d = Distribution.fit(v, method)
            return d.similarity(v, method="js")

        if X.ndim == 1:
            return _sim_1d(X)
        return np.apply_along_axis(_sim_1d, axis, X)

    if method == "mean":
        return np.nanmean(X, axis=axis)

    if method == "median":
        return np.nanmedian(X, axis=axis)

    if method == "std":
        return np.nanstd(X, axis=axis)

    if method == "mad":
        med = np.nanmedian(X, axis=axis, keepdims=True)
        return np.nanmedian(np.abs(X - med), axis=axis)

    if method == "max":
        return np.nanmax(X, axis=axis)

    if method == "min":
        return np.nanmin(X, axis=axis)

    if method == "rms":
        return np.sqrt(np.nanmean(X ** 2, axis=axis))

    if method == "kurtosis":
        return stats.kurtosis(X, axis=axis, nan_policy="omit", fisher=False)

    if method == "max_abs":
        idx = np.nanargmax(np.abs(X), axis=axis)
        return np.take_along_axis(X, idx[..., None], axis=axis).squeeze(axis=axis)

    if method == "fisher":
        eps = 1e-10
        chi2 = -2 * np.nansum(np.log(X + 1e-10), axis=axis)
        df = 2 * X.shape[axis]
        return stats.chi2.sf(chi2, df)

    raise ValueError(f"Unknown method: {method}")

def run_pairwise_wilcoxon(a, b, magnitude_threshold=None):
    """
    Runs a Wilcoxon signed-rank test on two related samples a and b.
    If magnitude_threshold is provided, forces p_val to 1.0 if the 
    absolute mean difference is less than the threshold.
    """
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    
    # Filter out NaNs
    mask = ~np.isnan(a) & ~np.isnan(b)
    a_clean, b_clean = a[mask], b[mask]
    
    # Wilcoxon test requires at least a few samples
    if len(a_clean) < 5:
        return {'p_val': np.nan, 'statistic': np.nan}
        
    # Effect size thresholding (ignore tiny differences)
    if magnitude_threshold is not None:
        mean_diff = np.abs(np.mean(a_clean) - np.mean(b_clean))
        if mean_diff < magnitude_threshold:
            return {'p_val': 1.0, 'statistic': 0.0}
            
    try:
        # zero_method='zsplit' handles ties and zeros safely
        stat, p_val = wilcoxon(a_clean, b_clean)
        return {'p_val': p_val, 'statistic': stat}
    except ValueError:
        # Catches errors like "all differences are zero"
        return {'p_val': 1.0, 'statistic': 0.0}

def filter_task_vars(prep, selected_vars=None):
    """Filter task variables by name for GLMs."""
    if selected_vars is None:
        return prep['X_dense_task'], prep['X_sparse_task']
        
    dense_cols = []
    sparse_cols = []
    task_names = list(prep['task_var_names_full'])
    
    for var in selected_vars:
        if var in task_names:
            idx = task_names.index(var)
            if idx in prep['dense_indices_full']:
                dense_cols.append(idx)
            elif idx in prep['sparse_indices_full']:
                sparse_cols.append(idx)
        else:
            print(f"Warning: '{var}' not found in task_var_names")
            
    if dense_cols:
        X_dense = prep['X_full_task'][:, dense_cols]
    else:
        X_dense = np.zeros((prep['X_full_task'].shape[0], 0))
        
    if sparse_cols:
        X_sparse = prep['X_full_task'][:, sparse_cols]
    else:
        X_sparse = np.zeros((prep['X_full_task'].shape[0], 0))
        
    return X_dense, X_sparse

def plot_firing_rate_histogram(Y_real, Y_test, test_label='step3a (Poisson)', save_path=None):
    fig, ax = plt.subplots(figsize=(5, 4))
    ax.hist(np.asarray(Y_real).ravel(), bins=40, alpha=0.6, label='real', density=True)
    ax.hist(np.asarray(Y_test).ravel(), bins=40, alpha=0.6, label=test_label, density=True)
    ax.set_xlabel('Firing rate')
    ax.set_ylabel('Density')
    ax.set_title(f'Real vs {test_label}')
    ax.legend(frameon=False)
    sns.despine(ax=ax)
    plt.tight_layout()
    if save_path:
        fig.savefig(save_path, bbox_inches='tight', dpi=150)
    plt.show()
    return fig

def plot_mean_variance_comparison(Y_ref: np.ndarray, Y_test: np.ndarray, prep: dict,
                                  label_ref: str = 'Real', label_test: str = 'Synthetic',
                                  save_path: str = None):
    """Compares the mean firing rate and variance per unit between two datasets."""
    set_pub_style()
    
    # Convert rates back to raw counts for accurate variance calculation
    counts_ref = Y_ref / prep['spike_scale']
    counts_test = Y_test / prep['spike_scale']
    
    # Calculate means and variances in count space
    mu_ref_counts = counts_ref.mean(axis=(0, 2))
    var_ref_counts = counts_ref.var(axis=(0, 2))
    
    mu_test_counts = counts_test.mean(axis=(0, 2))
    var_test_counts = counts_test.var(axis=(0, 2))
    
    # Convert mean counts back to Hz for the first panel
    rate_ref = mu_ref_counts / prep['spike_scale']
    rate_test = mu_test_counts / prep['spike_scale']
    
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.5))
    
    # ── 1. Mean Firing Rate ──
    axes[0].scatter(rate_ref, rate_test, alpha=0.8, edgecolors='w', linewidth=0.5, s=60)
    max_rate = max(rate_ref.max(), rate_test.max())
    axes[0].plot([0, max_rate * 1.05], [0, max_rate * 1.05], 'k--', lw=1.2, alpha=0.6)
    axes[0].set_xlabel(f'{label_ref} Mean Firing Rate (Hz)', fontweight='bold')
    axes[0].set_ylabel(f'{label_test} Mean Firing Rate (Hz)', fontweight='bold')
    axes[0].set_title('Mean Firing Rate per Unit', pad=10)
    
    # ── 2. Variance of Counts ──
    axes[1].scatter(var_ref_counts, var_test_counts, alpha=0.8, edgecolors='w', linewidth=0.5, s=60, color='C1')
    max_var = max(var_ref_counts.max(), var_test_counts.max())
    axes[1].plot([0, max_var * 1.05], [0, max_var * 1.05], 'k--', lw=1.2, alpha=0.6)
    axes[1].set_xlabel(f'{label_ref} Variance (Spike Counts)', fontweight='bold')
    axes[1].set_ylabel(f'{label_test} Variance (Spike Counts)', fontweight='bold')
    axes[1].set_title('Variance of Spike Counts per Unit', pad=10)
    
    sns.despine()
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, bbox_inches='tight', dpi=150)
        
    plt.show()
    return fig

def plot_population_raster(
    conditions: dict,
    prep: dict,
    n_trials_show: int = 40,
    save_path: Optional[str] = None,
    seed: int = 1,
    title: str = "Population raster (sub-sampled trials per neuron)",
):
    """Population raster for ANY condition dict.
    
    Neurons are stacked vertically with white gaps for crisp separation.
    """
    set_pub_style()
    t = prep.get("bin_centers", np.linspace(-1, 2, 100))
    t0, t1 = float(t[0]), float(t[-1])
    labels = list(conditions.keys())
    n_units = prep.get("n_units", 63)

    rng = np.random.default_rng(seed)
    counts0 = np.asarray(conditions[labels[0]])
    n_trials = counts0.shape[0]
    n_show = min(n_trials_show, n_trials)
    sel = np.sort(rng.choice(n_trials, n_show, replace=False))

    vmax = max(np.percentile(np.asarray(conditions[l])[sel], 99) for l in labels)
    vmax = max(vmax, 1e-9)

    gap = max(1, round(n_show * 0.18))
    block_h = n_show + gap
    total_h = n_units * block_h

    fig, axes = plt.subplots(1, len(labels), figsize=(3.6 * len(labels), 5.0),
                              squeeze=False, dpi=150)

    for ax, lab in zip(axes[0], labels):
        Y = np.asarray(conditions[lab])[sel]
        cmap = _hue_cmap(_COND_HUE.get(lab, "#333333"))
        cmap.set_bad("white")

        n_bins = Y.shape[-1]
        img = np.full((total_h, n_bins), np.nan)
        for u in range(n_units):
            r0 = u * block_h
            img[r0:r0 + n_show, :] = Y[:, u, :]

        ax.imshow(img, aspect="auto", cmap=cmap, vmin=0, vmax=vmax,
                  extent=[t0, t1, total_h, 0], interpolation="nearest")

        ax.axvline(0.0, color="0.3", ls="--", lw=0.9, zorder=3)

        ax.set_yticks([n_show * 0.5, total_h - block_h + n_show * 0.5])
        ax.set_yticklabels(["1", str(n_units)])
        ax.tick_params(axis="y", length=0)
        ax.set_xticks([])
        for s in ax.spines.values():
            s.set_visible(False)
        ax.set_title(lab, fontweight="bold", pad=8)

        strip_pad = total_h * 0.05
        y_bar = total_h + strip_pad
        ax.set_ylim(total_h + strip_pad * 3.2, -total_h * 0.015)

        event_len = min(0.5, t1)
        ax.plot([0.0, event_len], [y_bar, y_bar], color="k", lw=2.5,
                solid_capstyle="butt", clip_on=False)
        ax.text(event_len / 2, y_bar + strip_pad * 0.9, "event", ha="center",
                va="top", fontsize=8.5)

        scale_s = 1.0
        x_bar0 = t0
        ax.plot([x_bar0, x_bar0 + scale_s], [y_bar, y_bar], color="k", lw=2.5,
                solid_capstyle="butt", clip_on=False)
        ax.text(x_bar0 + scale_s / 2, y_bar + strip_pad * 0.9, f"{scale_s:.0f} s",
                ha="center", va="top", fontsize=8.5)

    axes[0][0].set_ylabel("Neurons")
    fig.suptitle(title, y=1.02, fontweight="bold")
    fig.subplots_adjust(top=0.86, bottom=0.08, wspace=0.25)

    if save_path:
        fig.savefig(save_path, bbox_inches="tight", dpi=200)
    plt.show()
    return fig

def neuron_correlation(Y_rate: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Pairwise neuron-neuron Pearson correlation across (trial,bin) samples."""
    M = np.asarray(Y_rate).transpose(1, 0, 2)
    M = M.reshape(M.shape[0], -1)
    n_units = M.shape[0]
    R = np.corrcoef(M)
    n = M.shape[1]
    with np.errstate(divide="ignore", invalid="ignore"):
        tval = R * np.sqrt((n - 2) / (1 - R ** 2))
        P = 2 * stats.t.sf(np.abs(tval), df=n - 2)
    np.fill_diagonal(P, 0.0)
    return R, P

def plot_correlation_matrices(conditions: dict, prep: dict, alpha: float = 0.05,
                              save_path: Optional[str] = None):
    """Neuron-neuron correlation heatmaps with FDR-corrected significance."""
    set_pub_style()
    labels = list(conditions.keys())
    fig, axes = plt.subplots(1, len(labels) + 1, figsize=(4.0 * (len(labels) + 1), 3.8),
                              squeeze=False)
    offdiag_means = {}
    for ax, lab in zip(axes[0], labels):
        R, P = neuron_correlation(conditions[lab])
        n = R.shape[0]
        im = ax.imshow(R, cmap="RdBu_r", vmin=-1, vmax=1)
        
        upper_tri_indices = np.triu_indices(n, k=1)
        p_vals_upper = P[upper_tri_indices]
        
        reject, pvals_corrected, _, _ = multipletests(p_vals_upper, alpha=alpha, method='fdr_bh')
        
        sig_matrix = np.zeros((n, n), dtype=bool)
        sig_matrix[upper_tri_indices] = reject
        sig_matrix = sig_matrix | sig_matrix.T
        
        sig_i, sig_j = np.where(sig_matrix)
        if len(sig_i) > 0:
            ax.scatter(sig_j, sig_i, marker="*", color="k", s=3.0, alpha=0.7)
            
        offmask = ~np.eye(n, dtype=bool)
        offdiag_means[lab] = float(np.nanmean(np.abs(R[offmask])))
        ax.set_title(f"{lab}\n(mean |off-diag r|={offdiag_means[lab]:.3f})", fontsize=10)
        ax.set_xlabel("unit"); ax.set_ylabel("unit")
        
        ax.set_xticks([0, n - 1])
        ax.set_yticks([0, n - 1])
        ax.set_xticklabels(["1", str(n)])
        ax.set_yticklabels(["1", str(n)])
        
        fig.colorbar(im, ax=ax, shrink=0.7)
        
    axb = axes[0][-1]
    axb.bar(range(len(labels)), [offdiag_means[l] for l in labels],
            color=sns.color_palette("muted", len(labels)))
    axb.set_xticks(range(len(labels))); axb.set_xticklabels(labels, rotation=20, ha="right")
    axb.set_ylabel("mean |off-diagonal r|"); axb.set_title("Co-fluctuation summary", fontsize=10)
    sns.despine(ax=axb)
    
    fig.suptitle("Neuron-neuron correlation (* = FDR < %.2g)" % alpha, y=1.04, fontweight="bold")
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, bbox_inches="tight", dpi=150)
        
    plt.show()
    return fig, offdiag_means

def _psth(Y_rate: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Trial-averaged firing rate (PSTH) per neuron."""
    mean = Y_rate.mean(axis=0)
    sem = Y_rate.std(axis=0) / math.sqrt(max(Y_rate.shape[0], 1))
    return mean, sem

def plot_psth_traces(
    conditions: dict,
    prep: dict,
    n_show: int = 4,
    save_path: Optional[str] = None,
    title: str = "Trial-averaged firing rate (PSTH)",
):
    """PSTH overlay for ANY conditions dict."""
    set_pub_style()
    plt.rcParams["figure.autolayout"] = False
    t = prep.get("bin_centers", np.linspace(-1, 2, 100))
    labels = list(conditions.keys())
    n_units = prep.get("n_units", 63)
    show = list(range(min(n_show, n_units)))
    
    psth = {lab: _psth(np.asarray(conditions[lab])) for lab in labels}
    ymax = max(psth[l][0][show].max() for l in labels)

    cols = min(2, len(show))
    rows = math.ceil(len(show) / cols) if len(show) > 0 else 1

    fig, axes = plt.subplots(rows, cols, figsize=(3.5 * cols, 2.8 * rows),
                              sharey=True, squeeze=False)
    
    ax_flat = axes.flatten()
    for ax, u in zip(ax_flat, show):
        for lab in labels:
            mean, sem = psth[lab]
            lw = 2.2 if lab == "real" else 1.4
            ax.plot(t, mean[u], color=_COND_HUE.get(lab, "#555"), lw=lw, label=lab)
            ax.fill_between(t, mean[u] - sem[u], mean[u] + sem[u],
                            color=_COND_HUE.get(lab, "#555"), alpha=0.15)
        ax.axvline(0.0, color="0.4", ls="--", lw=0.8)
        ax.set_title(f"unit {u}", fontsize=10)
        ax.set_xlabel("time (s)")
        ax.spines["left"].set_visible(False)
        ax.set_yticks([])
        sns.despine(ax=ax, left=True)

    # Hide unused axes
    for ax in ax_flat[len(show):]:
        ax.set_visible(False)

    ax0 = ax_flat[0]
    step = max(1.0, round(ymax / 3))
    x0 = t[0]
    ax0.plot([x0, x0], [0, step], color="k", lw=2.5, clip_on=False)
    ax0.text(x0 - (t[-1] - t[0]) * 0.02, step / 2, f"{step:.0f} Hz",
             rotation=90, ha="right", va="center", fontsize=8)
    
    if len(show) > 0:
        ax_flat[len(show) - 1].legend(loc="upper right", fontsize=8, frameon=False)
    fig.suptitle(title, y=1.03, fontweight="bold")
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, bbox_inches="tight", dpi=150)
    plt.show()
    return fig

def plot_population_psth(
    conditions: dict,
    prep: dict,
    save_path: Optional[str] = None,
    title: str = "Population-averaged PSTH",
):
    """Population-average PSTH for ANY conditions dict."""
    set_pub_style()
    plt.rcParams["figure.autolayout"] = False
    t = prep.get("bin_centers", np.linspace(-1, 2, 100))
    labels = list(conditions.keys())
    
    fig, ax = plt.subplots(figsize=(4.0, 3.2))
    
    pop_psth = {}
    for lab in labels:
        Y = np.asarray(conditions[lab])
        unit_mean, _ = _psth(Y)
        mean = unit_mean.mean(axis=0)
        sem = unit_mean.std(axis=0) / math.sqrt(max(unit_mean.shape[0], 1))
        pop_psth[lab] = (mean, sem)
        
    ymax = max(pop_psth[l][0].max() for l in labels)
    
    for lab in labels:
        mean, sem = pop_psth[lab]
        lw = 2.2 if lab == "real" else 1.4
        ax.plot(t, mean, color=_COND_HUE.get(lab, "#555"), lw=lw, label=lab)
        ax.fill_between(t, mean - sem, mean + sem,
                        color=_COND_HUE.get(lab, "#555"), alpha=0.15)
                        
    ax.axvline(0.0, color="0.4", ls="--", lw=0.8)
    ax.set_title("Population Average", fontsize=10)
    ax.set_xlabel("time (s)")
    ax.spines["left"].set_visible(False)
    ax.set_yticks([])
    sns.despine(ax=ax, left=True)

    step = max(1.0, round(ymax / 3))
    x0 = t[0]
    ax.plot([x0, x0], [0, step], color="k", lw=2.5, clip_on=False)
    ax.text(x0 - (t[-1] - t[0]) * 0.02, step / 2, f"{step:.0f} Hz",
            rotation=90, ha="right", va="center", fontsize=8)

    ax.legend(loc="upper right", fontsize=8, frameon=False)
    fig.suptitle(title, y=1.03, fontweight="bold")
    plt.tight_layout()
    
    if save_path:
        fig.savefig(save_path, bbox_inches="tight", dpi=150)
    plt.show()
    return fig

def plot_glm_cv_heatmap(lambda_hat, save_path=None):
    """Heatmap of the coefficient of variation (CV) of lambda_hat."""
    mu = lambda_hat.mean(axis=0)
    std = lambda_hat.std(axis=0)
    cv = np.zeros_like(mu)
    mask = mu > 0
    cv[mask] = std[mask] / mu[mask]
    
    fig, ax = plt.subplots(figsize=(8, 4))
    im = ax.imshow(cv, aspect='auto', cmap='hot_r', vmin=0)
    fig.colorbar(im, ax=ax, label='CV of lambda_hat across trials')
    ax.set_xlabel('Time bin', fontweight='bold')
    ax.set_ylabel('Neuron',   fontweight='bold')
    ax.set_title('GLM modulation depth: CV(lambda_hat) per (unit, bin)', pad=10)
    plt.tight_layout()
    
    if save_path:
        fig.savefig(save_path, bbox_inches='tight', dpi=150)
    plt.show()
    return fig

def plot_step_boxplot(df_step: pd.DataFrame, step_name: str = 'Step', metric: str = 'pearson', save_path: str = None, show: bool = False):
    """
    Boxplot + stripplot of performance per model with a Broken Y-Axis if needed.
    """
    set_pub_style()
    preferred = ['Zero / Identity', 'Baseline / Identity', 'Conditional / Identity', 'Conditional / Shared', 'Baseline / Shared']
    models = [ml for ml in preferred if ml in df_step['model_label'].unique()]
    for m in df_step['model_label'].unique():
        if m not in models:
            models.append(m)
    palette_dict = {ml: _MODEL_COLORS.get(ml, '#333333') for ml in models}
    
    # 1. Determine if we need a broken axis by checking the "real" models
    real_models = df_step[~df_step['model_label'].str.contains('Zero', case=False, na=False)]
    
    if not real_models.empty:
        y_min = real_models[metric].min()
        y_max = real_models[metric].max()
        margin = (y_max - y_min) * 0.2
        top_min = y_min - margin
        top_max = y_max + margin
    else:
        top_min, top_max = 0, 1
        
    metric_display = {'pearson_pooled': 'Pearson r (across trials)'}.get(
        metric, metric.upper() if metric in ['nll', 'mse', 'r2'] else metric.capitalize())
    
    # 2. If there is a massive gap between 0 and the real models, split the axis!
    if top_min > 0.05 and metric in ['pearson', 'pearson_pooled', 'r2']:
        fig, (ax1, ax2) = plt.subplots(2, 1, sharex=True, figsize=(6, 5.5), 
                                       gridspec_kw={'height_ratios': [3, 1]})
        
        # Plot the exact same thing on BOTH axes
        for ax in [ax1, ax2]:
            sns.boxplot(data=df_step, x='model_label', y=metric, hue='model_label', order=models,
                        palette=palette_dict, width=0.4, boxprops={'alpha': 0.5}, ax=ax,
                        showfliers=False, legend=False)
            sns.stripplot(data=df_step, x='model_label', y=metric, hue='model_label', order=models,
                          palette=palette_dict, size=7, alpha=0.8, jitter=True, edgecolor='white',
                          linewidth=0.6, ax=ax, legend=False)
            if metric in ['pearson', 'pearson_pooled', 'r2']:
                ax.axhline(0, color='k', ls='--', lw=1.0, alpha=0.5)
                
        # Zoom ax1 (top) to the real models, and ax2 (bottom) to the zero baseline
        ax1.set_ylim(top_min, top_max)
        ax2.set_ylim(-0.02, 0.02)
        
        # Hide the spines between ax1 and ax2 to make it look like one plot
        sns.despine(ax=ax1, bottom=True)
        sns.despine(ax=ax2, top=True)
        ax1.tick_params(labeltop=False, bottom=False)
        ax2.xaxis.tick_bottom()
        
        # Add the diagonal cut marks (//) to the axis
        d = .015 
        kwargs = dict(transform=ax1.transAxes, color='k', clip_on=False)
        ax1.plot((-d, +d), (-d, +d), **kwargs)
        kwargs.update(transform=ax2.transAxes)
        ax2.plot((-d, +d), (1 - d, 1 + d), **kwargs)
        
        # Formatting
        ax1.set_xlabel('')
        ax2.set_xlabel('')
        ax2.set_xticks(range(len(models)))
        ax2.set_xticklabels([ml.replace(' / ', '\n/ ') for ml in models])
        
        # Shared Y-label and Title
        fig.text(0.02, 0.5, f'{step_name} {metric_display}', va='center', rotation='vertical')
        ax1.set_ylabel('')
        ax2.set_ylabel('')
        ax1.set_title(f'{step_name} Performance Summary ({metric_display})', fontweight='bold', pad=12)
        
    else:
        # Standard plot (no break needed)
        fig, ax = plt.subplots(figsize=(6, 4.5))
        sns.boxplot(data=df_step, x='model_label', y=metric, hue='model_label', order=models,
                    palette=palette_dict, width=0.4, boxprops={'alpha': 0.5}, ax=ax,
                    showfliers=False, legend=False)
        sns.stripplot(data=df_step, x='model_label', y=metric, hue='model_label', order=models,
                      palette=palette_dict, size=7, alpha=0.8, jitter=True, edgecolor='white',
                      linewidth=0.6, ax=ax, legend=False)
        if metric in ['pearson', 'pearson_pooled', 'r2']:
            ax.axhline(0, color='k', ls='--', lw=1.0, alpha=0.5)
        ax.set_xlabel('')
        ax.set_xticks(range(len(models)))
        ax.set_xticklabels([ml.replace(' / ', '\n/ ') for ml in models])
        ax.set_ylabel(f'{step_name} {metric_display}')
        ax.set_title(f'{step_name} Performance Summary ({metric_display})', fontweight='bold', pad=12)
        sns.despine(ax=ax)

    # Adjust layout
    plt.tight_layout()
    if save_path:
        dir_name = os.path.dirname(save_path)
        if dir_name:
            os.makedirs(dir_name, exist_ok=True)
        fig.savefig(save_path, bbox_inches='tight', dpi=300)

    if show:
        plt.show()
    else:
        plt.close(fig)

    return fig

def plot_statistics_heatmap(
    df,
    filter_col: str,
    filter_val: str,
    compare_col: str = 'model_label',
    metric: str = 'pearson',
    unit_col: str = 'unit',
    fold_col: str = 'fold',
    alpha: float = 0.05,
    correction: str = 'fdr_bh',      # 'bonferroni' | 'fdr_bh' | None
    magnitude_threshold: float = 'auto', # 'auto' | float | None
    save_path: str = None,
):
    """
    Pairwise statistical comparison between models with exact unit pairing,
    directional effect size (Cliff's delta), and practical magnitude thresholding.
    """
    set_pub_style()

    sub = df[df[filter_col] == filter_val].copy()
    if sub.empty:
        print(f"plot_statistics_heatmap: no data for {filter_col}={filter_val!r}")
        return None

    # Aggregate to unit level (mean across folds per unit & model)
    group_cols = [compare_col, unit_col]
    if fold_col in sub.columns:
        agg = sub.groupby(group_cols + [fold_col], as_index=False)[metric].mean()
        unit_agg = agg.groupby(group_cols, as_index=False)[metric].mean()
    else:
        unit_agg = sub.groupby(group_cols, as_index=False)[metric].mean()

    # Pivot to ensure exact neuron-to-neuron alignment
    pivot = unit_agg.pivot(index=unit_col, columns=compare_col, values=metric)
    preferred = ['Zero / Identity', 'Baseline / Identity',
                 'Conditional / Identity', 'Conditional / Shared', 'Baseline / Shared']
    all_items = list(pivot.columns)
    items = [m for m in preferred if m in all_items] + [m for m in all_items if m not in preferred]
    n = len(items)

    if n < 2:
        print("plot_statistics_heatmap: need at least 2 models to compare.")
        return None

    higher_is_better = {'pearson': True, 'r2': True, 'mse': False, 'nll': False}.get(metric, True)

    if magnitude_threshold == 'auto':
        THRESHOLDS = {'pearson': 0.015, 'pearson_pooled': 0.015, 'r2': 0.01, 'mse': 0.01, 'nll': 0.01}
        thresh_val = THRESHOLDS.get(metric, 0.01)
    else:
        thresh_val = magnitude_threshold

    raw_p   = np.full((n, n), np.nan)
    eff     = np.zeros((n, n))
    n_obs   = np.zeros((n, n), dtype=int)

    for i in range(n):
        for j in range(n):
            if i == j:
                eff[i, j] = 0.0
                raw_p[i, j] = np.nan
                continue

            mod_a, mod_b = items[i], items[j]
            pair_df = pivot[[mod_a, mod_b]].dropna()
            a = pair_df[mod_a].values
            b = pair_df[mod_b].values
            min_len = len(a)
            n_obs[i, j] = min_len

            if min_len < 5:
                continue

            delta_mean = np.mean(a) - np.mean(b)

            # Magnitude thresholding for practical equivalence
            if thresh_val is not None and abs(delta_mean) < thresh_val:
                eff[i, j] = 0.0
                if i > j:
                    raw_p[i, j] = np.nan
                continue

            # Directional Cliff's delta
            eff[i, j] = delta_mean

            if i > j:  # lower triangle Wilcoxon
                diffs = a - b
                if np.all(diffs == 0):
                    p = 1.0
                else:
                    try:
                        _, p = stats.wilcoxon(a, b, alternative='two-sided')
                    except Exception:
                        p = np.nan
                raw_p[i, j] = p

    # FDR correction on lower triangle p-values
    lower_mask = np.tril(np.ones((n, n), bool), k=-1)
    raw_vec = raw_p[lower_mask]
    valid   = ~np.isnan(raw_vec)

    adj_p_full = np.full((n, n), np.nan)
    if correction and valid.any():
        _, adj_vec, _, _ = multipletests(raw_vec[valid], alpha=alpha, method=correction)
        tmp = raw_vec.copy()
        tmp[valid] = adj_vec
        adj_p_full[lower_mask] = tmp
    else:
        adj_p_full[lower_mask] = raw_vec

    # Mirror adjusted p-values to upper triangle
    for i in range(n):
        for j in range(i + 1, n):
            adj_p_full[i, j] = adj_p_full[j, i]

    # Plotting
    # The figure is kept compact (about 9 x 4.5 in for 5 models) so that the
    # labels stay legible when it is scaled down onto a slide; resolution
    # comes from the save dpi, not from a large canvas.
    tick_labels = [str(it).replace(' / ', '\n/ ') for it in items]
    # keep these short: a long name widens the headline and squeezes the panels
    metric_name = {'pearson': 'Pearson r', 'pearson_pooled': 'across-trial r',
                   'r2': r'$R^2$', 'mse': 'MSE', 'nll': 'NLL'}.get(metric, metric)
    cell_sz     = 0.75 if n <= 6 else max(0.45, 4.5 / n)
    panel_sz    = cell_sz * n
    fs_cell     = 13 if n <= 6 else max(7.0, 66.0 / n)
    fs_tick, fs_label, fs_title, fs_sub = 9.5, 11.5, 12.5, 9.5

    fig, axes = plt.subplots(
        1, 2, figsize=(2 * panel_sz + 2.0, panel_sz + 1.25), layout="constrained"
    )

    def _style_axis(ax, show_ylabel):
        ax.set_xticks(range(n)); ax.set_xticklabels(tick_labels, fontsize=fs_tick)
        # row labels only on the left panel: both panels share the same order
        ax.set_yticks(range(n))
        ax.set_yticklabels(tick_labels if show_ylabel else [], fontsize=fs_tick)
        ax.tick_params(length=0, pad=3)
        ax.set_xlabel("Model B (column)", fontsize=fs_label)
        if show_ylabel:
            ax.set_ylabel("Model A (row)", fontsize=fs_label)
        # thin white grid between cells
        ax.set_xticks(np.arange(-0.5, n, 1), minor=True)
        ax.set_yticks(np.arange(-0.5, n, 1), minor=True)
        ax.grid(which="minor", color="white", lw=1.2)
        ax.tick_params(which="minor", length=0)

    headlines = []

    def _panel_title(ax, title, subtitle):
        ax.set_title(subtitle, fontsize=fs_sub, color="#374151", pad=5)
        # bold headline sits just above the (one- or two-line) subtitle
        n_sub = subtitle.count("\n") + 1
        head = ax.annotate(title, xy=(0.5, 1.0), xycoords="axes fraction",
                           xytext=(0, n_sub * fs_sub * 1.3 + 10), textcoords="offset points",
                           ha="center", va="bottom", fontsize=fs_title, fontweight="bold")
        # Keep the headline out of the layout solver: a long metric name must
        # never squeeze the panels. Its room is reserved by the blank suptitle.
        head.set_in_layout(False)
        headlines.append((ax, head))

    fig.suptitle(" ", fontsize=fs_title * 1.25)

    # Panel 0: Significance Matrix (Red = Significant via RdYlGn)
    disp_comb = np.where(np.eye(n, dtype=bool), np.nan, raw_p)
    for i in range(n):
        for j in range(i + 1, n):
            disp_comb[i, j] = adj_p_full[i, j]

    im0 = axes[0].imshow(disp_comb, cmap="RdYlGn", vmin=0, vmax=alpha * 2, aspect="equal")

    for i in range(n):
        for j in range(n):
            if i == j:
                axes[0].add_patch(plt.Rectangle((j - 0.5, i - 0.5), 1, 1, color="#E5E7EB", zorder=2))
                axes[0].text(j, i, "Ref", ha="center", va="center", fontsize=fs_cell,
                             color="black", zorder=3, fontweight="bold")
            elif np.isnan(disp_comb[i, j]):
                axes[0].add_patch(plt.Rectangle((j - 0.5, i - 0.5), 1, 1, color="#F3F4F6", zorder=2))
                axes[0].text(j, i, "n.d.", ha="center", va="center", fontsize=fs_cell - 1,
                             color="#6B7280", zorder=3)
            else:
                p_val = disp_comb[i, j]
                stars = p_to_stars(p_val)
                p_txt = "<0.001" if p_val < 0.001 else f"{p_val:.3f}"
                col = "white" if (p_val < alpha / 2 or p_val > alpha * 1.6) else "black"
                axes[0].text(j, i, f"{p_txt}\n{stars}", ha="center", va="center",
                             fontsize=fs_cell, color=col, zorder=3, linespacing=0.95)

    _style_axis(axes[0], show_ylabel=True)
    thr_txt = "" if thresh_val is None else rf"   n.d.: $|\Delta|$ < {thresh_val}"
    _panel_title(
        axes[0],
        f"Significance: {metric_name} ({filter_val})",
        f"lower: raw Wilcoxon p   |   upper: {correction or 'uncorrected'} adjusted\n"
        f"* p<0.05   ** p<0.01   *** p<0.001{thr_txt}",
    )
    cb0 = fig.colorbar(im0, ax=axes[0], shrink=0.85, pad=0.02)
    cb0.set_label("p-value (red = significant)", fontsize=fs_label - 1)
    cb0.ax.tick_params(labelsize=fs_tick - 1)
    cb0.ax.axhline(alpha, color="red", lw=1.8, ls="--")

    # Panel 1: paired mean difference (row - column).
    # Numbers are the raw difference; colour encodes who is better
    # (blue = row model better), so it reads the same for error metrics
    # (MSE, NLL: lower is better) and score metrics (Pearson, R2).
    sign    = 1.0 if higher_is_better else -1.0
    eff_max = float(np.nanmax(np.abs(eff))) if np.isfinite(eff).any() else 0.0
    vlim    = eff_max if eff_max > 0 else 1.0
    im1 = axes[1].imshow(sign * eff, cmap="RdBu", vmin=-vlim, vmax=vlim, aspect="equal")
    for i in range(n):
        for j in range(n):
            if i == j:
                axes[1].add_patch(plt.Rectangle((j - 0.5, i - 0.5), 1, 1, color="#E5E7EB", zorder=2))
                axes[1].text(j, i, "Ref", ha="center", va="center", fontsize=fs_cell,
                             color="black", zorder=3, fontweight="bold")
            else:
                v = eff[i, j]
                txt = "0" if v == 0 else (f"{v:+.2f}" if abs(v) >= 0.095 else f"{v:+.3f}")
                col = "white" if abs(v) > 0.6 * vlim else "black"
                axes[1].text(j, i, txt, ha="center", va="center", fontsize=fs_cell, color=col, zorder=3)

    _style_axis(axes[1], show_ylabel=False)
    better = "higher" if higher_is_better else "lower"
    _panel_title(
        axes[1],
        rf"Effect size: $\Delta$ {metric_name} (row $-$ column)",
        f"paired mean difference (n = {int(n_obs.max())} pairs per comparison)\n{better} {metric_name} is better   |   blue = row model better",
    )
    cb1 = fig.colorbar(im1, ax=axes[1], shrink=0.85, pad=0.02)
    cb1.set_label("advantage of row model", fontsize=fs_label - 1)
    cb1.ax.tick_params(labelsize=fs_tick - 1)

    for ax in axes:
        for sp in ax.spines.values():
            sp.set_visible(False)

    # Shrink any headline that is wider than its panel (plus colourbar) so the
    # two headlines can never run into each other or off the figure.
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    for ax, head in headlines:
        limit = ax.get_window_extent(renderer).width * 1.22
        width = head.get_window_extent(renderer).width
        if width > limit:
            head.set_fontsize(max(7.0, head.get_fontsize() * limit / width))
        sub_width = ax.title.get_window_extent(renderer).width
        sub_limit = ax.get_window_extent(renderer).width * 1.02   # must clear the colourbar
        if sub_width > sub_limit:
            ax.title.set_fontsize(max(6.0, ax.title.get_fontsize() * sub_limit / sub_width))

    if save_path:
        dir_name = os.path.dirname(save_path)
        if dir_name:
            os.makedirs(dir_name, exist_ok=True)
        fig.savefig(save_path, bbox_inches='tight', dpi=300,
                    bbox_extra_artists=[head for _, head in headlines])
        print(f"Saved -> {save_path}")
    plt.close(fig)
    return fig


def plot_unit_spikes(
    spikes,
    unit_idx,
    title,
    file_name,
    file_path,
    bin_times,
    bin_size,
    figsize=(4, 6),
    show=False,
):
    unit_spikes = spikes[:, unit_idx, :] / bin_size

    mean_by_bin = np.nanmean(unit_spikes, axis=0)
    sem_by_bin = np.nanstd(unit_spikes, axis=0) / np.sqrt(unit_spikes.shape[0])
    ci_low = mean_by_bin - 1.96 * sem_by_bin
    ci_high = mean_by_bin + 1.96 * sem_by_bin

    xticks = [
        bin_times[0],
        0,
        bin_times[-1],
    ]

    fig = plt.figure(figsize=figsize, layout="constrained")

    gs = fig.add_gridspec(
        2,
        1,
        height_ratios=[4, 1],
        hspace=0.05,
    )

    ax_heatmap = fig.add_subplot(gs[0])

    ax_psth = fig.add_subplot(
        gs[1],
        sharex=ax_heatmap,
    )

    im = ax_heatmap.imshow(
        unit_spikes,
        origin="lower",
        aspect="auto",
        interpolation="nearest",
        cmap='Greys',
        extent=[
            bin_times[0],
            bin_times[-1],
            0,
            unit_spikes.shape[0],
        ],
    )

    ax_heatmap.axvline(
        0,
        color="black",
        linestyle="--",
        linewidth=1,
    )

    ax_heatmap.set_ylabel(
        "Trial",
    )

    ax_heatmap.tick_params(
        axis="x",
        bottom=False,
        labelbottom=False,
    )

    ax_heatmap.spines[["top", "right"]].set_visible(False)

    ax_psth.fill_between(
        bin_times,
        ci_low,
        ci_high,
        color="black",
        alpha=0.25,
    )

    ax_psth.plot(
        bin_times,
        mean_by_bin,
        color="black",
        linewidth=2,
    )

    ax_psth.axvline(
        0,
        color="black",
        linestyle="--",
        linewidth=1,
    )

    ax_psth.set(
        xlabel="Time from press onset (s)",
        ylabel="Mean\nspikes per s",
        xticks=xticks,
        xticklabels=[
            f"{bin_times[0]:g}",
            "0",
            f"{bin_times[-1]:g}",
        ],
    )

    ax_psth.spines[["top", "right"]].set_visible(False)

    cbar = fig.colorbar(
        im,
        ax=ax_heatmap,
        fraction=0.025,
        pad=0.02,
    )

    cbar.set_label(
        "Spikes per s",
        fontsize=8,
    )

    cbar.ax.tick_params(
        labelsize=7,
    )

    fig.suptitle(title)

    if show:
        plt.show()

    return save_figure(
        fig,
        file_name,
        file_path,
    )


def plot_spike_summary(
    spikes,
    file_name,
    file_path,
    title=None,
    metric="mean",
    k=4.0,
    unit_threshold=None,
    trial_threshold=None,
    unit_names=None,
    trial_names=None,
    cmap="viridis",
    figsize=(8, 5),
    show=False,
    plot=True,
):
    to_numpy = lambda x: (
        x.detach().cpu().numpy()
        if torch.is_tensor(x)
        else np.asarray(x)
    )

    metric_functions = {
        "mean": np.nanmean,
        "median": np.nanmedian,
        "max": np.nanmax,
        "min": np.nanmin,
        "std": np.nanstd,
        "var": np.nanvar,
        "sum": np.nansum,
    }

    if metric not in [*metric_functions.keys(), "outlier_rate"]:
        raise ValueError(
            "metric must be one of: "
            f"{[*metric_functions.keys(), 'outlier_rate']}."
        )

    def parse_threshold(threshold):
        if threshold is None:
            return None, None

        if np.isscalar(threshold):
            return None, float(threshold)

        threshold = tuple(threshold)

        if len(threshold) != 2:
            raise ValueError(
                "threshold must be None, a scalar, or (low, high)."
            )

        low, high = threshold

        low = None if low is None else float(low)
        high = None if high is None else float(high)

        return low, high

    spikes = to_numpy(spikes).astype(float)

    if spikes.ndim != 3:
        raise ValueError(
            "spikes must have shape (n_trials, n_units, n_bins). "
            f"Received shape {spikes.shape}."
        )

    if k <= 0:
        raise ValueError("k must be greater than zero.")

    n_trials, n_units, n_bins = spikes.shape

    if unit_names is None:
        unit_names = np.arange(n_units)

    if trial_names is None:
        trial_names = np.arange(n_trials)

    unit_names = np.asarray(unit_names)
    trial_names = np.asarray(trial_names)

    if unit_names.size != n_units:
        raise ValueError("unit_names must contain one name per unit.")

    if trial_names.size != n_trials:
        raise ValueError("trial_names must contain one name per trial.")

    if metric == "outlier_rate":
        median = np.nanmedian(
            spikes,
            axis=0,
            keepdims=True,
        )

        mad = np.nanmedian(
            np.abs(spikes - median),
            axis=0,
            keepdims=True,
        )

        robust_scale = np.maximum(
            1.4826 * mad,
            1.0,
        )

        flagged = spikes > median + k * robust_scale

        summary = np.nanmean(
            flagged,
            axis=2,
        )

        unit_score = np.nanmean(
            flagged,
            axis=(0, 2),
        )

        trial_score = np.nanmean(
            flagged,
            axis=(1, 2),
        )

        metric_name = f"Outlier rate"
        colorbar_label = "Proportion of flagged bins"

    else:
        metric_function = metric_functions[metric]

        summary = metric_function(
            spikes,
            axis=2,
        )

        unit_score = metric_function(
            spikes,
            axis=(0, 2),
        )

        trial_score = metric_function(
            spikes,
            axis=(1, 2),
        )

        metric_name = metric.title()
        colorbar_label = f"{metric.title()} spike value"

    unit_low, unit_high = parse_threshold(
        unit_threshold,
    )

    trial_low, trial_high = parse_threshold(
        trial_threshold,
    )

    bad_units = np.zeros(
        n_units,
        dtype=bool,
    )

    bad_trials = np.zeros(
        n_trials,
        dtype=bool,
    )

    if unit_low is not None:
        bad_units |= unit_score < unit_low

    if unit_high is not None:
        bad_units |= unit_score > unit_high

    if trial_low is not None:
        bad_trials |= trial_score < trial_low

    if trial_high is not None:
        bad_trials |= trial_score > trial_high

    units_to_remove = np.where(
        bad_units,
    )[0]

    trials_to_remove = np.where(
        bad_trials,
    )[0]

    if not plot:
        return trials_to_remove, units_to_remove

    unit_tick_idx = np.linspace(
        0,
        n_units - 1,
        min(10, n_units),
        dtype=int,
    )

    trial_tick_idx = np.linspace(
        0,
        n_trials - 1,
        min(10, n_trials),
        dtype=int,
    )

    fig = plt.figure(
        figsize=figsize,
        layout="constrained",
    )

    gs = fig.add_gridspec(
        2,
        2,
        width_ratios=[0.25, 1],
        height_ratios=[1, 0.25],
        wspace=0.03,
        hspace=0.03,
    )

    ax_main = fig.add_subplot(gs[0, 1])

    ax_left = fig.add_subplot(
        gs[0, 0],
        sharey=ax_main,
    )

    ax_bottom = fig.add_subplot(
        gs[1, 1],
        sharex=ax_main,
    )

    ax_corner = fig.add_subplot(gs[1, 0])
    ax_corner.axis("off")

    im = ax_main.imshow(
        summary.T,
        origin="lower",
        aspect="auto",
        interpolation="nearest",
        cmap=cmap,
    )

    ax_main.tick_params(
        axis="x",
        bottom=False,
        labelbottom=False,
    )

    ax_main.tick_params(
        axis="y",
        left=False,
        labelleft=False,
    )

    ax_main.spines[["top", "right"]].set_visible(False)

    unit_idx = np.arange(n_units)
    trial_idx = np.arange(n_trials)

    ax_left.scatter(
        unit_score,
        unit_idx,
        color="C0",
        s=8,
        alpha=0.7,
    )

    if unit_low is not None:
        ax_left.axvline(
            unit_low,
            color="tab:red",
            linewidth=1,
        )

    if unit_high is not None:
        ax_left.axvline(
            unit_high,
            color="tab:red",
            linewidth=1,
        )

    ax_left.scatter(
        unit_score[bad_units],
        unit_idx[bad_units],
        color="tab:red",
        s=18,
        zorder=3,
    )

    ax_left.set(
        xlabel=metric_name,
        ylabel="Unit",
        yticks=unit_tick_idx,
        yticklabels=unit_names[unit_tick_idx],
    )

    ax_left.tick_params(
        axis="x",
        labelsize=7,
    )

    ax_left.tick_params(
        axis="y",
        labelsize=7,
    )

    ax_left.spines[["top", "right"]].set_visible(False)

    ax_bottom.scatter(
        trial_idx,
        trial_score,
        color="C0",
        s=8,
        alpha=0.7,
    )

    if trial_low is not None:
        ax_bottom.axhline(
            trial_low,
            color="tab:red",
            linewidth=1,
        )

    if trial_high is not None:
        ax_bottom.axhline(
            trial_high,
            color="tab:red",
            linewidth=1,
        )

    ax_bottom.scatter(
        trial_idx[bad_trials],
        trial_score[bad_trials],
        color="tab:red",
        s=18,
        zorder=3,
    )

    ax_bottom.set(
        xlabel="Trial",
        ylabel=metric_name,
        xticks=trial_tick_idx,
        xticklabels=trial_names[trial_tick_idx],
    )

    ax_bottom.tick_params(
        axis="x",
        labelrotation=90,
        labelsize=7,
    )

    ax_bottom.tick_params(
        axis="y",
        labelsize=7,
    )

    ax_bottom.spines[["top", "right"]].set_visible(False)

    for unit_idx in units_to_remove:
        ax_main.axhline(
            unit_idx - 0.5,
            color="tab:red",
            linewidth=0.6,
        )

        ax_main.axhline(
            unit_idx + 0.5,
            color="tab:red",
            linewidth=0.6,
        )

    for trial_idx in trials_to_remove:
        ax_main.axvline(
            trial_idx - 0.5,
            color="tab:red",
            linewidth=0.6,
        )

        ax_main.axvline(
            trial_idx + 0.5,
            color="tab:red",
            linewidth=0.6,
        )

    cbar = fig.colorbar(
        im,
        ax=ax_main,
        fraction=0.025,
        pad=0.02,
    )

    cbar.set_label(
        colorbar_label,
        fontsize=8,
    )

    cbar.ax.tick_params(
        labelsize=7,
    )

    fig.suptitle(title)

    if show:
        plt.show()

    save_figure(
        fig,
        file_name,
        file_path,
    )

    return trials_to_remove, units_to_remove


def plot_training_history(
    trainer,
    title,
    file_name,
    file_path,
    show=False,
):

    h = {}
    if hasattr(trainer, 'history'):
        if hasattr(trainer.history, 'history'):
            h = trainer.history.history
        elif isinstance(trainer.history, dict):
            h = trainer.history
    elif hasattr(trainer, 'callbacks') and len(trainer.callbacks) > 0:
        cb = trainer.callbacks[0]
        if hasattr(cb, 'history') and isinstance(cb.history, dict):
            h = cb.history
        else:
            h = {
                'train_loss_epoch': getattr(cb, 'train_loss', []),
                'valid_loss_epoch': getattr(cb, 'valid_loss', []),
                'learning_rate': getattr(cb, 'lr', []),
            }

    train = np.asarray(h.get('train_loss_epoch', h.get('train_loss', [])))
    valid = np.asarray(h.get('valid_loss_epoch', h.get('valid_loss', [])))
    lr = np.asarray(h.get('learning_rate', h.get('lr', [])))

    if len(valid) == 0 and len(train) == 0:
        print(f"Skipping plot '{title}': no training history found.")
        return None

    trend = lambda x: np.diff(x) / np.maximum(np.abs(x[:-1]), 1e-8) if len(x) > 1 else np.array([])

    fig, ax = plt.subplots(1, 3, figsize=(12, 3.5), layout="constrained")

    # 1. Loss plot
    if len(valid) > 0:
        ax[0].plot(np.arange(1, len(valid) + 1), valid, color="tab:orange", label="Validation")
    if len(train) > 0:
        ax[0].plot(np.arange(1, len(train) + 1), train, color="tab:blue", label="Train")
    ax[0].set(title="Loss", xlabel="Epoch", ylabel="NLL loss")
    if len(valid) > 0 or len(train) > 0:
        ax[0].legend(frameon=False)

    # 2. Loss trend plot
    ax[1].axhline(0, color="black", ls="--", lw=1)
    if len(valid) > 1:
        ax[1].plot(np.arange(2, len(valid) + 1), trend(valid), color="tab:orange", label="Validation")
    if len(train) > 1:
        ax[1].plot(np.arange(2, len(train) + 1), trend(train), color="tab:blue", label="Train")
    ax[1].set(title="Loss trend", xlabel="Epoch", ylabel="Relative change")
    if len(valid) > 1 or len(train) > 1:
        ax[1].legend(frameon=False)

    # 3. Learning rate plot
    valid_lr = len(lr) > 0 and not np.all(np.isnan(lr))
    if valid_lr:
        ax[2].plot(np.arange(1, len(lr) + 1), lr, color="tab:green")
        ax[2].set_yscale("log")
    ax[2].set(title="Learning rate", xlabel="Epoch", ylabel="LR")

    fig.text(
        -0.05,
        0.5,
        title,
        rotation="vertical",
        va="center",
        ha="left",
        fontsize=12,
    )

    if show:
        plt.show()

    return save_figure(fig, file_name, file_path)


def get_cov_loading_matrices(cov_model):
    if hasattr(cov_model, "lambda_matrix"):
        return {
            "shared": cov_model.lambda_matrix
        }

    if hasattr(cov_model, "component_loadings"):
        return {
            component_name: cov_model.full_loading_matrix(component_name)
            for component_name in cov_model.component_loadings
        }

    raise TypeError(
        f"Unsupported covariance model: {type(cov_model).__name__}."
    )

def get_cov_length_scales(cov_model):
    if hasattr(cov_model, "length_scales"):
        return {
            "shared": F.softplus(cov_model.length_scales)
        }

    if hasattr(cov_model, "component_length_scales"):
        return {
            component_name: F.softplus(length_scales)
            for component_name, length_scales
            in cov_model.component_length_scales.items()
        }

    raise TypeError(
        f"Unsupported covariance model: {type(cov_model).__name__}."
    )

def get_covariance_matrix(cov_model):
    if hasattr(cov_model, "covariance_matrix"):
        covariance = cov_model.covariance_matrix()

    elif hasattr(cov_model, "build_component_covariance"):
        covariance = cov_model.build_component_covariance(
            cov_model.lambda_matrix,
            cov_model.length_scales,
        )

    elif hasattr(cov_model, "build_covariance_matrix"):
        lambda_matrix = cov_model.lambda_matrix.unsqueeze(0)

        cov_tensor = cov_model.build_covariance_matrix(
            lambda_matrix,
        )

        covariance = (
            cov_tensor @ cov_tensor.transpose(-1, -2)
        ).squeeze(0)

        return covariance

    else:
        raise TypeError(
            f"Unsupported covariance model: "
            f"{type(cov_model).__name__}."
        )

    covariance = covariance + cov_model.I

    noise_diag = torch.sigmoid(cov_model.noise.flatten())
    covariance.diagonal().add_(noise_diag)

    return covariance

def plot_cov_loading_matrix(
    mean_cov_lit_model,
    title,
    file_name,
    file_path,
    bin_times=None,
    vmax=None,
    show=False,
):
    cov_model = mean_cov_lit_model.full_model.cov_model
    loading_matrices = get_cov_loading_matrices(cov_model)

    if bin_times is None:
        bin_times = np.arange(cov_model.n_bins)

    bin_times = np.asarray(bin_times)

    loading_matrix = np.concatenate(
        [
            lambda_matrix.detach().cpu().numpy().transpose(2, 0, 1).reshape(
                lambda_matrix.size(-1),
                -1,
            )
            for lambda_matrix in loading_matrices.values()
        ],
        axis=0,
    )

    component_names = [
        component_name
        for component_name, lambda_matrix in loading_matrices.items()
        for _ in range(lambda_matrix.size(-1))
    ]

    component_boundaries = np.cumsum(
        [
            lambda_matrix.size(-1)
            for lambda_matrix in loading_matrices.values()
        ]
    )[:-1]

    if vmax is None:
        vmax = np.nanmax(np.abs(loading_matrix))

    if not np.isfinite(vmax) or vmax <= 0:
        vmax = 1.0

    vmin = -vmax

    fig, ax = plt.subplots(
        figsize=(
            max(4, cov_model.n_bins * 0.4),
            max(2, loading_matrix.shape[0] * 0.175),
        ),
        layout="constrained",
    )

    im = ax.imshow(
        loading_matrix,
        origin="lower",
        aspect="auto",
        interpolation="nearest",
        cmap="RdBu_r",
        vmin=vmin,
        vmax=vmax,
    )

    for bin_idx in range(1, cov_model.n_bins):
        ax.axvline(
            bin_idx * cov_model.n_units - 0.5,
            color="black",
            linewidth=0.7,
            alpha=0.7,
        )

    for boundary in component_boundaries:
        ax.axhline(
            boundary - 0.5,
            color="black",
            linewidth=1.0,
        )

    bin_centers = (
        np.arange(cov_model.n_bins) * cov_model.n_units
        + (cov_model.n_units - 1) / 2
    )

    ax.set(
        xlabel="Time bin",
        ylabel="Latent",
        xticks=bin_centers,
        xticklabels=np.round(bin_times, 2),
        yticks=np.arange(loading_matrix.shape[0]),
        yticklabels=component_names,
    )

    ax.tick_params(axis="x", labelrotation=90, labelsize=7)
    ax.tick_params(axis="y", labelsize=7)

    cbar = fig.colorbar(
        im,
        ax=ax,
        fraction=0.015,
        pad=0.01,
    )
    cbar.set_label(r"$\Lambda$", fontsize=8)
    cbar.ax.tick_params(labelsize=7)

    fig.suptitle(title)

    if show:
        plt.show()

    return save_figure(fig, file_name, file_path)


def plot_cov_noise(
    mean_cov_lit_model,
    title,
    file_name,
    file_path,
    bin_times=None,
    unit_names=None,
    vmax=None,
    show=False,
):
    noise = mean_cov_lit_model.full_model.cov_model.noise
    noise = torch.sigmoid(noise).detach().cpu().numpy()

    n_bins, n_units = noise.shape

    if bin_times is None:
        bin_times = np.arange(n_bins)

    if unit_names is None:
        unit_names = np.arange(n_units)

    if vmax is None:
        vmax = np.max(noise)

    xticks = [
        0,
        np.where(bin_times == 0)[0][0],
        n_bins - 1,
    ]

    fig, ax = plt.subplots(
        figsize=(5, 4),
        layout="constrained",
    )

    im = ax.imshow(
        noise.T,
        origin="lower",
        aspect="auto",
        interpolation="nearest",
        cmap="Reds",
        vmin=0,
        vmax=vmax,
    )

    ax.axvline(
        np.where(bin_times == 0)[0][0],
        color="black",
        linestyle="--",
        linewidth=1,
    )

    max_yticks = 12

    ytick_idx = np.unique(
        np.linspace(
            0,
            n_units - 1,
            min(max_yticks, n_units),
            dtype=int,
        )
    )

    ax.set(
        xlabel="Time",
        ylabel="Unit",
        xticks=xticks,
        xticklabels=[
            f"{bin_times[0]:g}",
            "0",
            f"{bin_times[-1]:g}",
        ],
        yticks=ytick_idx,
        yticklabels=np.asarray(unit_names)[ytick_idx],
    )

    ax.tick_params(
        axis="x",
        labelsize=7,
    )

    ax.tick_params(
        axis="y",
        labelsize=7,
    )

    cbar = fig.colorbar(
        im,
        ax=ax,
        fraction=0.025,
        pad=0.02,
    )

    cbar.set_label(
        "Noise variance",
        fontsize=8,
    )

    cbar.ax.tick_params(
        labelsize=7,
    )

    fig.suptitle(title)

    if show:
        plt.show()

    return save_figure(
        fig,
        file_name,
        file_path,
    )


def plot_cov_length_scales(
    mean_cov_lit_model,
    title,
    file_name,
    file_path,
    ymax=None,
    show=False,
):
    cov_model = mean_cov_lit_model.full_model.cov_model
    length_scales_dict = get_cov_length_scales(cov_model)

    length_scales = np.concatenate(
        [
            length_scale.detach().cpu().numpy()
            for length_scale in length_scales_dict.values()
        ]
    )

    component_names = [
        component_name
        for component_name, length_scale in length_scales_dict.items()
        for _ in range(length_scale.numel())
    ]

    component_boundaries = np.cumsum(
        [
            length_scale.numel()
            for length_scale in length_scales_dict.values()
        ]
    )[:-1]

    if ymax is None:
        ymax = np.max(length_scales)

    fig, ax = plt.subplots(
        figsize=(
            max(4, len(length_scales) * 0.225),
            3.5,
        ),
        layout="constrained",
    )

    latent_idx = np.arange(len(length_scales))

    ax.bar(
        latent_idx,
        length_scales,
        color="C0",
    )

    for boundary in component_boundaries:
        ax.axvline(
            boundary - 0.5,
            color="black",
            linewidth=1.0,
        )

    ax.set(
        xlabel="Latent component",
        ylabel="Length scale",
        xticks=latent_idx,
        xticklabels=component_names,
        ylim=(0, 1.05 * ymax),
    )

    ax.tick_params(axis="x", labelrotation=90, labelsize=7)
    ax.spines[["top", "right"]].set_visible(False)

    fig.suptitle(title)

    if show:
        plt.show()

    return save_figure(fig, file_name, file_path)


def plot_covariance_matrix(
    mean_cov_lit_model,
    title,
    file_name,
    file_path,
    bin_times=None,
    time_indices=None,
    vmax=None,
    linthresh=None,
    show=False,
):
    cov_model = mean_cov_lit_model.full_model.cov_model

    covariance_matrix = get_covariance_matrix(cov_model)
    covariance_matrix = covariance_matrix.detach().cpu().numpy()

    n_bins = cov_model.n_bins
    n_units = cov_model.n_units

    if bin_times is None:
        bin_times = np.arange(n_bins)

    if time_indices is None:
        time_indices = np.arange(n_bins)
    else:
        time_indices = np.atleast_1d(time_indices)

    feature_indices = np.concatenate(
        [
            np.arange(
                time_idx * n_units,
                (time_idx + 1) * n_units,
            )
            for time_idx in time_indices
        ]
    )

    covariance_matrix = covariance_matrix[
        np.ix_(feature_indices, feature_indices)
    ]

    bin_times = np.asarray(bin_times)[time_indices]
    n_bins = len(time_indices)

    if vmax is None:
        vmax = np.nanmax(np.abs(covariance_matrix))

    if not np.isfinite(vmax) or vmax <= 0:
        vmax = 1.0

    vmin = -vmax

    if linthresh is None:
        linthresh = max(vmax * 0.01, 1e-8)

    norm = mcolors.SymLogNorm(
        linthresh=linthresh,
        vmin=vmin,
        vmax=vmax,
        base=10,
    )

    fig, ax = plt.subplots(
        figsize=(
            max(5, n_bins * 0.25),
            max(5, n_bins * 0.25),
        ),
        layout="constrained",
    )

    im = ax.imshow(
        covariance_matrix,
        origin="lower",
        aspect="equal",
        interpolation="nearest",
        cmap="RdBu_r",
        norm=norm,
    )

    for bin_idx in range(1, n_bins):
        line_pos = bin_idx * n_units - 0.5

        ax.axvline(
            line_pos,
            color="black",
            linewidth=0.5,
            alpha=0.5,
        )

        ax.axhline(
            line_pos,
            color="black",
            linewidth=0.5,
            alpha=0.5,
        )

    bin_centers = (
        np.arange(n_bins) * n_units
        + (n_units - 1) / 2
    )

    tick_labels = np.round(bin_times, 2)

    ax.set(
        xticks=bin_centers,
        xticklabels=tick_labels,
        yticks=bin_centers,
        yticklabels=tick_labels,
    )

    ax.tick_params(axis="x", labelrotation=90, labelsize=7)
    ax.tick_params(axis="y", labelsize=7)

    cbar = fig.colorbar(
        im,
        ax=ax,
        fraction=0.046,
        pad=0.04,
    )
    cbar.set_label(
        "Covariance (SymLog Scale)",
        fontsize=8,
    )
    cbar.ax.tick_params(labelsize=7)

    fig.suptitle(title)

    if show:
        plt.show()

    return save_figure(fig, file_name, file_path)


def plot_unit_covariance(
    mean_cov_lit_model,
    unit_idx,
    title,
    file_name,
    file_path,
    bin_times=None,
    unit_names=None,
    cmap="RdBu_r",
    vmax=None,
    ymax=None,
    figsize=(5, 3),
    show=False,
):
    cov_model = mean_cov_lit_model.full_model.cov_model
    covariance = get_covariance_matrix(cov_model)
    covariance = covariance.detach().cpu().numpy()

    n_bins = cov_model.n_bins
    n_units = cov_model.n_units

    if bin_times is None:
        bin_times = np.arange(n_bins)

    if unit_names is None:
        unit_names = np.arange(n_units)

    bin_times = np.asarray(bin_times)
    unit_names = np.asarray(unit_names)

    if unit_idx < 0 or unit_idx >= n_units:
        raise ValueError(
            f"unit_idx must be in [0, {n_units - 1}], got {unit_idx}."
        )

    if bin_times.size != n_bins:
        raise ValueError("bin_times must contain one value per bin.")

    if unit_names.size != n_units:
        raise ValueError("unit_names must contain one name per unit.")

    other_unit_idx = np.delete(np.arange(n_units), unit_idx)

    unit_cov = np.empty((other_unit_idx.size, n_bins), dtype=float)

    for bin_idx in range(n_bins):
        feature_idx = bin_idx * n_units + unit_idx
        block_start = bin_idx * n_units
        block_end = (bin_idx + 1) * n_units

        diag_block_values = covariance[
            feature_idx,
            block_start:block_end,
        ]
        unit_cov[:, bin_idx] = diag_block_values[other_unit_idx]

    mean_by_bin = np.nanmean(unit_cov, axis=0)

    if vmax is None:
        vmax = np.nanmax(np.abs(unit_cov))

    if not np.isfinite(vmax) or vmax <= 0:
        vmax = 1.0

    vmin = -vmax

    if ymax is None:
        ymax = np.nanmax(np.abs(mean_by_bin))

    if not np.isfinite(ymax) or ymax <= 0:
        ymax = 1.0

    xticks = [
        bin_times[0],
        0,
        bin_times[-1],
    ]

    fig = plt.figure(
        figsize=figsize,
        layout="constrained",
    )

    gs = fig.add_gridspec(
        2,
        1,
        height_ratios=[4, 1],
        hspace=0.05,
    )

    ax_heatmap = fig.add_subplot(gs[0])
    ax_mean = fig.add_subplot(
        gs[1],
        sharex=ax_heatmap,
    )

    im = ax_heatmap.imshow(
        unit_cov,
        origin="lower",
        aspect="auto",
        interpolation="nearest",
        cmap=cmap,
        vmin=vmin,
        vmax=vmax,
        extent=[
            bin_times[0],
            bin_times[-1],
            0,
            unit_cov.shape[0],
        ],
    )

    ax_heatmap.axvline(
        0,
        color="black",
        linestyle="--",
        linewidth=1,
    )

    max_yticks = 12

    ytick_pos = np.unique(
        np.linspace(
            0,
            unit_cov.shape[0] - 1,
            min(max_yticks, unit_cov.shape[0]),
            dtype=int,
        )
    )

    ax_heatmap.set(
        ylabel="Other unit",
        yticks=ytick_pos + 0.5,
        yticklabels=unit_names[other_unit_idx][ytick_pos],
    )

    ax_heatmap.tick_params(
        axis="x",
        bottom=False,
        labelbottom=False,
    )

    ax_heatmap.tick_params(
        axis="y",
        labelsize=7,
    )

    ax_heatmap.spines[["top", "right"]].set_visible(False)

    ax_mean.plot(
        bin_times,
        mean_by_bin,
        color="tab:blue",
        linewidth=2,
    )

    ax_mean.axhline(
        0,
        color="black",
        linestyle=":",
        linewidth=1,
    )

    ax_mean.axvline(
        0,
        color="black",
        linestyle="--",
        linewidth=1,
    )

    ax_mean.set(
        xlabel="Time from press onset (s)",
        ylabel="Mean\ncovariance",
        xticks=xticks,
        xticklabels=[
            f"{bin_times[0]:g}",
            "0",
            f"{bin_times[-1]:g}",
        ],
        ylim=(-ymax, ymax),
    )

    ax_mean.spines[["top", "right"]].set_visible(False)

    cbar = fig.colorbar(
        im,
        ax=ax_heatmap,
        fraction=0.025,
        pad=0.02,
    )

    cbar.set_label(
        "Covariance",
        fontsize=8,
    )

    cbar.ax.tick_params(
        labelsize=7,
    )

    fig.suptitle(title)

    if show:
        plt.show()

    return save_figure(
        fig,
        file_name,
        file_path,
    )


def plot_prediction(
    Y,
    Y_hat,
    trial_idx,
    unit_idx,
    bin_times,
    title,
    filename,
    filepath,
    figsize=(6.5, 2.6),
    show=False,
    target_label="Synthetic data (generated)",
    prediction_label="Model prediction",
    target_color="tab:green",
    prediction_color="tab:purple",
    Y_reference=None,
    reference_label="Real data",
):
    """
    One unit in one trial: the target the model was trained on vs. its prediction.

    ``Y`` is the target returned by ``predict_loader`` -- for the synthetic
    steps this is the data generated by that step (not the recorded spikes),
    so it is labelled as such. ``Y_reference`` optionally adds a third, thin
    grey trace (e.g. the recorded data of the same trial) for context.
    """
    to_numpy = lambda x: (
        x.detach().cpu().numpy()
        if torch.is_tensor(x)
        else np.asarray(x)
    )

    y = to_numpy(Y[trial_idx])[:, unit_idx]
    y_hat = to_numpy(Y_hat[trial_idx])[:, unit_idx]
    bin_times = np.asarray(bin_times)

    fig, ax = plt.subplots(figsize=figsize, layout="constrained")

    if Y_reference is not None:
        ax.plot(
            bin_times,
            to_numpy(Y_reference[trial_idx])[:, unit_idx],
            color="0.6",
            linewidth=1.2,
            label=reference_label,
        )
    ax.plot(
        bin_times,
        y,
        color=target_color,
        linewidth=2,
        marker="o",
        markersize=3,
        label=target_label,
    )
    ax.plot(
        bin_times,
        y_hat,
        color=prediction_color,
        linewidth=2,
        label=prediction_label,
    )

    ax.axvline(0, color="black", linestyle="--", linewidth=1)
    ax.set_xlabel("Time from press onset (s)", fontsize=11)
    ax.set_ylabel("Neural activity", fontsize=11)
    ax.tick_params(labelsize=10)
    ax.legend(frameon=False, fontsize=10, ncol=3, loc="lower center",
              bbox_to_anchor=(0.5, 1.0))
    ax.spines[["top", "right"]].set_visible(False)

    fig.suptitle(title, fontsize=12)

    if show:
        plt.show()

    return save_figure(fig, filename, filepath, dpi=200)


def plot_train_valid_metrics_comparison(
    correlations_train,
    correlations_valid,
    r2s_train,
    r2s_valid,
    mses_train,
    mses_valid,
    title,
    filename,
    filepath,
    figsize=(7, 4),
    show=False,
):
    metrics = [
        (
            "Correlation",
            np.asarray(correlations_train, dtype=float),
            np.asarray(correlations_valid, dtype=float),
            "tab:brown",
        ),
        (
            r"$R^2$",
            np.asarray(r2s_train, dtype=float),
            np.asarray(r2s_valid, dtype=float),
            "tab:brown",
        ),
        (
            "MSE",
            np.asarray(mses_train, dtype=float),
            np.asarray(mses_valid, dtype=float),
            "tab:brown",
        ),
    ]

    fig, axes = plt.subplots(1, 3, figsize=figsize, layout="constrained")

    for idx, (metric_name, train, valid, color) in enumerate(metrics):
        finite = np.isfinite(train) & np.isfinite(valid)
        train = train[finite]
        valid = valid[finite]

        ax = axes[idx]

        box = ax.boxplot(
            [train, valid],
            tick_labels=["Train", "Validation"],
            patch_artist=True,
            widths=0.55,
            medianprops=dict(color="black", linewidth=1.5),
            whiskerprops=dict(color="black", linewidth=1.0),
            capprops=dict(color="black", linewidth=1.0),
            boxprops=dict(linewidth=1.0, color="black"),
            flierprops=dict(
                marker="o",
                markersize=4,
                markerfacecolor=color,
                markeredgecolor="none",
                alpha=0.35,
            ),
        )

        box["boxes"][0].set_facecolor("tab:blue")
        box["boxes"][0].set_alpha(0.45)
        box["boxes"][1].set_facecolor("tab:orange")
        box["boxes"][1].set_alpha(0.45)

        ax.set_title(metric_name, x=0.15, y=0.98, ha="left")
        ax.set_ylabel(metric_name)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.yaxis.grid(True, linestyle="--", alpha=0.35)
        ax.set_axisbelow(True)

    fig.suptitle(title)

    if show:
        plt.show()

    return save_figure(fig, filename, filepath)


# def plot_model_metrics_comparison(
#     correlations_x_train,
#     correlations_x_valid,
#     r2s_x_train,
#     r2s_x_valid,
#     mses_x_train,
#     mses_x_valid,
#     correlations_y_train,
#     correlations_y_valid,
#     r2s_y_train,
#     r2s_y_valid,
#     mses_y_train,
#     mses_y_valid,
#     x_label,
#     y_label,
#     file_name,
#     file_path,
#     title=None,
#     bins=100,
#     figsize=(14, 7),
#     show=False,
# ):
#     metrics = [
#         (
#             "Correlation",
#             correlations_x_train,
#             correlations_x_valid,
#             correlations_y_train,
#             correlations_y_valid,
#         ),
#         (
#             r"$R^2$",
#             r2s_x_train,
#             r2s_x_valid,
#             r2s_y_train,
#             r2s_y_valid,
#         ),
#         (
#             "MSE",
#             mses_x_train,
#             mses_x_valid,
#             mses_y_train,
#             mses_y_valid,
#         ),
#     ]

#     fig, axes = plt.subplots(2, 3, figsize=figsize, layout="constrained")

#     for idx, (metric_name, x_train, x_valid, y_train, y_valid) in enumerate(metrics):
#         x_train = np.asarray(x_train, dtype=float)
#         x_valid = np.asarray(x_valid, dtype=float)
#         y_train = np.asarray(y_train, dtype=float)
#         y_valid = np.asarray(y_valid, dtype=float)

#         finite_train = np.isfinite(x_train) & np.isfinite(y_train)
#         finite_valid = np.isfinite(x_valid) & np.isfinite(y_valid)

#         x_train, y_train = x_train[finite_train], y_train[finite_train]
#         x_valid, y_valid = x_valid[finite_valid], y_valid[finite_valid]

#         lower = min(x_train.min(), x_valid.min(), y_train.min(), y_valid.min())
#         upper = max(x_train.max(), x_valid.max(), y_train.max(), y_valid.max())
#         span = max(upper - lower, 1e-8)
#         xlim = (lower - 0.1 * span, upper + 0.4 * span)
#         ylim = (lower - 0.1 * span, upper + 0.4 * span)

#         ax = axes[0, idx]

#         ax.scatter(
#             x_train,
#             y_train,
#             s=32,
#             color="tab:blue",
#             edgecolor="none",
#             label="Training",
#             zorder=1,
#         )
#         ax.scatter(
#             x_valid,
#             y_valid,
#             s=32,
#             color="tab:orange",
#             edgecolor="none",
#             label="Validation",
#             zorder=2,
#         )
#         ax.plot(xlim, ylim, color="gray", linestyle="--", linewidth=1.5)
#         ax.set_xlim(xlim)
#         ax.set_ylim(ylim)
#         ax.set_aspect("equal")
#         ax.set_xlabel(f"{x_label} {metric_name}")
#         ax.set_ylabel(f"{y_label} {metric_name}")
#         ax.set_title(metric_name, x=0.15, y=0.98, ha="left")
#         ax.legend(frameon=False, loc="upper left")
#         ax.spines["top"].set_visible(False)
#         ax.spines["right"].set_visible(False)

#         difference_train = x_train - y_train
#         difference_valid = x_valid - y_valid
#         limit = max(
#             np.max(np.abs(difference_train)),
#             np.max(np.abs(difference_valid)),
#             1e-8,
#         )
#         hist_limit = 4 * limit
#         edges = np.linspace(-hist_limit, hist_limit, bins + 1)

#         ax = axes[1, idx]

#         counts_train, _, _ = ax.hist(
#             difference_train,
#             bins=edges,
#             color="tab:blue",
#             alpha=0.5,
#             edgecolor="none",
#             label="Training",
#         )
#         counts_valid, _, _ = ax.hist(
#             difference_valid,
#             bins=edges,
#             color="tab:orange",
#             alpha=0.5,
#             edgecolor="none",
#             label="Validation",
#         )
#         ymax = max(np.max(counts_train), np.max(counts_valid), 1.0)
#         ax.set_xlim(-hist_limit, hist_limit)
#         ax.set_ylim(0, 2 * ymax)
#         ax.set_ylabel("")
#         ax.set_xlabel("")
#         ax.set_yticks([])
#         ax.set_title(metric_name, x=0.15, y=0.98, ha="left")
#         ax.legend(frameon=False, loc="upper left")
#         ax.spines["top"].set_visible(False)
#         ax.spines["right"].set_visible(False)
#         ax.spines["left"].set_visible(False)

#     fig.suptitle(title)

#     if show:
#         plt.show()

#     return save_figure(fig, file_name, file_path, transparent=True)

def plot_model_metrics_comparison(
    correlations_x_train,
    correlations_x_valid,
    r2s_x_train,
    r2s_x_valid,
    mses_x_train,
    mses_x_valid,
    correlations_y_train,
    correlations_y_valid,
    r2s_y_train,
    r2s_y_valid,
    mses_y_train,
    mses_y_valid,
    x_label,
    y_label,
    file_name,
    file_path,
    title=None,
    bins=30,
    figsize=(14, 7),
    show=False,
):
    metrics = [
        ("Correlation", correlations_x_train, correlations_x_valid, correlations_y_train, correlations_y_valid),
        (r"$R^2$", r2s_x_train, r2s_x_valid, r2s_y_train, r2s_y_valid),
        ("MSE", mses_x_train, mses_x_valid, mses_y_train, mses_y_valid),
    ]

    fig, axes = plt.subplots(2, 3, figsize=figsize, layout="constrained")
    
    if title is None:
        title = f"{x_label} vs {y_label} Model Comparison"
    fig.suptitle(title, fontweight="bold", fontsize=13, y=1.05)

    for idx, (metric_name, x_train, x_valid, y_train, y_valid) in enumerate(metrics):
        x_train = np.nan_to_num(np.asarray(x_train, dtype=float), nan=0.0)
        x_valid = np.nan_to_num(np.asarray(x_valid, dtype=float), nan=0.0)
        y_train = np.nan_to_num(np.asarray(y_train, dtype=float), nan=0.0)
        y_valid = np.nan_to_num(np.asarray(y_valid, dtype=float), nan=0.0)

        lower = min(x_train.min(), x_valid.min(), y_train.min(), y_valid.min())
        upper = max(x_train.max(), x_valid.max(), y_train.max(), y_valid.max())
        span = max(upper - lower, 1e-8)
        
        # Tighter limits for scatter
        xlim = (lower - 0.05 * span, upper + 0.05 * span)
        ylim = (lower - 0.05 * span, upper + 0.05 * span)

        ax = axes[0, idx]
        ax.scatter(x_train, y_train, s=24, color="tab:blue", alpha=0.7, edgecolor="none", label="Training", zorder=2)
        ax.scatter(x_valid, y_valid, s=24, color="tab:orange", alpha=0.7, edgecolor="none", label="Validation", zorder=3)
        ax.plot(xlim, ylim, color="gray", linestyle="--", linewidth=1.5, zorder=1)
        ax.set_xlim(xlim)
        ax.set_ylim(ylim)
        ax.set_aspect("equal")
        ax.set_xlabel(f"{x_label} {metric_name}")
        ax.set_ylabel(f"{y_label} {metric_name}")
        ax.set_title(metric_name)
        ax.legend(frameon=False, loc="best")
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

        difference_train = x_train - y_train
        difference_valid = x_valid - y_valid
        limit = max(np.max(np.abs(difference_train)), np.max(np.abs(difference_valid)), 1e-8)
        
        # Tighter limits for histograms (target image doesn't squish data into the middle)
        hist_limit = 1.1 * limit
        edges = np.linspace(-hist_limit, hist_limit, bins + 1)

        ax = axes[1, idx]
        counts_train, _, _ = ax.hist(difference_train, bins=edges, color="tab:blue", alpha=0.6, edgecolor="white", linewidth=0.5, label="Training")
        counts_valid, _, _ = ax.hist(difference_valid, bins=edges, color="tab:orange", alpha=0.6, edgecolor="white", linewidth=0.5, label="Validation")
        ymax = max(np.max(counts_train), np.max(counts_valid), 1.0)
        
        ax.axvline(0, color="gray", linestyle="--")
        ax.set_xlim(-hist_limit, hist_limit)
        ax.set_ylim(0, 1.1 * ymax)
        ax.set_ylabel("Number of units")
        ax.set_xlabel(f"{x_label} - {y_label} {metric_name}")
        ax.legend(frameon=False, loc="best")
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    if show:
        plt.show()

    return save_figure(fig, file_name, file_path)

def plot_model_metric_improvement(
    mse_trial_baseline,
    mse_trial_model,
    corr_trial_baseline,
    corr_trial_model,
    r2_trial_baseline,
    r2_trial_model,
    title,
    file_name,
    file_path,
    alpha=0.05,
    show=False,
):
    n_units = len(mse_trial_baseline)
    p_values_mse, p_values_corr, p_values_r2 = [], [], []
    better_mse, better_corr, better_r2 = [], [], []

    for unit_idx in range(n_units):
        mse_b = np.asarray(mse_trial_baseline[unit_idx], dtype=float)
        mse_m = np.asarray(mse_trial_model[unit_idx], dtype=float)
        corr_b = np.nan_to_num(np.asarray(corr_trial_baseline[unit_idx], dtype=float), nan=0.0)
        corr_m = np.nan_to_num(np.asarray(corr_trial_model[unit_idx], dtype=float), nan=0.0)
        r2_b = np.nan_to_num(np.asarray(r2_trial_baseline[unit_idx], dtype=float), nan=0.0)
        r2_m = np.nan_to_num(np.asarray(r2_trial_model[unit_idx], dtype=float), nan=0.0)

        try:
            _, p_corr = wilcoxon(corr_b, corr_m)
        except ValueError:
            p_corr = 1.0

        try:
            _, p_r2 = wilcoxon(r2_b, r2_m)
        except ValueError:
            p_r2 = 1.0

        try:
            _, p_mse = wilcoxon(mse_b, mse_m)
        except ValueError:
            p_mse = 1.0

        p_values_corr.append(p_corr)
        p_values_r2.append(p_r2)
        p_values_mse.append(p_mse)

        better_corr.append(np.nanmean(corr_m) > np.nanmean(corr_b))
        better_r2.append(np.nanmean(r2_m) > np.nanmean(r2_b))
        better_mse.append(np.nanmean(mse_m) < np.nanmean(mse_b))

    def get_proportions(pvals, is_better):
        reject = multipletests(np.nan_to_num(pvals, nan=1.0), alpha=alpha, method="fdr_bh")[0]
        sig = sum(1 for rejected, better in zip(reject, is_better) if rejected and better)
        total = len(pvals)
        return sig / total, (total - sig) / total

    sig_mse, nonsig_mse = get_proportions(p_values_mse, better_mse)
    sig_corr, nonsig_corr = get_proportions(p_values_corr, better_corr)
    sig_r2, nonsig_r2 = get_proportions(p_values_r2, better_r2)

    metrics = ["MSE", "Correlation", r"$R^2$"]
    significant = [sig_mse, sig_corr, sig_r2]
    no_significant_improvement = [nonsig_mse, nonsig_corr, nonsig_r2]

    fig, ax = plt.subplots(figsize=(6, 6))

    p1 = ax.bar(
        metrics,
        significant,
        color="#4558C4",
        label="Significant improvement",
    )

    p2 = ax.bar(
        metrics,
        no_significant_improvement,
        bottom=significant,
        color="#C42A2F",
        label="No significant improvement",
    )

    ax.bar_label(p1, label_type="center", fmt="%.2f", fontsize=12)
    ax.bar_label(p2, label_type="center", fmt="%.2f", fontsize=12)

    ax.set_ylim(0, 1)
    ax.set_ylabel("Proportion of units", fontsize=14)

    ax.tick_params(axis="both", labelsize=14)

    for spine in ["top", "right", "left", "bottom"]:
        ax.spines[spine].set_visible(False)

    ax.yaxis.grid(True, linestyle="--", alpha=0.7, color="grey", linewidth=1)
    ax.set_axisbelow(True)
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1), ncol=2, frameon=False, fontsize=14)

    fig.suptitle(
        title,
        x=0.5,
        y=1.02,
        fontsize=18,
    )
    if show:
        plt.show()

    return save_figure(fig, file_name, file_path)


def plot_shap(
    shap_values,
    title,
    file_name, 
    file_path,
    bin_times=None,
    unit_names=None,
    cmap="RdBu_r",
    center_zero=False,
    figsize=(5, 4),
    show=False,
):
    shap_values = np.asarray(shap_values, dtype=float)


    if shap_values.ndim != 2:
        raise ValueError(
            "shap_values must have shape (n_bins, n_units). "
            f"Received shape {shap_values.shape}."
        )


    n_bins, n_units = shap_values.shape


    if bin_times is None:
        bin_times = np.arange(n_bins)
    if unit_names is None:
        unit_names = np.arange(n_units)


    bin_times = np.asarray(bin_times)
    unit_names = np.asarray(unit_names)


    if bin_times.size != n_bins:
        raise ValueError("bin_times must contain one value per bin.")
    if unit_names.size != n_units:
        raise ValueError("unit_names must contain one name per unit.")


    if not np.isfinite(shap_values).any():
        # e.g. the Pearson r of an input that is constant over the explained trials is undefined (0/0) everywhere
        print(f"Skipped {file_name}: all values are NaN (the correlation is undefined)")
        return None


    if center_zero:
        vmin = -np.nanmax(np.abs(shap_values))
        vmax = np.nanmax(np.abs(shap_values))
    else:
        vmin = 0
        vmax = np.nanmax(shap_values)


    mean_by_unit = np.nanmean(shap_values, axis=0)
    mean_by_bin = np.nanmean(shap_values, axis=1)


    fig = plt.figure(figsize=figsize, layout="constrained")
    gs = fig.add_gridspec(
        2,
        2,
        width_ratios=[0.25, 1],
        height_ratios=[1, 0.25],
        wspace=0.03,
        hspace=0.03,
    )


    ax_main = fig.add_subplot(gs[0, 1])
    ax_left = fig.add_subplot(gs[0, 0], sharey=ax_main)
    ax_bottom = fig.add_subplot(gs[1, 1])
    ax_corner = fig.add_subplot(gs[1, 0])
    ax_corner.axis("off")


    im = ax_main.imshow(
        shap_values.T,
        origin="lower",
        aspect="auto",
        interpolation="nearest",
        cmap=cmap,
        vmin=vmin,
        vmax=vmax,
    )


    ax_main.set_title(title, y=1.02)
    ax_main.set_xticks([])
    max_yticks = 12
    ytick_idx = np.unique(
        np.linspace(0, n_units - 1, min(max_yticks, n_units), dtype=int)
    )


    ax_main.set_yticks(ytick_idx)
    ax_main.tick_params(axis="y", left=False, labelleft=False)
    ax_main.spines[["top", "right"]].set_visible(False)


    unit_idx = np.arange(n_units)


    ax_left.axvline(0, color="black", linewidth=0.8, zorder=0)


    ax_left.hlines(
        y=unit_idx,
        xmin=0,
        xmax=mean_by_unit,
        color="black",
        linewidth=1.1,
        zorder=1,
    )


    ax_left.scatter(
        mean_by_unit,
        unit_idx,
        color="black",
        s=14,
        zorder=2,
    )


    left_limit = max(np.nanmax(np.abs(mean_by_unit)), np.finfo(float).eps)
    ax_left.set_xlim(-1.1 * left_limit, 1.1 * left_limit)


    ax_left.set_ylabel("Unit")
    ax_left.set_yticks(ytick_idx, unit_names[ytick_idx], fontsize=7)
    ax_left.set_xlabel("Mean SHAP", fontsize=8)
    ax_left.tick_params(axis="x", labelsize=7)
    ax_left.tick_params(axis="y", labelsize=7)
    ax_left.spines[["top", "right"]].set_visible(False)


    ax_bottom.axhline(0, color="black", linewidth=0.8, zorder=0)


    ax_bottom.plot(
        bin_times,
        mean_by_bin,
        color="black",
        linewidth=1.5,
    )


    ax_bottom.fill_between(
        bin_times,
        0,
        mean_by_bin,
        color="black",
        alpha=0.20,
    )


    ax_bottom.set_xlabel("Time")
    ax_bottom.set_ylabel("Mean\nSHAP", fontsize=8)
    ax_bottom.tick_params(axis="both", labelsize=7)
    ax_bottom.spines[["top", "right"]].set_visible(False)


    cbar = fig.colorbar(
        im,
        ax=ax_main,
        fraction=0.025,
        pad=0.02,
    )
    cbar.set_label("SHAP value", fontsize=8)
    cbar.ax.tick_params(labelsize=7)


    if show:
        plt.show()


    return save_figure(fig, file_name, file_path)


def plot_shap_hist(
    unit_bin_shap_shuffles,
    unit_bin_shap_permutations,
    variable_name,
    unit_name,
    bin_time,
    color,
    title,
    filename,
    filepath,
    bins=50,
    show=False,
):
    fig, ax = plt.subplots(1, 1, figsize=(4, 4), layout="constrained")
    shuffle_values = unit_bin_shap_shuffles[np.isfinite(unit_bin_shap_shuffles)]
    permutation_values = unit_bin_shap_permutations[np.isfinite(unit_bin_shap_permutations)]
    values = np.concatenate([shuffle_values, permutation_values])
    bin_edges = np.linspace(values.min(), values.max(), bins + 1)
    ax.hist(shuffle_values, bins=bin_edges, density=True, color="gray", edgecolor=None, alpha=0.5, label="Shuffle null")
    ax.hist(permutation_values, bins=bin_edges, density=True, color=color, edgecolor=None, alpha=0.5, label="Permutation")
    ax.axvline(shuffle_values.mean(), color="gray", linestyle="--", linewidth=2, label="Shuffle mean")
    ax.axvline(permutation_values.mean(), color=color, linestyle="--", linewidth=2, label="Permutation mean")
    ax.set_xlabel("SHAP value")
    ax.set_ylabel("Density")
    ax.legend(frameon=False, fontsize=8)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    fig.suptitle(title)
    if show:
        plt.show()
    return save_figure(fig, filename, filepath)


def plot_variable_selectivity_hist(
    unit_selectivity_shuffles,
    unit_selectivity_permutations,
    variable_name,
    unit_name,
    color,
    title,
    filename,
    filepath,
    bins=50,
    show=False,
):
    fig, ax = plt.subplots(1, 1, figsize=(4, 4), layout="constrained")
    shuffle_values = unit_selectivity_shuffles[np.isfinite(unit_selectivity_shuffles)]
    permutation_values = unit_selectivity_permutations[np.isfinite(unit_selectivity_permutations)]
    values = np.concatenate([shuffle_values, permutation_values])
    bin_edges = np.linspace(values.min(), values.max(), bins + 1)
    ax.hist(shuffle_values, bins=bin_edges, density=True, color="gray", edgecolor=None, alpha=0.5, label="Shuffle null")
    ax.hist(permutation_values, bins=bin_edges, density=True, color=color, edgecolor=None, alpha=0.5, label="Permutation")
    ax.axvline(shuffle_values.mean(), color="gray", linestyle="--", linewidth=2, label="Shuffle mean")
    ax.axvline(permutation_values.mean(), color=color, linestyle="--", linewidth=2, label="Permutation mean")
    ax.set_xlabel("Mean absolute SHAP")
    ax.set_ylabel("Density")
    ax.legend(frameon=False, fontsize=8)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    fig.suptitle(title)
    if show:
        plt.show()
    return save_figure(fig, filename, filepath)


def plot_variable_selectivity_curves(
    variable_selectivity,
    variable_name,
    significant,
    color,
    title,
    filename,
    filepath,
    show=False,
):
    fig, ax = plt.subplots(1, 1, figsize=(4, 4), layout="constrained")
    sort_idx = np.argsort(variable_selectivity)
    sorted_selectivity = variable_selectivity[sort_idx]
    sorted_significant = significant[sort_idx]
    x = np.arange(1, len(sorted_selectivity) + 1)
    split_idx = np.argmax(sorted_significant) if sorted_significant.any() else len(sorted_significant) - 1
    ax.plot(x[: split_idx + 1], sorted_selectivity[: split_idx + 1], color=color, linewidth=2.5, alpha=0.3)
    ax.plot(x[split_idx:], sorted_selectivity[split_idx:], color=color, linewidth=2.5, alpha=1.0)
    ax.set_xlabel("Units")
    ax.set_ylabel("Effect size")
    ax.set_xlim(1, len(sorted_selectivity))
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    fig.suptitle(title)
    if show:
        plt.show()
    return save_figure(fig, filename, filepath)


def plot_variable_selectivity_pca(
    variable_selectivities,
    variable_selectivity,
    variable_name,
    significant,
    color,
    title,
    filename,
    filepath,
    show=False,
):
    unit_features = variable_selectivities.T
    unit_coordinates = PCA(n_components=2).fit_transform(unit_features)
    fig, ax = plt.subplots(1, 1, figsize=(4, 4), layout="constrained")
    norm = mcolors.Normalize(vmin=np.nanmin(variable_selectivity), vmax=np.nanmax(variable_selectivity))
    base_rgb = mcolors.to_rgb(color)
    alphas = np.clip(norm(variable_selectivity), 0.05, 1.0)
    colors = [(*base_rgb, alpha) for alpha in alphas]
    edgecolors = ["black" if sig else "none" for sig in significant]
    ax.scatter(
        unit_coordinates[:, 0],
        unit_coordinates[:, 1],
        color=colors,
        s=70,
        edgecolors=edgecolors,
        linewidths=1.2,
    )
    ax.set_xlabel("PC1")
    ax.set_ylabel("PC2")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    fig.suptitle(title)
    if show:
        plt.show()
    return save_figure(fig, filename, filepath)


def plot_class_selectivity_pca(
    variable_selectivity,
    class_name,
    significant,
    color,
    title,
    filename,
    filepath,
    show=False,
):
    unit_features = variable_selectivity.T
    unit_coordinates = PCA(n_components=2).fit_transform(unit_features)
    fig, ax = plt.subplots(1, 1, figsize=(4, 4), layout="constrained")
    colors = [color if sig else mcolors.to_rgba(color, alpha=0.15) for sig in significant]
    edgecolors = ["black" if sig else "lightgray" for sig in significant]
    ax.scatter(
        unit_coordinates[:, 0],
        unit_coordinates[:, 1],
        c=colors,
        s=70,
        edgecolors=edgecolors,
        linewidths=1.2,
    )
    ax.set_title(class_name.replace("_", " ").title())
    ax.set_xlabel("PC1")
    ax.set_ylabel("PC2")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    fig.suptitle(title)
    if show:
        plt.show()
    return save_figure(fig, filename, filepath)


def plot_variable_selectivity_matrix(
    variable_selectivity,
    variable_names,
    unit_names,
    significant,
    variable_colors,
    title,
    filename,
    filepath,
    show=False,
    unit_labels=True,
):
    unit_scores = np.nanmean(variable_selectivity, axis=0)
    sort_idx = np.argsort(-unit_scores)
    sorted_matrix = variable_selectivity[:, sort_idx]
    sorted_significant = significant[:, sort_idx]
    sorted_unit_names = unit_names[sort_idx]
    vmin = np.nanmin(sorted_matrix)
    vmax = np.nanmax(sorted_matrix)
    n_vars, n_units = sorted_matrix.shape
    # unit_labels=False (pooled sessions): no tick per unit and a capped width
    width = max(8, 0.15 * n_units) if unit_labels else min(max(8, 0.02 * n_units), 20)
    fig, ax = plt.subplots(1, 1, figsize=(width, 4), layout="constrained")
    row_height = 0.7
    row_gap = 0.3
    for row_idx, color in enumerate(variable_colors):
        row_values = sorted_matrix[row_idx : row_idx + 1]
        cmap = mcolors.LinearSegmentedColormap.from_list(f"var_{row_idx}", ["white", color], N=256)
        center = row_idx * (row_height + row_gap)
        ax.imshow(
            row_values,
            aspect="auto",
            interpolation="nearest",
            vmin=vmin,
            vmax=vmax,
            cmap=cmap,
            extent=[-0.5, n_units - 0.5, center - row_height / 2.0, center + row_height / 2.0],
        )
        selected_units = np.where(sorted_significant[row_idx])[0]
        for unit_idx in selected_units:
            ax.add_patch(
                plt.Rectangle(
                    (unit_idx - 0.5, center - row_height / 2.0),
                    1.0,
                    row_height,
                    fill=False,
                    edgecolor="black",
                    linewidth=0.8,
                )
            )
    row_positions = [i * (row_height + row_gap) for i in range(n_vars)]
    if unit_labels:
        ax.set_xticks(np.arange(n_units))
        ax.set_xticklabels(sorted_unit_names, rotation=90, fontsize=7)
    else:
        ax.set_xticks([])
    ax.set_yticks(row_positions)
    ax.set_yticklabels(variable_names, fontsize=9)
    ax.set_xlim(-0.5, n_units - 0.5)
    ax.set_ylim(-row_gap, (n_vars - 1) * (row_height + row_gap) + row_height + row_gap)
    ax.set_xlabel("Units" if unit_labels else f"Units (n = {n_units}, sorted by mean selectivity)")
    ax.set_ylabel("Variables")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    fig.suptitle(title)
    if show:
        plt.show()
    return save_figure(fig, filename, filepath)


def plot_class_selectivity_matrix(
    class_selectivity,
    class_names,
    unit_names,
    significant,
    class_colors,
    title,
    filename,
    filepath,
    show=False,
    unit_labels=True,
):
    unit_scores = np.nanmean(class_selectivity, axis=0)
    sort_idx = np.argsort(-unit_scores)
    sorted_matrix = class_selectivity[:, sort_idx]
    sorted_significant = significant[:, sort_idx]
    sorted_unit_names = unit_names[sort_idx]
    n_classes, n_units = sorted_matrix.shape
    # unit_labels=False (pooled sessions): no tick per unit and a capped width
    width = max(8, 0.15 * n_units) if unit_labels else min(max(8, 0.02 * n_units), 20)
    fig, ax = plt.subplots(1, 1, figsize=(width, 4), layout="constrained")
    row_height = 0.7
    row_gap = 0.3
    for row_idx, color in enumerate(class_colors):
        center = row_idx * (row_height + row_gap)
        row_colors = [color if sig else mcolors.to_rgba(color, alpha=0.15) for sig in sorted_significant[row_idx]]
        for unit_idx, c in enumerate(row_colors):
            ax.add_patch(
                plt.Rectangle(
                    (unit_idx - 0.5, center - row_height / 2.0),
                    1.0,
                    row_height,
                    facecolor=c,
                    edgecolor="black" if sorted_significant[row_idx, unit_idx] else "none",
                    linewidth=0.8,
                )
            )
    row_positions = [i * (row_height + row_gap) for i in range(n_classes)]
    if unit_labels:
        ax.set_xticks(np.arange(n_units))
        ax.set_xticklabels(sorted_unit_names, rotation=90, fontsize=7)
    else:
        ax.set_xticks([])
    ax.set_yticks(row_positions)
    ax.set_yticklabels([c.replace("_", " ").title() for c in class_names], fontsize=9)
    ax.set_xlim(-0.5, n_units - 0.5)
    ax.set_ylim(-row_gap, (n_classes - 1) * (row_height + row_gap) + row_height + row_gap)
    ax.set_xlabel("Units" if unit_labels else f"Units (n = {n_units}, sorted by mean selectivity)")
    ax.set_ylabel("Classes")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    fig.suptitle(title)
    if show:
        plt.show()
    return save_figure(fig, filename, filepath)


def plot_group_influence_matrix(
    correlation_matrix,
    r2_matrix,
    mse_matrix,
    group_names,
    title,
    file_name,
    file_path,
    show=False,
):
    matrices = [
        ("Correlation", correlation_matrix),
        (r"$R^2$", r2_matrix),
        ("MSE", mse_matrix),
    ]

    fig, axes = plt.subplots(
        1,
        3,
        figsize=(17, 5),
        layout="constrained",
    )

    for ax, (metric_name, matrix) in zip(axes, matrices):
        im = ax.imshow(
            matrix,
            origin="upper",
            cmap="magma",
            vmin=0,
            vmax=1,
        )

        ax.set_title(metric_name)
        ax.set_xlabel("Conditioning source group")
        ax.set_ylabel("Predicted target group")
        ax.set_xticks(
            np.arange(len(group_names)),
            group_names,
            rotation=45,
            ha="right",
        )
        ax.set_yticks(np.arange(len(group_names)), group_names)

        for row_idx in range(matrix.shape[0]):
            for column_idx in range(matrix.shape[1]):
                value = matrix[row_idx, column_idx]
                label = "n/a" if np.isnan(value) else f"{value:.2f}"
                color = (
                    "white"
                    if not np.isnan(value) and value < 0.55
                    else "black"
                )

                ax.text(
                    column_idx,
                    row_idx,
                    label,
                    ha="center",
                    va="center",
                    color=color,
                )

        fig.colorbar(
            im,
            ax=ax,
            fraction=0.046,
            pad=0.04,
            label="Fraction of target units",
        )

    fig.suptitle(title)

    if show:
        plt.show()

    return save_figure(fig, file_name, file_path)


def plot_side_by_side_heatmaps(
    R_left,
    R_right,
    title_left="R_true",
    title_right="R_hat",
    title="Correlation Matrix Comparison",
    file_name="side_by_side_heatmaps",
    file_path="./plot/",
    vmin=-1.0,
    vmax=1.0,
    cmap="RdBu_r",
    show=False,
):
    """Plot two square matrices side by side as heatmaps.

    Intended for comparing R_true (ground-truth correlation) vs R_hat
    (model-estimated correlation) in the positive-control factor-analytic
    identifiability check (Section B). Uses project-standard styling.

    Parameters
    ----------
    R_left  : ndarray (D, D)  left heatmap matrix (e.g. R_true)
    R_right : ndarray (D, D)  right heatmap matrix (e.g. R_hat)
    title_left  : str   subtitle for the left panel
    title_right : str   subtitle for the right panel
    title   : str   figure suptitle
    file_name, file_path : str  passed to save_figure
    vmin, vmax : float  shared colour scale limits
    cmap : str  matplotlib colormap name
    show : bool  call plt.show() if True
    """
    set_pub_style()

    fig, axes = plt.subplots(
        1, 2,
        figsize=(10, 4.5),
        layout="constrained",
    )

    for ax, matrix, subtitle in zip(axes, [R_left, R_right], [title_left, title_right]):
        im = ax.imshow(
            matrix,
            origin="lower",
            aspect="equal",
            interpolation="nearest",
            cmap=cmap,
            vmin=vmin,
            vmax=vmax,
        )
        ax.set_title(subtitle, fontsize=10)
        ax.set_xlabel("Feature index")
        ax.set_ylabel("Feature index")
        n = matrix.shape[0]
        ax.set_xticks([0, n - 1])
        ax.set_yticks([0, n - 1])
        fig.colorbar(im, ax=ax, shrink=0.75, label="Correlation")

    fig.suptitle(title, fontweight="bold")

    if show:
        plt.show()

    return save_figure(fig, file_name, file_path)

def bin_averaged_unit_covariance(covariance_matrix, n_bins, n_units):
    """
    Collapse a (bin, unit)-ordered ``(K*N, K*N)`` covariance into an ``N x N``
    unit-by-unit matrix: for each pair of units, the same-bin covariance
    ``Cov[(b, i), (b, j)]`` averaged over all bins ``b``.
    """
    cov = np.asarray(covariance_matrix).reshape(n_bins, n_units, n_bins, n_units)
    return np.einsum("bibj->ij", cov) / n_bins


def plot_covariance_matrix_by_unit(
    mean_cov_lit_model,
    title,
    file_name,
    file_path,
    unit_names=None,
    unit_indices=None,
    vmax=None,
    linthresh=None,
    show=False,
    aggregate="mean",
    scale=None,
):
    """
    Unit-by-unit covariance.

    aggregate="mean" (default): one cell per unit pair, the same-bin covariance
        averaged over all time bins (an N x N matrix). This removes the
        bin-by-bin sampling noise and shows the cross-neuron block structure.
    aggregate=None: the full (unit, bin) x (unit, bin) matrix, one K x K block
        per unit pair (the previous behaviour).

    scale: "linear" or "symlog"; defaults to linear for the averaged matrix and
        symlog for the full one. When ``vmax`` is not given the colour range is
        set from the largest off-diagonal value, so the variances on the
        diagonal do not wash out the structure.
    """
    cov_model = mean_cov_lit_model.full_model.cov_model

    covariance_matrix = get_covariance_matrix(cov_model)
    covariance_matrix = covariance_matrix.detach().cpu().numpy()

    n_bins = cov_model.n_bins
    n_units = cov_model.n_units

    if unit_names is None:
        unit_names = np.arange(n_units)

    if unit_indices is None:
        unit_indices = np.arange(n_units)
    else:
        unit_indices = np.atleast_1d(unit_indices)

    unit_names = np.asarray(unit_names)[unit_indices]
    n_units_plot = len(unit_indices)

    if aggregate == "mean":
        covariance_matrix = bin_averaged_unit_covariance(covariance_matrix, n_bins, n_units)
        covariance_matrix = covariance_matrix[np.ix_(unit_indices, unit_indices)]
        block = 1
    elif aggregate is None:
        # Reorder the matrix from (bin, unit) to (unit, bin)
        covariance_matrix = covariance_matrix.reshape(n_bins, n_units, n_bins, n_units)
        covariance_matrix = covariance_matrix.transpose(1, 0, 3, 2)
        covariance_matrix = covariance_matrix.reshape(n_units * n_bins, n_units * n_bins)

        feature_indices = np.concatenate(
            [np.arange(unit_idx * n_bins, (unit_idx + 1) * n_bins) for unit_idx in unit_indices]
        )
        covariance_matrix = covariance_matrix[np.ix_(feature_indices, feature_indices)]
        block = n_bins
    else:
        raise ValueError(f"aggregate must be 'mean' or None, got {aggregate!r}")

    if scale is None:
        scale = "linear" if aggregate == "mean" else "symlog"

    if vmax is None:
        off_diag = covariance_matrix[~np.eye(len(covariance_matrix), dtype=bool)]
        vmax = np.nanmax(np.abs(off_diag)) if off_diag.size else np.nan
        if not np.isfinite(vmax) or vmax <= 0:
            vmax = np.nanmax(np.abs(covariance_matrix))

    if not np.isfinite(vmax) or vmax <= 0:
        vmax = 1.0

    if scale == "symlog":
        if linthresh is None:
            linthresh = max(vmax * 0.01, 1e-8)
        norm = mcolors.SymLogNorm(linthresh=linthresh, vmin=-vmax, vmax=vmax, base=10)
    else:
        norm = mcolors.Normalize(vmin=-vmax, vmax=vmax)

    if aggregate == "mean":
        fig_side = 6.0
        fs_tick, fs_label, fs_title = 9, 12, 13
        tick_step = max(1, int(np.ceil(n_units_plot / 20)))
    else:
        fig_side = max(5, n_units_plot * 0.25)
        fs_tick, fs_label, fs_title = 7, 10, 12
        tick_step = 1

    fig, ax = plt.subplots(figsize=(fig_side + 1.0, fig_side), layout="constrained")

    im = ax.imshow(
        covariance_matrix,
        origin="lower",
        aspect="equal",
        interpolation="nearest",
        cmap="RdBu_r",
        norm=norm,
    )

    if aggregate is None:
        for unit_idx in range(1, n_units_plot):
            line_pos = unit_idx * n_bins - 0.5
            ax.axvline(line_pos, color="black", linewidth=0.5, alpha=0.5)
            ax.axhline(line_pos, color="black", linewidth=0.5, alpha=0.5)

    unit_centers = np.arange(n_units_plot) * block + (block - 1) / 2
    shown = np.arange(0, n_units_plot, tick_step)

    ax.set(
        xticks=unit_centers[shown],
        xticklabels=unit_names[shown],
        yticks=unit_centers[shown],
        yticklabels=unit_names[shown],
    )
    ax.tick_params(axis="x", labelrotation=90, labelsize=fs_tick)
    ax.tick_params(axis="y", labelsize=fs_tick)
    ax.set_xlabel("Unit", fontsize=fs_label)
    ax.set_ylabel("Unit", fontsize=fs_label)

    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03)
    cbar_label = "Covariance, mean over bins" if aggregate == "mean" else "Covariance"
    if scale == "symlog":
        cbar_label += " (symlog scale)"
    cbar.set_label(cbar_label, fontsize=fs_label - 1)
    cbar.ax.tick_params(labelsize=fs_tick)

    fig.suptitle(title, fontsize=fs_title, fontweight="bold")

    if show:
        plt.show()

    return save_figure(fig, file_name, file_path, dpi=300 if aggregate == "mean" else 100)


def task_tuning_map(Y, x):
    """
    Tuning of every (unit, bin) to one task variable.

    Y : (T, N, K) activity, x : (T,) task variable (binary or continuous).
    Returns the (N, K) Pearson correlation across trials between x and the
    activity in that unit and bin (point-biserial for a binary variable).
    Cells with no variance across trials are NaN.
    """
    Y = np.asarray(Y, dtype=float)
    x = np.asarray(x, dtype=float).reshape(-1)
    xc = x - np.nanmean(x)
    Yc = Y - np.nanmean(Y, axis=0, keepdims=True)
    num = np.einsum("t,tnk->nk", xc, Yc)
    den = np.sqrt(np.sum(xc ** 2)) * np.sqrt(np.sum(Yc ** 2, axis=0))
    with np.errstate(divide="ignore", invalid="ignore"):
        r = num / den
    r[~np.isfinite(r)] = np.nan
    return r


def plot_task_tuning_maps(
    conditions: dict,
    task_vars,
    task_var_names,
    variables=("tslp", "rew"),
    bin_times=None,
    labels: Optional[dict] = None,
    variable_labels: Optional[dict] = None,
    title: Optional[str] = None,
    vmax: Optional[float] = None,
    save_path: Optional[str] = None,
    show: bool = False,
):
    """
    Unit x time-bin tuning maps, one group of panels per task variable.

    For each variable, every condition in ``conditions`` (label -> (T, N, K)
    array; the first one is the reference, normally the real data) gets an
    imshow of the per-(unit, bin) correlation between the variable and the
    activity across trials. Within a variable all panels share the unit order
    (sorted by the reference's mean tuning) and the colour scale, so the
    panels can be compared directly. The pattern correlation between each
    condition's map and the reference map is printed in the panel title.

    task_vars : (T, V) array, task_var_names : names of its columns.
    """
    set_pub_style()

    cond_names = list(conditions.keys())
    task_var_names = list(task_var_names)
    task_vars = np.asarray(task_vars, dtype=float)
    variables = [v for v in variables if v in task_var_names]
    if not variables:
        raise ValueError(f"None of the requested variables are in {task_var_names}")

    default_labels = {
        c: ("Real data" if c == "real" else f"Synthetic ({c})") for c in cond_names
    }
    labels = {**default_labels, **(labels or {})}
    default_var_labels = {"rew": "Reward (rew)", "tslp": "Time since last press (tslp)",
                          "choice": "Choice"}
    variable_labels = {**default_var_labels, **(variable_labels or {})}

    first = np.asarray(conditions[cond_names[0]])
    n_units, n_bins = first.shape[1], first.shape[2]
    if bin_times is None:
        bin_times = np.arange(n_bins)
    bin_times = np.asarray(bin_times, dtype=float)
    dt = np.median(np.diff(bin_times)) if n_bins > 1 else 1.0
    extent = [bin_times[0] - dt / 2, bin_times[-1] + dt / 2, -0.5, n_units - 0.5]

    n_cond, n_var = len(cond_names), len(variables)
    fs_tick, fs_label, fs_title, fs_group = 9.5, 11, 11, 12.5

    fig = plt.figure(figsize=(2.55 * n_cond * n_var + 0.9 * n_var, 4.3), layout="constrained")
    subfigs = np.atleast_1d(fig.subfigures(1, n_var, wspace=0.04))
    cmap = plt.get_cmap("RdBu_r").copy()
    cmap.set_bad("#E5E7EB")

    for sf, var in zip(subfigs, variables):
        x = task_vars[:, task_var_names.index(var)]
        maps = {c: task_tuning_map(conditions[c], x) for c in cond_names}

        ref = maps[cond_names[0]]
        order = np.argsort(np.nan_to_num(np.nanmean(ref, axis=1)))   # most negative at the bottom
        v = vmax
        if v is None:
            pooled = np.concatenate([np.abs(m[np.isfinite(m)]).ravel() for m in maps.values()])
            v = float(np.percentile(pooled, 99)) if pooled.size else 1.0
            v = max(v, 1e-3)

        axes = np.atleast_1d(sf.subplots(1, n_cond, sharey=True))
        for k, (ax, c) in enumerate(zip(axes, cond_names)):
            m = maps[c][order]
            im = ax.imshow(np.ma.masked_invalid(m), origin="lower", aspect="auto",
                           interpolation="nearest", cmap=cmap, vmin=-v, vmax=v, extent=extent)
            if bin_times[0] < 0 < bin_times[-1]:
                ax.axvline(0, color="black", lw=1.0, ls="--")
            panel_title = labels[c]
            if k > 0:
                ok = np.isfinite(ref) & np.isfinite(maps[c])
                if ok.sum() > 2 and np.std(ref[ok]) > 0 and np.std(maps[c][ok]) > 0:
                    sim = np.corrcoef(ref[ok], maps[c][ok])[0, 1]
                    panel_title += f"\nmap similarity r = {sim:.2f}"
            elif n_cond > 1:
                panel_title += "\n"
            ax.set_title(panel_title, fontsize=fs_title)
            ax.set_xlabel("Time from press (s)", fontsize=fs_label)
            ax.tick_params(labelsize=fs_tick)
            ax.set_yticks([0, n_units - 1])
            ax.set_yticklabels(["1", str(n_units)])
            if k == 0:
                ax.set_ylabel("Units (sorted by real-data tuning)" if cond_names[0] == "real"
                              else "Units (sorted)", fontsize=fs_label)
            for sp in ax.spines.values():
                sp.set_linewidth(0.8)

        cbar = sf.colorbar(im, ax=axes, shrink=0.85, pad=0.02, aspect=28)
        cbar.set_label("correlation with variable", fontsize=fs_label - 1)
        cbar.ax.tick_params(labelsize=fs_tick - 0.5)
        sf.suptitle(variable_labels.get(var, var), fontsize=fs_group, fontweight="bold")

    if title:
        fig.suptitle(title, fontsize=fs_group + 0.5, fontweight="bold")

    if save_path:
        dir_name = os.path.dirname(save_path)
        if dir_name:
            os.makedirs(dir_name, exist_ok=True)
        fig.savefig(save_path, bbox_inches="tight", dpi=300)
    if show:
        plt.show()
    else:
        plt.close(fig)
    return fig


# ======================================================================================================================
# Multi-session real-data analysis (mean-cov-model-real-analysis.ipynb)
# ======================================================================================================================
_SESSION_WHITE_RED = LinearSegmentedColormap.from_list("white_to_shap_red", ["white", "#FFB3C7", "#FF0051"])
_SESSION_BLUE_RED = LinearSegmentedColormap.from_list("blue_to_red", ["#008BFB", "#FFFFFF", "#FF0051"])

SESSION_MAP_KINDS = {
    "abs_shap": {"cmap": _SESSION_WHITE_RED, "center": False, "cbar": "Mean |SHAP|\n(null-standardized)", "bottom": "Mean\n|SHAP|"},
    "pearson": {"cmap": _SESSION_BLUE_RED, "center": True, "cbar": "Pearson r", "bottom": "Mean r"},
}
SESSION_MAP_SUBTITLE = "Rows: sessions (mean over units). Bottom: mean and 95% CI across sessions"


def order_sessions(labels):
    """Tony sessions first, then Gin, each by date. Returns (ordered labels, short row labels, [[group, size], ...])."""
    import re
    from datetime import datetime

    pattern = re.compile(r"^(?P<monkey>[A-Za-z]+)_(?P<date>\d{2}[A-Za-z]{3}\d{2})_block(?P<block>\d+)$")
    rows = []
    for label in labels:
        m = pattern.match(label)
        if m is None:
            rows.append((2, datetime.max, 0, label, label, "Other"))
            continue
        rows.append((0 if m["monkey"] == "Tony" else 1, datetime.strptime(m["date"], "%d%b%y"), int(m["block"]), label,
                     m["date"] + (f" b{m['block']}" if int(m["block"]) != 1 else ""), m["monkey"]))
    rows.sort(key=lambda r: r[:3])
    groups = []
    for r in rows:
        if not groups or groups[-1][0] != r[5]:
            groups.append([r[5], 0])
        groups[-1][1] += 1
    return [r[3] for r in rows], [r[4] for r in rows], groups


def _session_interval(values):
    """Mean over sessions and the half width of the 95% interval across sessions (t distribution). values: sessions x bins."""
    from scipy import stats as _stats

    n = values.shape[0]
    mean = np.nanmean(values, axis=0)
    if n < 2:
        return mean, np.zeros_like(mean)
    sem = np.nanstd(values, axis=0, ddof=1) / np.sqrt(n)
    return mean, _stats.t.ppf(0.975, n - 1) * sem


def _draw_session_map(fig, cell, session_series, session_abs_series, kind, title, bin_times, show_labels=True):
    """One variable over all sessions: sessions x time map (mean over the units of a session), the time mean of every session on
    the left and the mean over sessions with its 95% interval at the bottom (the layout of plot_shap, sessions in place of units).
    session_series: {session label: (bins,)}; session_abs_series: same for the absolute Pearson r (used for kind 'pearson')."""
    spec = SESSION_MAP_KINDS[kind]
    labels, short, groups = order_sessions(list(session_series))
    matrix = np.stack([np.asarray(session_series[l], dtype=float) for l in labels])
    n_sessions = matrix.shape[0]
    dt = float(np.median(np.diff(bin_times)))
    extent = [bin_times[0] - dt / 2, bin_times[-1] + dt / 2, n_sessions - 0.5, -0.5]

    inner = cell.subgridspec(2, 3, width_ratios=[0.28, 1, 0.05], height_ratios=[1, 0.3], wspace=0.05, hspace=0.05)
    ax_main = fig.add_subplot(inner[0, 1])
    ax_left = fig.add_subplot(inner[0, 0], sharey=ax_main)
    ax_cbar = fig.add_subplot(inner[0, 2])
    ax_bottom = fig.add_subplot(inner[1, 1], sharex=ax_main)
    for corner in (inner[1, 0], inner[1, 2]):
        fig.add_subplot(corner).axis("off")

    if spec["center"]:
        limit = max(float(np.nanpercentile(np.abs(matrix), 99)), np.finfo(float).eps)
        vmin, vmax = -limit, limit
    else:
        vmin, vmax = 0.0, max(float(np.nanpercentile(matrix, 99)), np.finfo(float).eps)
    im = ax_main.imshow(matrix, aspect="auto", origin="upper", interpolation="nearest", cmap=spec["cmap"],
                        vmin=vmin, vmax=vmax, extent=extent)
    ax_main.set_title(title, y=1.02)
    ax_main.tick_params(axis="both", labelbottom=False, left=False, labelleft=False, bottom=False)
    ax_main.spines[["top", "right"]].set_visible(False)

    rows_idx = np.arange(n_sessions)
    time_mean = np.nanmean(matrix, axis=1)
    ax_left.axvline(0, color="black", linewidth=0.8, zorder=0)
    ax_left.hlines(rows_idx, 0, time_mean, color="black", linewidth=1.0, zorder=1)
    ax_left.scatter(time_mean, rows_idx, color="black", s=9, zorder=2)
    reach = max(float(np.nanmax(np.abs(time_mean))), np.finfo(float).eps) * 1.1
    ax_left.set_xlim(-reach if spec["center"] else 0, reach)
    ax_left.set_xlabel("Time mean", fontsize=7)
    ax_left.tick_params(axis="x", labelsize=6)
    ax_left.spines[["top", "right"]].set_visible(False)
    if show_labels:
        ax_left.set_yticks(rows_idx, short, fontsize=5.5)
        start = 0
        for name, size in groups:
            ax_left.annotate(name, xy=(-0.95, start + (size - 1) / 2), xycoords=("axes fraction", "data"), rotation=90,
                             ha="center", va="center", fontsize=8, annotation_clip=False)
            start += size
    else:
        ax_left.tick_params(axis="y", left=False, labelleft=False)
    edge = 0
    for _, size in groups[:-1]:
        edge += size
        for axis in (ax_main, ax_left):
            axis.axhline(edge - 0.5, color="black", linewidth=0.6, linestyle=(0, (4, 3)))

    mean, half = _session_interval(matrix)
    ax_bottom.axvline(0, color="grey", linewidth=0.7, linestyle="--", zorder=0)
    ax_main.axvline(0, color="grey", linewidth=0.7, linestyle="--")
    if spec["center"]:
        ax_bottom.axhline(0, color="black", linewidth=0.7, zorder=0)
    ax_bottom.fill_between(bin_times, mean - half, mean + half, color="0.55", alpha=0.35, linewidth=0)
    ax_bottom.plot(bin_times, mean, color="black", linewidth=1.5)
    if spec["center"] and session_abs_series is not None:
        strength = np.nanmean(np.stack([np.asarray(session_abs_series[l], dtype=float) for l in labels]), axis=0)
        ax_bottom.plot(bin_times, strength, color="0.4", linewidth=1.0, linestyle="--")
    ax_bottom.set_xlabel("Time from press (s)", fontsize=8)
    ax_bottom.set_ylabel(spec["bottom"], fontsize=7)
    ax_bottom.tick_params(axis="both", labelsize=6)
    ax_bottom.spines[["top", "right"]].set_visible(False)

    cbar = fig.colorbar(im, cax=ax_cbar)
    cbar.set_label(spec["cbar"], fontsize=7)
    cbar.ax.tick_params(labelsize=6)


def plot_shap_sessions(
    session_series,
    bin_times,
    kind,
    title,
    file_name,
    file_path,
    session_abs_series=None,
    figsize=(5.6, 6.2),
    show=False,
):
    """All sessions for one variable. kind: 'abs_shap' (white-red map of the mean |SHAP|) or 'pearson' (blue-red map of r)."""
    fig = plt.figure(figsize=figsize, layout="constrained")
    _draw_session_map(fig, fig.add_gridspec(1, 1)[0, 0], session_series, session_abs_series, kind, title, bin_times)
    subtitle = SESSION_MAP_SUBTITLE + ("; dashed: mean absolute r" if kind == "pearson" else "")
    fig.suptitle(subtitle, fontsize=7, color="0.35")
    if show:
        plt.show()
    return save_figure(fig, file_name, file_path)


def plot_shap_sessions_composite(
    series_by_variable,
    abs_series_by_variable,
    bin_times,
    kind,
    titles,
    file_name,
    file_path,
    figsize=(13.5, 10.5),
    show=False,
):
    """Six variables (2 x 3) over all sessions. series_by_variable / titles: dicts keyed by variable, in plotting order."""
    fig = plt.figure(figsize=figsize, layout="constrained")
    grid = fig.add_gridspec(2, 3, wspace=0.12, hspace=0.08)
    for i, variable in enumerate(series_by_variable):
        abs_series = None if abs_series_by_variable is None else abs_series_by_variable[variable]
        _draw_session_map(fig, grid[i // 3, i % 3], series_by_variable[variable], abs_series, kind, titles[variable],
                          bin_times, show_labels=(i % 3 == 0))
    subtitle = SESSION_MAP_SUBTITLE + ("; dashed: mean absolute r" if kind == "pearson" else "")
    fig.suptitle(subtitle, fontsize=8, color="0.35")
    if show:
        plt.show()
    return save_figure(fig, file_name, file_path)


def plot_variable_selectivity_ranked(
    variable_selectivity,
    significant,
    color,
    title,
    filename,
    filepath,
    knee=None,
    min_effect=None,
    show=False,
):
    """Ranked null-standardized selectivity (weakest to strongest unit): faint before the first significant unit, solid after.
    With `knee` (see find_knee) the two fitted lines and the knee are drawn; `min_effect` is drawn as a dotted line. With
    several thresholds (`min_effect` a dict {monkey: threshold}) every significant unit is a tick on the faint curve, and each line is named."""
    effect = np.asarray(variable_selectivity, dtype=float)
    significant = np.asarray(significant, dtype=bool)
    order = np.argsort(effect)
    y, sig = effect[order], significant[order]
    x = np.arange(1, len(y) + 1)
    split = int(np.argmax(sig)) if sig.any() else len(sig) - 1
    fig, ax = plt.subplots(1, 1, figsize=(4.4, 4), layout="constrained")
    if isinstance(min_effect, dict):
        ax.plot(x, y, color=color, linewidth=2.5, alpha=0.3)
        ax.scatter(x[sig], y[sig], color=color, marker="|", s=70, linewidths=0.5)
        for name, value in min_effect.items():
            if np.isfinite(value):
                ax.axhline(value, color="grey", linewidth=0.8, linestyle=":")
                ax.annotate(f"{name} {value:.2f}", (0.01, value), xycoords=("axes fraction", "data"), textcoords="offset points",
                            xytext=(0, 1.5), fontsize=7, color="dimgrey")
    else:
        ax.plot(x[: split + 1], y[: split + 1], color=color, linewidth=2.5, alpha=0.3)
        ax.plot(x[split:], y[split:], color=color, linewidth=2.5, alpha=1.0)
    if min_effect is not None and not isinstance(min_effect, dict):
        ax.axhline(min_effect, color="grey", linewidth=0.8, linestyle=":")
    if knee is not None:
        k = knee["rank"]
        ax.plot(x[:k], np.polyval(knee["left"], x[:k]), color="k", linewidth=1, linestyle="--")
        ax.plot(x[k - 1:], np.polyval(knee["right"], x[k - 1:]), color="k", linewidth=1, linestyle="--")
        ax.plot([knee["rank"]], [knee["effect"]], marker="o", color="k", markersize=5)
        ax.annotate(f"knee: unit {knee['rank']}", (knee["rank"], knee["effect"]), textcoords="offset points",
                    xytext=(6, -12), fontsize=7)
    ax.set_xlabel("Units")
    ax.set_ylabel("Effect size")
    ax.set_xlim(1, len(y))
    ax.spines[["top", "right"]].set_visible(False)
    fig.suptitle(title)
    if show:
        plt.show()
    return save_figure(fig, filename, filepath)


def plot_variable_selectivity_effects(
    variable_selectivity,
    significant,
    color,
    title,
    filename,
    filepath,
    min_effect=None,
    knee_effect=None,
    bins=20,
    show=False,
):
    """Histogram of the null-standardized effect size of every unit for one variable, with the minimum effect (dotted) and the
    effect size at the knee (dashed); used to choose the thresholds of a session."""
    effect = np.asarray(variable_selectivity, dtype=float)
    fig, ax = plt.subplots(1, 1, figsize=(4, 3.4), layout="constrained")
    ax.hist(effect[np.isfinite(effect)], bins=bins, color=color, alpha=0.8)
    if min_effect is not None:
        ax.axvline(min_effect, color="k", linestyle=":", linewidth=1.2)
    if knee_effect is not None:
        ax.axvline(knee_effect, color="tab:orange", linestyle="--", linewidth=1.2)
    ax.set_xlabel("Effect size")
    ax.set_ylabel("Units")
    ax.set_title(f"{int(np.sum(significant))} of {len(effect)} units significant", fontsize=9)
    ax.spines[["top", "right"]].set_visible(False)
    fig.suptitle(title)
    if show:
        plt.show()
    return save_figure(fig, filename, filepath)


ACCURACY_LABELS = {
    "ratio": "r mean model / r baseline",
    "relative": "(r mean model − r baseline) / |r baseline|",
    "difference": "r mean model − r baseline",
    "effect_size": "Improvement over baseline\n(correlation, mean / SD over trials)",
    "z_score": "Improvement over baseline\n(z-score = mean / SD × √trials)",
}
_SHAP_SUM_LABEL = "Summed standardized SHAP\n(effect size, 10 variables)"
_TRIALS_CMAP = mcolors.LinearSegmentedColormap.from_list("trials", ["#9DC6F0", "#3E86CF", "#0B2F66"])


def _accuracy_shap_dots(ax, units, measure, max_trials, scale=70):
    """One dot per unit: area and shade = trials of its session, circle = Tony, diamond = Gin, hollow = "none" unit."""
    norm = mcolors.Normalize(0, max_trials)
    for (monkey, none), g in units.groupby(["monkey", "none"]):
        colors = _TRIALS_CMAP(norm(g.n_trials.to_numpy(float)))
        ax.scatter(g[measure], g.shap_sum, s=scale * g.n_trials.to_numpy(float) / max_trials, marker=MONKEY_MARKER[monkey],
                   facecolors="none" if none else colors, edgecolors=colors if none else "white",
                   linewidths=0.9 if none else 0.4, alpha=0.85)
    ax.spines[["top", "right"]].set_visible(False)


def _clip_to_percentiles(ax, x, low=1, high=99):
    """x-limits at the given percentiles when single units lie far outside them; the number left out is written on the axis."""
    lo, hi = np.nanpercentile(x, [low, high])
    pad = 0.08 * (hi - lo)
    if np.nanmin(x) < lo - (hi - lo) or np.nanmax(x) > hi + (hi - lo):
        ax.set_xlim(lo - pad, hi + pad)
        n_out = int(np.sum((x < lo - pad) | (x > hi + pad)))
        ax.text(0.99, 0.01, f"{n_out} units outside", transform=ax.transAxes, ha="right", va="bottom", fontsize=7, color="grey")


def plot_accuracy_vs_shap(units, measure, title, filename, filepath, max_trials=900, show=False):
    """Units of one or more sessions: improvement of the mean model over the baseline (x, a column of
    paper_data.unit_accuracy_and_shap) against the summed null-standardized SHAP effect size (y)."""
    from scipy.stats import spearmanr
    from src.paper_data import accuracy_shap_stats

    fig, ax = plt.subplots(figsize=(6.6, 4.8), layout="constrained")
    _accuracy_shap_dots(ax, units, measure, max_trials)
    _clip_to_percentiles(ax, units[measure].to_numpy())
    x = np.array(ax.get_xlim())
    inside = units[measure].between(*x)
    ax.plot(x, np.polyval(np.polyfit(units[measure][inside], units.shap_sum[inside], 1), x), color="#444444", lw=1.2, ls="--")
    ax.set_xlim(x)
    ax.set_ylim(0, 1.16 * units.shap_sum.max())                    # headroom for the text
    ax.set_xlabel(ACCURACY_LABELS[measure])
    ax.set_ylabel(_SHAP_SUM_LABEL)

    n_none, n_sessions = int(units.none.sum()), units.session.nunique()
    if n_sessions == 1:
        rho, p = spearmanr(units[measure], units.shap_sum)
        text = f"Spearman ρ = {rho:.2f}, " + ("P < 0.001" if p < 0.001 else f"P = {p:.2g}")
        title = f"{title}: {int(units.n_trials.iloc[0])} trials, {len(units)} units, {n_none} none"
    else:
        s = accuracy_shap_stats(units, measure)
        text = (f"Spearman ρ = {s['rho']:.2f} (all units)\nwithin a session: median ρ = {s['within_rho']:.2f}, "
                f"positive in {s['n_positive']}/{s['n_sessions']}")
        title = f"{title}: {n_sessions} sessions, {len(units)} units, {n_none} none"
    ax.text(0.02, 0.98, text, transform=ax.transAxes, ha="left", va="top", fontsize=8.5)
    fig.suptitle(title, fontsize=11)

    color = lambda n: _TRIALS_CMAP(n / max_trials)
    dot = lambda **k: plt.Line2D([], [], ls="", **k)
    trials = [dot(marker="o", color=color(n), markeredgecolor="white", markeredgewidth=0.4, ms=np.sqrt(70 * n / max_trials),
                  label=f"{n} trials") for n in (100, 300, 600, 900) if n <= max_trials and n_sessions > 1]
    kinds = [dot(marker="o", color=color(500), ms=6, label="Selective unit"),
             dot(marker="o", markerfacecolor="none", markeredgecolor=color(500), ms=6, label="None unit")]
    monkeys = [dot(marker=MONKEY_MARKER[m], color="#777777", ms=6, label=m) for m in ("Tony", "Gin") if m in set(units.monkey)]
    fig.legend(handles=trials + kinds + monkeys, loc="outside right center", frameon=False, fontsize=8.5)
    if show:
        plt.show()
    return save_figure(fig, filename, filepath, dpi=200)


def plot_accuracy_measures_vs_shap(units, title, filename, filepath, max_trials=900, show=False):
    """The same units for every way of comparing the mean model with the baseline (paper_data.ACCURACY_MEASURES)."""
    from src.paper_data import ACCURACY_MEASURES, accuracy_shap_stats

    names = {"ratio": "Ratio", "relative": "Relative difference", "difference": "Difference", "effect_size": "Effect size",
             "z_score": "z-score (contains √trials)"}
    fig, axes = plt.subplots(1, len(ACCURACY_MEASURES), figsize=(3.1 * len(ACCURACY_MEASURES), 3.7), sharey=True, layout="constrained")
    for ax, measure in zip(axes, ACCURACY_MEASURES):
        _accuracy_shap_dots(ax, units, measure, max_trials, scale=35)
        _clip_to_percentiles(ax, units[measure].to_numpy())
        s = accuracy_shap_stats(units, measure)
        ax.set_title(f"{names[measure]}\nρ = {s['rho']:.2f}, within session {s['within_rho']:.2f}", fontsize=10)
        ax.set_xlabel(ACCURACY_LABELS[measure], fontsize=8.5)
    axes[0].set_ylim(0, None)
    axes[0].set_ylabel(_SHAP_SUM_LABEL)
    fig.suptitle(f"{title}: which comparison with the baseline follows SHAP best (larger and darker = more trials, hollow = none)",
                 fontsize=11)
    if show:
        plt.show()
    return save_figure(fig, filename, filepath, dpi=200)


def plot_none_vs_trials(units, title, filename, filepath, measure="effect_size", show=False):
    """One dot per session: share of "none" units against the number of trials and against the session's median
    improvement over the baseline. Dot area = number of units."""
    from scipy.stats import spearmanr

    s = units.groupby(["session", "monkey"], as_index=False).agg(
        n_trials=("n_trials", "first"), none=("none", "mean"), n_units=("none", "size"), accuracy=(measure, "median"))
    s = s.sort_values("monkey", ascending=False)                         # Tony before Gin
    fig, axes = plt.subplots(1, 2, figsize=(9.6, 4.1), sharey=True, layout="constrained")
    labels = ("Trials in the session", f"Session median: {ACCURACY_LABELS[measure].replace('Improvement', 'improvement')}")
    for ax, column, label in zip(axes, ("n_trials", "accuracy"), labels):
        lines = []
        groups = [("All", s)] + list(s.groupby("monkey", sort=False)) if s.monkey.nunique() > 1 else [(s.monkey.iloc[0], s)]
        for name, g in groups:
            rho, p = spearmanr(g[column], g.none)
            lines.append(f"{name}: ρ = {rho:.2f}, " + ("P < 0.001" if p < 0.001 else f"P = {p:.2g}"))
        for monkey, g in s.groupby("monkey", sort=False):
            ax.scatter(g[column], 100 * g.none, s=2.2 * g.n_units, marker=MONKEY_MARKER[monkey], color=MONKEY[monkey],
                       edgecolors="white", linewidths=0.6, label=f"{monkey} ({len(g)} sessions)")
        ax.text(0.98, 0.98, "\n".join(lines), transform=ax.transAxes, ha="right", va="top", fontsize=8.5)
        ax.set_xlabel(label)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_xlim(0, None)
    axes[0].set_ylim(-4, 128)                                            # headroom for the text above 100%
    axes[0].set_yticks(range(0, 101, 20))
    axes[0].set_ylabel("None units (% of the session's units)")
    fig.legend(*axes[0].get_legend_handles_labels(), loc="outside right center", frameon=False, fontsize=8.5,
               title="dot area = units", title_fontsize=8)
    fig.suptitle(f"{title}: none units against the number of trials (left) and the fit of the mean model (right)", fontsize=11)
    if show:
        plt.show()
    return save_figure(fig, filename, filepath, dpi=200)


# ===== paper figures =====
import matplotlib as mpl

MM = 1 / 25.4
MONKEY = {"Tony": "#009E73", "Gin": "#CC79A7"}
MONKEY_MARKER = {"Tony": "o", "Gin": "D"}
RECORDED = "#D55E00"
MODEL = {"baseline": "#C9C9C9", "mean": "#56B4E9", "mean_cov": "#1F1F1F"}
SPLIT = {"train": "#9A5BC2", "valid": "#009E73"}
CLASS = {
    "movement": "#8C8C8C",
    "reward_prediction": "#0072B2",
    "reward_outcome": "#E69F00",
    "action_planning": "#B8A40C",
}

PAPER_STYLE = {
    "font.family": "sans-serif", "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
    "font.size": 6, "axes.titlesize": 6, "axes.labelsize": 6, "xtick.labelsize": 5.5, "ytick.labelsize": 5.5,
    "legend.fontsize": 5.5, "axes.linewidth": 0.5, "xtick.major.width": 0.5, "ytick.major.width": 0.5,
    "xtick.major.size": 2, "ytick.major.size": 2, "xtick.major.pad": 1.5, "ytick.major.pad": 1.5,
    "axes.spines.top": False, "axes.spines.right": False, "axes.labelpad": 2, "lines.linewidth": 0.8,
    "legend.frameon": False, "legend.handlelength": 1.2, "legend.borderaxespad": 0.2, "pdf.fonttype": 42,
    "savefig.dpi": 600,
}


def set_paper_style() -> None:
    mpl.rcParams.update(PAPER_STYLE)


def mix(colour, amount: float) -> tuple:
    """Blend a colour towards white (amount 1 keeps the colour, 0 gives white)."""
    c = np.array(mpl.colors.to_rgb(colour))
    return tuple(1 - amount * (1 - c))


def panel_letter(ax, letter: str, dx: float = -0.18) -> None:
    ax.text(dx, 1.0, letter, transform=ax.transAxes, fontsize=8, fontweight="bold", va="bottom", ha="right")


def outside_note(fraction: float, what: str = "points") -> str:
    """"x% of points outside the axis"; empty when nothing is outside, "<0.1%" when a share rounds to 0.0."""
    if fraction <= 0:
        return ""
    pct = fraction * 100
    return f"{'<0.1' if pct < 0.05 else f'{pct:.1f}'}% of {what} outside the axis"


def new_figure(width_mm: float, height_mm: float):
    return plt.figure(figsize=(width_mm * MM, height_mm * MM))


def save_paper_figure(fig, name: str, out_dir="plot/paper") -> list[Path]:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = [out_dir / f"{name}.pdf", out_dir / f"{name}.png"]
    for p in paths:
        fig.savefig(p, dpi=600)
    return paths


# ----- paper panels (ports of the approved prototype panels; each draws only into the axes it is given) -----
from matplotlib.lines import Line2D
from scipy.cluster.hierarchy import leaves_list, linkage
from scipy.spatial.distance import squareform


def style_b(ax) -> None:
    """Offset axes: left and bottom spines 3 pt outward."""
    for sp in ("left", "bottom"):
        ax.spines[sp].set_position(("outward", 3))


def _unit_size(n_units: int) -> float:
    return 4 + 0.35 * n_units


def _session_dot(ax, x, y, monkey: str, n_units: int, z: int = 2) -> None:
    ax.scatter(x, y, s=_unit_size(n_units), marker=MONKEY_MARKER[monkey], color=MONKEY[monkey], lw=0.3,
               edgecolor="white", zorder=z)


def _monkey_handles(monkeys, n_units) -> list:
    h = [Line2D([], [], ls="", marker=MONKEY_MARKER[k], color=MONKEY[k], ms=3.5, label=k)
         for k in dict.fromkeys(monkeys)]
    h += [Line2D([], [], ls="", marker="o", color="lightgrey", ms=np.sqrt(_unit_size(n)), label=f"{n} units")
          for n in sorted({min(n_units), max(n_units)})]
    return h


def _nice_step(span: float, max_bins: float, ladder: tuple, mantissas: tuple) -> float:
    """First `ladder` value with span / value <= max_bins; beyond the ladder, mantissas x 10^k, so one always exists."""
    for w in ladder:
        if span / w <= max_bins:
            return w
    for k in range(60):
        for m in mantissas:
            w = m * 10.0 ** k
            if w > ladder[-1] and span / w <= max_bins:
                return w
    return span / max_bins


def panel_unit_scatter(ax, train: tuple, valid: tuple, label_x: str, label_y: str, colour_x: str, colour_y: str,
                       title: str, clip_percentile: float | None, delta_label: str,
                       better_y: str = "mean + shared better", better_x: str = "task mean better") -> dict:
    """Per-unit metric of model y against model x with a diagonal histogram of y - x in the top-right corner.

    `train` and `valid` are (x, y, improved). clip_percentile None: no clipping; p: the lower axis limit is the p-th
    percentile of all train and validation x and y values. Returns the fraction of points outside the axis and the
    number plotted, plus the histogram bin counts per split."""
    sets = {"train": tuple(np.asarray(a) for a in train), "valid": tuple(np.asarray(a) for a in valid)}
    sets = {k: (x, y, imp.astype(bool)) for k, (x, y, imp) in sets.items()}
    names = {"train": "Train", "valid": "Validation"}
    every = np.concatenate([np.r_[x, y] for x, y, _ in sets.values()])
    lo = (every.min() if clip_percentile is None else np.percentile(every, clip_percentile)) - 0.02
    hi = every.max() + 0.02
    inside = {k: (x >= lo) & (y >= lo) for k, (x, y, _) in sets.items()}
    gains = {k: (y - x)[inside[k]] for k, (x, y, _) in sets.items()}   # histograms show exactly the units drawn
    n_all = sum(len(v[0]) for v in sets.values())
    n_plotted = int(sum(m.sum() for m in inside.values()))
    dot_size = 7 if n_all <= 300 else 3
    # diagonal frame: u = (y - x)/sqrt2 across the identity line, v = (x + y)/sqrt2 along it
    r2 = np.sqrt(2)
    to_xy = lambda u, v: ((v - u) / r2, (v + u) / r2)
    g_all = np.concatenate(list(gains.values()))
    g_lo, g_hi = min(g_all.min(), -0.02), g_all.max()
    v_data = max(((x + y)[inside[k]]).max() for k, (x, y, _) in sets.items() if inside[k].any()) / r2
    for _ in range(4):                                  # raise the upper limit until the histogram fits in the corner
        span = hi - lo
        k_scale = 0.28 * span / ((g_hi - g_lo) / r2)
        bar_h = 0.10 * span * r2
        v_base = v_data + 0.055 * span * r2
        hi = max(hi, (v_base + bar_h + k_scale * max(g_hi, -g_lo) / r2) / r2 + 0.02 * span)
    span = hi - lo
    ax.fill([lo, hi, lo], [lo, hi, hi], color=mix(colour_y, 0.07), lw=0, zorder=0)
    ax.fill([lo, hi, hi], [lo, hi, lo], color=mix(colour_x, 0.14), lw=0, zorder=0)
    ax.plot([lo, hi], [lo, hi], color="grey", lw=0.5, ls=(0, (2, 2)), zorder=1)
    for z, split in enumerate(("train", "valid")):
        x, y, imp = sets[split]
        c = SPLIT[split]
        ins = inside[split]
        ax.scatter(x[imp & ins], y[imp & ins], s=dot_size, color=c, lw=0, alpha=0.35 if split == "train" else 0.5,
                   zorder=2 + z, label=f"{names[split]} ({imp.sum()})")
        if (~imp).any():
            ax.scatter(x[~imp & ins], y[~imp & ins], s=dot_size, facecolor="none",
                       edgecolor=mpl.colors.to_rgba(c, 0.6), lw=0.5, zorder=2 + z,
                       label=f"{names[split]} n.s. ({(~imp).sum()})")
    # histograms of the per-unit gain on the identity line; 0 lies on the line, bars point to the corner
    width = _nice_step(g_hi - g_lo, 22, (0.01, 0.02, 0.025, 0.05, 0.1, 0.2, 0.5, 1.0, 2.0), (1, 2, 5))
    edges = np.arange(np.floor(g_lo / width) * width, g_hi + width, width)
    counts = {k: np.histogram(g, edges)[0] for k, g in gains.items()}
    top = max(c.max() for c in counts.values())
    # the farthest bar tip just meets the axes edge (v + |u| = sqrt2 * hi)
    reach = max(bar_h * c / top + k_scale * max(abs(a), abs(b)) / r2
                for cs in counts.values() for a, b, c in zip(edges[:-1], edges[1:], cs) if c)
    v_base = r2 * hi - reach - 0.012 * span * r2
    for split in ("train", "valid"):
        h = bar_h * counts[split] / top
        if split == "train":
            for a, b, hh in zip(edges[:-1], edges[1:], h):
                if hh:
                    px, py = to_xy(k_scale * np.array([a, b, b, a]) / r2,
                                   np.array([v_base, v_base, v_base + hh, v_base + hh]))
                    ax.fill(px, py, color=SPLIT[split], alpha=0.35, lw=0.2, edgecolor="white", zorder=4)
        else:                                           # step outline of the validation histogram
            su = np.repeat(edges, 2)[1:-1]
            sv = v_base + np.repeat(h, 2)
            su = np.r_[edges[0], su, edges[-1]]
            sv = np.r_[v_base, sv, v_base]
            px, py = to_xy(k_scale * su / r2, sv)
            ax.plot(px, py, color=SPLIT["valid"], lw=0.8, alpha=0.7, zorder=5, solid_joinstyle="miter")
        if len(gains[split]):
            m = np.median(gains[split])
            mx, my = to_xy(np.array([k_scale * m] * 2) / r2, np.array([v_base, v_base + bar_h * 1.1]))
            ax.plot(mx, my, color=SPLIT[split] if split == "train" else "black", lw=0.6, ls=(0, (1.5, 1)), zorder=6)
    bx, by = to_xy(k_scale * np.array([edges[0], edges[-1]]) / r2, np.array([v_base, v_base]))
    ax.plot(bx, by, color="black", lw=0.5, zorder=6, solid_capstyle="butt")
    step = _nice_step(g_hi - g_lo, 3.5, (0.1, 0.2, 0.3, 0.5, 1.0), (1, 2, 3, 5))
    for t in np.arange(np.ceil(edges[0] / step) * step, edges[-1] + 1e-9, step):
        tx, ty = to_xy(np.array([k_scale * t] * 2) / r2, np.array([v_base, v_base - 0.015 * span * r2]))
        ax.plot(tx, ty, color="black", lw=0.5, zorder=6)
        lx, ly = to_xy(k_scale * t / r2, v_base - 0.045 * span * r2)
        ax.text(lx, ly, f"{t + 0:g}".replace("-", "−"), rotation=-45, ha="center", va="center", fontsize=4.2, zorder=6)
    lx, ly = to_xy(k_scale * edges[0] / r2 - 0.07 * span, v_base - 0.02 * span * r2)   # at the lower-right end
    ax.text(lx, ly, delta_label, rotation=-45, ha="center", va="center", fontsize=5, zorder=6)
    nx, ny = to_xy(k_scale * edges[0] / r2 - 0.07 * span, v_base - 0.075 * span * r2)
    ax.text(nx, ny, "dotted: median", rotation=-45, ha="center", va="center", fontsize=4.2, color="#555555", zorder=6)
    # which model is better on each side of the identity line (text colours: model colours, darkened for legibility)
    ax.text(0.02, 0.975, better_y, transform=ax.transAxes, ha="left", va="top", fontsize=4.6,
            color=mix(colour_y, 0.75))
    ax.text(0.97, 0.03, better_x, transform=ax.transAxes, ha="right", va="bottom", fontsize=5,
            color=tuple(0.7 * np.array(mpl.colors.to_rgb(colour_x))))
    ax.set_xlim(lo, hi)
    ax.set_ylim(lo, hi)
    ax.set_aspect("equal")
    ax.set_xlabel(label_x)
    ax.set_ylabel(label_y)
    handles, _ = ax.get_legend_handles_labels()
    ax.legend(handles=handles, loc="upper left", bbox_to_anchor=(0.0, 0.93), handletextpad=0.3,
              title="Improved (FDR < 0.05)", title_fontsize=4.8, alignment="left", labelspacing=0.25, fontsize=4.8,
              handlelength=1.2)
    outside = float(1 - n_plotted / n_all)
    note = outside_note(outside)
    ax.set_title(title + (f"\n{note}" if note else ""), loc="left", linespacing=1.1, fontsize=5.5, color="grey")
    return {"outside": outside, "n_plotted": n_plotted, "hist_counts": counts}


def panel_session_paired(ax, values: dict, labels: dict, monkeys: list, n_units: list, ylabel: str) -> float:
    """Style A: one dot per session and condition, lines pairing a session's conditions, median bars. A Wilcoxon
    signed-rank bracket joins the last two conditions; returns its P (1 if the test cannot run)."""
    rng = np.random.default_rng(0)
    conds = list(values)
    arr = np.array([np.asarray(values[c], float) for c in conds])          # (conditions, sessions)
    for k in range(arr.shape[1]):
        jit = rng.uniform(-0.12, 0.12)
        ax.plot(np.arange(len(conds)) + jit, arr[:, k], color="grey", lw=0.35, alpha=0.6, zorder=1)
        for j in range(len(conds)):
            _session_dot(ax, j + jit, arr[j, k], monkeys[k], n_units[k])
    for j in range(len(conds)):
        med = np.nanmedian(arr[j])
        ax.plot([j - 0.28, j + 0.28], [med, med], color="black", lw=1.2, zorder=3, solid_capstyle="butt")
    ax.set_xticks(range(len(conds)), [labels[c] for c in conds])
    ax.set_xlim(-0.5, len(conds) - 0.5)
    ax.set_ylabel(ylabel)
    a, b = arr[-2], arr[-1]
    try:
        p = float(wilcoxon(a, b)[1])
    except ValueError:                                                      # all differences zero
        p = 1.0
    rng_y = np.nanmax(arr) - np.nanmin(arr)
    top = max(np.nanmax(a), np.nanmax(b)) + 0.04 * rng_y
    ax.plot([len(conds) - 2] * 2 + [len(conds) - 1] * 2, [top, top + 0.02 * rng_y, top + 0.02 * rng_y, top],
            color="black", lw=0.5)
    ax.text(len(conds) - 1.5, top + 0.024 * rng_y, "P < 0.001" if p < 1e-3 else f"P = {p:.2g}", ha="center",
            va="bottom", fontsize=5.5)
    ax.legend(handles=_monkey_handles(monkeys, n_units), loc="upper left", ncol=2, columnspacing=0.6,
              handletextpad=0.1)
    return p


def panel_fraction_improved(ax, per_session: dict, pooled: dict, monkeys, n_units, ylabel: str) -> None:
    """Style B: per-session percentage of improved units for each metric (dict key = tick label; values in percent,
    one per session) with a line at the pooled percentage over all units."""
    rng = np.random.default_rng(0)
    style_b(ax)
    for j, key in enumerate(per_session):
        for k, v in enumerate(np.asarray(per_session[key], float)):
            _session_dot(ax, j + rng.uniform(-0.12, 0.12), v, monkeys[k], n_units[k])
        ax.plot([j - 0.3, j + 0.3], [pooled[key]] * 2, color=MODEL["mean_cov"], lw=1.2, zorder=3)
        ax.text(j, 103, f"{pooled[key]:.0f}%", ha="center", va="bottom", fontsize=5.5)
    ax.set_xticks(range(len(per_session)), list(per_session))
    ax.set_ylim(0, 112)
    ax.set_yticks([0, 50, 100])
    ax.set_xlim(-0.5, len(per_session) - 0.5)
    ax.set_ylabel(ylabel)
    ax.set_title("line: all units pooled", loc="right", fontsize=5, color="grey")


def panel_raincloud(ax, values_by_monkey: dict, ylabel: str, clip_percentile=(1, 99)) -> None:
    """Style B: half violin, jittered units and median/IQR per monkey. The y range is the pooled clip percentiles
    plus a margin (below 10 %, above 24 % of that range, room for the n labels); units outside are counted."""
    rng = np.random.default_rng(0)
    style_b(ax)
    vals = {k: np.asarray(v, float)[np.isfinite(v)] for k, v in values_by_monkey.items()}
    allg = np.concatenate(list(vals.values()))
    lo_, hi_ = np.percentile(allg, clip_percentile)
    ylo, yhi = lo_ - 0.1 * (hi_ - lo_), hi_ + 0.24 * (hi_ - lo_)
    for i, (k, g) in enumerate(vals.items()):
        vp = ax.violinplot(g, positions=[i - 0.05], widths=0.6, showextrema=False, points=400, bw_method=0.15)
        for b in vp["bodies"]:
            verts = b.get_paths()[0].vertices
            verts[:, 0] = np.clip(verts[:, 0], -np.inf, i - 0.05)
            b.set_facecolor(MONKEY[k])
            b.set_alpha(0.45)
            b.set_linewidth(0)
        gin = g[(g > ylo) & (g < yhi)]
        ax.scatter(i + 0.08 + rng.uniform(0, 0.18, len(gin)), gin, s=1.2, color=MONKEY[k], lw=0, alpha=0.7)
        q1, med, q3 = np.percentile(g, [25, 50, 75])
        ax.plot([i - 0.05, i - 0.05], [q1, q3], color="black", lw=1.2, solid_capstyle="butt")
        ax.scatter(i - 0.05, med, s=5, color="white", zorder=3, lw=0)
        ax.text(i, 1.0, f"n = {len(g)} units", transform=ax.get_xaxis_transform(), ha="center", va="top",
                fontsize=5.5)
    ax.axhline(0, color="grey", lw=0.5, ls=(0, (2, 2)), zorder=0)
    ax.set_xticks(range(len(vals)), list(vals))
    ax.set_xlim(-0.6, len(vals) - 0.4)
    ax.set_ylim(ylo, yhi)
    ax.set_title(outside_note(np.mean((allg < ylo) | (allg > yhi)), "units"), loc="right", fontsize=5, color="grey",
                 pad=8)
    ax.set_ylabel(ylabel)


def panel_time_course(ax, curves_by_monkey: dict, t, ylabel: str, shade_window: tuple | None = None) -> None:
    """Mean line per monkey with a t-based 95% CI band across sessions (no band for a single session)."""
    if shade_window is not None:
        ax.axvspan(*shade_window, color="grey", alpha=0.12, lw=0, zorder=0)
    for k, curves in curves_by_monkey.items():
        curves = np.asarray(curves, float)
        n = len(curves)
        m = curves.mean(0)
        if n > 1:
            h = stats.t.ppf(0.975, n - 1) * curves.std(0, ddof=1) / np.sqrt(n)
            ax.fill_between(t, m - h, m + h, color=MONKEY[k], alpha=0.25, lw=0)
        ax.plot(t, m, color=MONKEY[k], lw=1.2, label=f"{k} (n = {n})")
    ax.set_xlim(t[0], t[-1])
    ax.set_ylabel(ylabel)
    ax.legend(loc="lower right", title="mean ± 95% CI", title_fontsize=5)


def panel_matrix(ax, M, cmap: str = "coolwarm", symmetric: bool = True, cluster: bool = False, grey_mask=None,
                 colorbar_label: str | None = None) -> None:
    """Matrix image without frame. symmetric: limits ±99th percentile of |M|. cluster: units reordered by average
    linkage on 1 - M (NaN as 1). Cells where grey_mask is true are drawn grey. Optional colorbar."""
    M = np.array(M, float)
    mask = None if grey_mask is None else np.asarray(grey_mask, bool)
    if cluster:
        D = 1 - np.nan_to_num(M, nan=1.0)
        np.fill_diagonal(D, 0)
        idx = leaves_list(linkage(squareform(np.clip((D + D.T) / 2, 0, None), checks=False), "average"))
        M = M[np.ix_(idx, idx)]
        mask = None if mask is None else mask[np.ix_(idx, idx)]
    shown = M if mask is None else np.ma.masked_where(mask, M)
    if symmetric:
        lim = np.nanpercentile(np.abs(shown.filled(np.nan) if mask is not None else shown), 99)
        vmin, vmax = -lim, lim
    else:
        vmin, vmax = np.nanmin(M), np.nanmax(M)
    if mask is not None:
        ax.imshow(np.where(mask, 1.0, np.nan), cmap=mpl.colors.ListedColormap(["#D9D9D9"]), interpolation="nearest")
    im = ax.imshow(shown, cmap=cmap, vmin=vmin, vmax=vmax, interpolation="nearest")
    ax.set_xticks([])
    ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_visible(False)
    if colorbar_label is not None:
        cax = ax.inset_axes([1.04, 0.0, 0.045, 1.0])
        ticks = [vmin, 0, vmax] if symmetric else [vmin, vmax]
        cb = ax.figure.colorbar(im, cax=cax, ticks=ticks)
        cb.ax.set_yticklabels(["0" if v == 0 else f"{v:.2f}" for v in ticks])
        cb.outline.set_linewidth(0.4)
        cb.ax.tick_params(size=1.5)
        cb.set_label(colorbar_label, labelpad=1)


def panel_placeholder(ax, text: str) -> None:
    """Labelled box standing in for a schematic."""
    ax.set_xticks([])
    ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_visible(True)
        sp.set_color("lightgrey")
    ax.set_facecolor("#F5F5F2")
    ax.text(0.5, 0.5, text, transform=ax.transAxes, ha="center", va="center", color="grey")


# ----- paper figures 4 and 5 (layout of the approved prototype reference/proto_mixed.py) -----
from datetime import datetime

from matplotlib.gridspec import GridSpec, GridSpecFromSubplotSpec

from src.paper_data import BIN_TIMES, BIN_WIDTH, EXAMPLE, session_sort_key

_MODEL_NAME = {"baseline": "PSTH", "mean": "Task mean", "mean_cov": "Task mean + shared"}
_MODEL_AXIS = {"baseline": "PSTH", "mean": "task mean", "mean_cov": "task mean + shared"}
_GROUP_NAME = {"Tony": "Tony", "Gin": "Gin", "all": "Both monkeys"}


def _group_sessions(data: dict, group: str) -> list:
    """Session dicts of the group: Tony, then Gin, each by recording date and block (paper_data.session_sort_key)."""
    return [data[n] for m in ("Tony", "Gin") if group in ("all", m)
            for n in sorted(data, key=session_sort_key) if data[n]["monkey"] == m]


def _corr(d: dict, split: str, model: str) -> np.ndarray:
    """Per-unit within-trial correlation; NaN (constant trace) counts as 0, as in the improvement test."""
    return np.nan_to_num(np.asarray(d["metric"][split]["correlation"][model], float))


def _session_title(name: str) -> str:
    """'Tony_04Mar16_block1' -> 'Tony, 04 Mar 2016'; names without a date are returned unchanged."""
    monkey, *rest = name.split("_")
    try:
        return f"{monkey}, {datetime.strptime(rest[0], '%d%b%y'):%d %b %Y}"
    except (IndexError, ValueError):
        return name


def _sessions_title(sessions: list) -> str:
    counts = {m: sum(d["monkey"] == m for d in sessions) for m in ("Tony", "Gin")}
    present = [m for m in counts if counts[m]]
    if len(present) == 1:
        return f"{present[0]} sessions (n = {counts[present[0]]})"
    return f"All sessions (Tony n = {counts['Tony']}, Gin n = {counts['Gin']})"


def _p_text(p: float) -> str:
    return "P = n/a" if not np.isfinite(p) else "P < 0.001" if p < 1e-3 else f"P = {p:.2g}"


def _panel_example_traces(fig, cell, d: dict, x_model: str, y_model: str, letter_dx: float) -> None:
    """Style C: one held-out trial of three units (top, quarter and median Δr of y_model over x_model)."""
    gain = _corr(d, "valid", y_model) - _corr(d, "valid", x_model)
    by_gain = np.argsort(gain)[::-1]
    units = by_gain[[0, len(by_gain) // 4, len(by_gain) // 2]]
    tr = d["traces"]
    # load_session keeps no per-trial metrics, so the trial shown is the fold-0 validation trial at the median of
    # the decrease in summed |prediction - recorded| (over the three units and all bins) from x_model to y_model.
    err = {m: np.abs(tr[m][:, :, units] - tr["Y"][:, :, units]).sum(axis=(1, 2)) for m in (x_model, y_model)}
    decrease = err[x_model] - err[y_model]
    trial = int(np.argsort(decrease)[len(decrease) // 2])
    sub = GridSpecFromSubplotSpec(3, 1, subplot_spec=cell, hspace=0.25)
    for i, u in enumerate(units):
        ax = fig.add_subplot(sub[i])
        ax.plot(BIN_TIMES, tr["Y"][trial, :, u] / BIN_WIDTH, color=RECORDED, lw=0.9, label="Recorded")
        for m in (x_model, y_model):
            ax.plot(BIN_TIMES, tr[m][trial, :, u] / BIN_WIDTH, color=MODEL[m], lw=0.9, label=_MODEL_NAME[m])
        ax.axvline(0, color="grey", lw=0.4, ls=(0, (2, 2)), zorder=0)
        ax.set_xlim(BIN_TIMES[0], BIN_TIMES[-1])
        lo, hi = ax.get_ylim()
        ax.set_ylim(lo, hi + 0.25 * (hi - lo))           # headroom for the unit label
        ax.locator_params(axis="y", nbins=3)
        ax.text(1.0, 0.98, f"unit {i + 1}", transform=ax.transAxes, ha="right", va="top", fontsize=5.5, color="grey")
        if i < 2:
            ax.set_xticklabels([])
        else:
            ax.set_xlabel("Time from press (s)")
        if i == 1:
            ax.set_ylabel("Firing rate (spikes s$^{-1}$)")
        if i == 0:
            panel_letter(ax, "a", dx=letter_dx)
            ax.legend(loc="lower left", bbox_to_anchor=(0, 1.0), ncol=3, columnspacing=0.8, handlelength=1.0)
            ax.set_title("Example session, one held-out trial", loc="left", pad=11, fontweight="bold")


def _panel_model_scatter(ax, sessions: list, ex: dict, group: str, pooled_b: bool, x_model: str, y_model: str,
                         flags: str, better_y: str, better_x: str, title_sep: str = " ") -> dict:
    """Unit scatter of correlation, y_model vs x_model; the example session, or all units of the group.
    title_sep "\n" puts "(FDR within session)" of the pooled title on its own line (panel in the last column)."""
    chosen = sessions if pooled_b else [ex]
    split_sets = {s: (np.concatenate([_corr(d, s, x_model) for d in chosen]),
                      np.concatenate([_corr(d, s, y_model) for d in chosen]),
                      np.concatenate([d[flags][s]["correlation"] for d in chosen])) for s in ("train", "valid")}
    if pooled_b:
        title = f"{_GROUP_NAME[group]}, all units of {len(chosen)} sessions{title_sep}(FDR within session)"
    else:
        title = _session_title(ex["name"])
    out = panel_unit_scatter(ax, split_sets["train"], split_sets["valid"],
                              label_x=f"Correlation, {_MODEL_AXIS[x_model]}",
                              label_y=f"Correlation, {_MODEL_AXIS[y_model]}",
                              colour_x=MODEL[x_model], colour_y=MODEL[y_model], title=title,
                              clip_percentile=5 if pooled_b else None, delta_label="Δr",
                              better_y=better_y, better_x=better_x)
    if y_model == "mean":                                # light blue is too pale for text: darken as for the x side
        for t in ax.texts:
            if t.get_text() == better_y:
                t.set_color(tuple(0.7 * np.array(mpl.colors.to_rgb(MODEL["mean"]))))
    # the gain histogram fills the top-right corner and reaches the default upper-left legend; the lower-right half
    # (x model better) is nearly empty in these comparisons, so the legend goes there, above the corner label
    leg = ax.get_legend()
    leg.set_loc("lower right")
    leg.set_bbox_to_anchor((1.0, 0.09), transform=ax.transAxes)
    leg.set_frame_on(True)                               # pooled units can reach the legend: half-tint backing
    leg.get_frame().set(facecolor=mix(MODEL[x_model], 0.14), edgecolor="none", alpha=0.85)
    return out


def _panel_sessions_median(ax, sessions: list, models: tuple) -> None:
    """Style A: median held-out correlation per session for each model, Wilcoxon between the last two."""
    labels = {"baseline": "PSTH", "mean": "Task mean", "mean_cov": "Task mean +\nshared"}
    panel_session_paired(ax, {m: [np.median(_corr(d, "valid", m)) for d in sessions] for m in models},
                         {m: labels[m] for m in models}, [d["monkey"] for d in sessions],
                         [d["n_units"] for d in sessions], "Median held-out correlation\nper session")
    ax.set_title(_sessions_title(sessions), loc="left", pad=6, fontweight="bold")


def _panel_improved(ax, sessions: list, flags: str, ylabel: str) -> None:
    """Style B: % of units improved (validation, FDR) per metric, per session and pooled over all units."""
    keys = {"MSE": "mse", "Correlation": "correlation", "R²": "r2"}
    per_session = {k: [d[flags]["valid"][m].mean() * 100 for d in sessions] for k, m in keys.items()}
    pooled = {k: np.concatenate([d[flags]["valid"][m] for d in sessions]).mean() * 100 for k, m in keys.items()}
    panel_fraction_improved(ax, per_session, pooled, [d["monkey"] for d in sessions],
                            [d["n_units"] for d in sessions], ylabel)


def _panel_gain_raincloud(ax, sessions: list, x_model: str, y_model: str, ylabel: str) -> None:
    by_monkey = {}
    for d in sessions:
        by_monkey.setdefault(d["monkey"], []).append(_corr(d, "valid", y_model) - _corr(d, "valid", x_model))
    panel_raincloud(ax, {m: np.concatenate(v) for m, v in by_monkey.items()}, ylabel)
    # keep the "n = ... units" row free: the old upper limit moves to 90 % of the height and the violins (drawn over
    # the full range) are cut there; the jittered units already stop at that limit
    lo, hi = ax.get_ylim()
    ax.set_ylim(lo, lo + (hi - lo) / 0.9)
    band = mpl.patches.Rectangle((0, 0), 1, 0.9, transform=ax.transAxes)
    for c in ax.collections:
        if isinstance(c, mpl.collections.PolyCollection):
            c.set_clip_path(band)


def figure_5(data: dict, group: str, example: str | None = None, pooled_b: bool = False):
    """Fig. 5: shared variability (task mean vs task mean + shared), 183 x 150 mm, panels a-i."""
    set_paper_style()
    sessions = _group_sessions(data, group)
    ex = data[example or EXAMPLE[group]]
    with_shared = [d for d in sessions if d["shared"] is not None]
    fig = new_figure(183, 150)
    gs = GridSpec(3, 3, figure=fig, left=0.065, right=0.955, top=0.955, bottom=0.065, hspace=0.58, wspace=0.42,
                  width_ratios=[1.25, 1, 1])

    _panel_example_traces(fig, gs[0, 0], ex, "mean", "mean_cov", letter_dx=-0.16)

    ax = fig.add_subplot(gs[0, 1])
    _panel_model_scatter(ax, sessions, ex, group, pooled_b, "mean", "mean_cov", "improved",
                         "mean + shared better", "task mean better")
    panel_letter(ax, "b", dx=-0.24)

    ax = fig.add_subplot(gs[0, 2])
    if ex["shared"] is None:
        panel_placeholder(ax, "No shared model")
    else:
        panel_matrix(ax, ex["shared"]["corr"], cluster=True, colorbar_label="Learned shared correlation")
        ax.set_xlabel(f"Unit (n = {ex['shared']['corr'].shape[0]}, clustered)")
        ax.set_ylabel("Unit")
    panel_letter(ax, "c", dx=-0.1)

    ax = fig.add_subplot(gs[1, 0])
    _panel_sessions_median(ax, sessions, ("baseline", "mean", "mean_cov"))
    panel_letter(ax, "d", dx=-0.13)

    ax = fig.add_subplot(gs[1, 1])
    _panel_improved(ax, sessions, "improved", "Units improved by shared\ncovariance (%, FDR < 0.05)")
    panel_letter(ax, "e", dx=-0.2)

    ax = fig.add_subplot(gs[1, 2])
    _panel_gain_raincloud(ax, sessions, "mean", "mean_cov", "Δr per unit\n(mean + shared − mean)")
    panel_letter(ax, "f", dx=-0.2)

    # g: cumulative spectrum of the learned shared covariance, mean and 95% CI across sessions per monkey
    # x: component index / number of components (units x bins), so sessions of any size share one axis; each
    # spectrum is interpolated (log x) on a grid from the smallest session's first component to 1
    ax = fig.add_subplot(gs[2, 0])
    frac = np.geomspace(1 / min(len(d["shared"]["spectrum"]) for d in with_shared), 1, 200)
    curves = {}
    for d in with_shared:
        spectrum = d["shared"]["spectrum"]
        own = np.arange(1, len(spectrum) + 1) / len(spectrum)
        curves.setdefault(d["monkey"], []).append(np.interp(np.log(frac), np.log(own), spectrum))
    panel_time_course(ax, curves, frac, "Cumulative fraction of\nshared variance")
    ax.set_xscale("log")
    ax.set_xlim(frac[0], 1)
    ax.xaxis.set_major_formatter(mpl.ticker.FuncFormatter(lambda v, _: f"{v:g}"))
    ax.xaxis.set_minor_formatter(mpl.ticker.NullFormatter())
    ax.set_ylim(0, 1.02)
    ax.set_xlabel("Fraction of components")
    panel_letter(ax, "g", dx=-0.13)
    ax.set_title("Structure of the learned shared covariance", loc="left", pad=6, fontweight="bold")

    # h: latent time-scales per session, dot size = loading norm
    ax = fig.add_subplot(gs[2, 1])
    style_b(ax)
    for i, d in enumerate(with_shared):
        ln = d["shared"]["loading_norm"]
        ax.scatter(np.full(len(ln), i), d["shared"]["length_scales_s"], s=2 + 10 * ln / ln.max(), lw=0,
                   color=MONKEY[d["monkey"]], alpha=0.8)
    ax.set_yscale("log")
    lo, hi = ax.get_ylim()
    ticks = [t for t in (0.05, 0.1, 0.2, 0.5, 1, 2, 5) if lo <= t <= hi]
    ax.set_yticks(ticks, [f"{t:g}" for t in ticks])
    ax.yaxis.set_minor_formatter(mpl.ticker.NullFormatter())
    ax.set_xticks([])
    ax.set_xlim(-1, len(with_shared))
    positions = {}
    for i, d in enumerate(with_shared):
        positions.setdefault(d["monkey"], []).append(i)
    for m, pos in positions.items():
        ax.text(np.mean(pos), -0.05, f"{m} (n = {len(pos)})", transform=ax.get_xaxis_transform(), ha="center",
                va="top", color=MONKEY[m])
    if len(positions) == 2:
        ax.axvline(len(positions["Tony"]) - 0.5, color="lightgrey", lw=0.5)
    ax.set_ylabel("Latent time-scale (s)")
    ax.set_xlabel("Sessions", labelpad=13)
    panel_letter(ax, "h", dx=-0.2)

    # i: the session's median gain vs number of units
    # Spearman within each monkey: pooled over monkeys the sign can flip (the monkeys differ in both variables)
    ax = fig.add_subplot(gs[2, 2])
    style_b(ax)
    points = {}
    for d in sessions:
        yv = np.median(_corr(d, "valid", "mean_cov") - _corr(d, "valid", "mean"))
        _session_dot(ax, d["n_units"], yv, d["monkey"], d["n_units"])
        points.setdefault(d["monkey"], []).append((d["n_units"], yv))
    for k, (m, pts) in enumerate(points.items()):
        xs, ys = np.array(pts, float).T
        if len(pts) < 3 or np.ptp(xs) == 0 or np.ptp(ys) == 0:
            stat = "Spearman ρ n/a"
        else:
            rho, p = stats.spearmanr(xs, ys)
            stat = f"Spearman ρ = {rho:.2f}, {_p_text(p)}"
        ax.annotate(f"{m} (n = {len(pts)}): {stat}", xy=(1, 1), xycoords="axes fraction",
                    xytext=(0, 2 + 7 * (len(points) - 1 - k)), textcoords="offset points", ha="right", va="bottom",
                    fontsize=5.5, color=MONKEY[m])
    ax.set_xlabel("Number of units")
    ax.set_ylabel("Median Δr per session")
    panel_letter(ax, "i", dx=-0.2)
    return fig


def figure_4(data: dict, group: str, example: str | None = None, pooled_b: bool = False):
    """Fig. 4: task mean vs PSTH, panels a-e. Each panel has the size of its Fig. 5 counterpart (rows 1-2 of the
    Fig. 5 grid); the example traces span the first two columns."""
    set_paper_style()
    sessions = _group_sessions(data, group)
    ex = data[example or EXAMPLE[group]]
    fig = new_figure(183, 102)                           # top margin fits a three-line panel b title
    gs = GridSpec(2, 3, figure=fig, left=0.065, right=0.955, top=0.9155, bottom=0.0955, hspace=0.58, wspace=0.42,
                  width_ratios=[1.25, 1, 1])

    _panel_example_traces(fig, gs[0, 0:2], ex, "baseline", "mean", letter_dx=-0.075)

    ax = fig.add_subplot(gs[0, 2])
    _panel_model_scatter(ax, sessions, ex, group, pooled_b, "baseline", "mean", "improved_mean",
                         "task mean better", "PSTH better", title_sep="\n")
    panel_letter(ax, "b", dx=-0.24)

    ax = fig.add_subplot(gs[1, 0])
    _panel_sessions_median(ax, sessions, ("baseline", "mean"))
    lo, hi = ax.get_ylim()
    ax.set_ylim(lo, hi + 0.3 * (hi - lo))                # with two conditions the bracket spans the legend's width
    panel_letter(ax, "c", dx=-0.13)

    ax = fig.add_subplot(gs[1, 1])
    _panel_improved(ax, sessions, "improved_mean", "Units improved by task\nmean (%, FDR < 0.05)")
    panel_letter(ax, "d", dx=-0.2)

    ax = fig.add_subplot(gs[1, 2])
    _panel_gain_raincloud(ax, sessions, "baseline", "mean", "Δr per unit\n(task mean − PSTH)")
    panel_letter(ax, "e", dx=-0.2)
    return fig


# ----- paper figures 6 and 7 (timing of the attributions, selectivity) -----
from src.paper_data import CLASSES, VARIABLES, class_overlap, mixed_fraction, peak_times, selectivity_table, time_course

_VAR_NAME = {"tslp": "Time since last press", "last_choice": "Last choice", "rew_ratio": "Reward ratio",
             "rew": "Reward", "tunp": "Time until next press", "choice": "Choice"}
_MOVEMENT_NAME = "Movement (x, y, d, motion)"
_CLASS_NAME = {"reward_prediction": "Reward prediction", "reward_outcome": "Reward outcome",
               "action_planning": "Action planning", "movement": "Movement"}
_TASK_ORDER = ("tslp", "last_choice", "rew_ratio", "rew", "tunp", "choice")     # grouped by class, as in the text
_TASK_CLASSES = ("reward_prediction", "reward_outcome", "action_planning")
_VAR_CLASS = {v: c for c, members in CLASSES.items() for v in members}
_MOVEMENT_IDX = [VARIABLES.index(v) for v in CLASSES["movement"]]
_SELECTIVITY_WINDOW = (-1, 2)
_SEQUENTIAL = "Reds"                                     # magnitudes; no grey, green or purple (monkeys, grey mask)


def _class_text(cls: str) -> tuple:
    """Class colour darkened for text (the planning yellow is too light for small type)."""
    return tuple(0.8 * np.array(mpl.colors.to_rgb(CLASS[cls])))


def _selectivity_sessions(data: dict, group: str, example: str | None) -> tuple:
    """Sessions of the group with selectivity results, and the example session (which must have them)."""
    sessions = [d for d in _group_sessions(data, group) if d["selectivity"] is not None]
    name = example or EXAMPLE[group]
    if data[name]["selectivity"] is None:
        raise ValueError(f"Example session {name} has no selectivity results; choose another example.")
    return sessions, data[name]


def _movement_sum(shap_z) -> np.ndarray:
    """Signed standardized SHAP summed over the four movement variables: (10, T, U) -> (T, U)."""
    return np.asarray(shap_z)[_MOVEMENT_IDX].sum(axis=0)


def _center_xlabel(axes: list, text: str, below_in: float = 0.2) -> None:
    """One x label centred under a row of axes (set on the first axes), `below_in` inches under them."""
    a0, a1 = axes[0].get_position(), axes[-1].get_position()
    axes[0].set_xlabel(text)
    axes[0].xaxis.set_label_coords(((a0.x0 + a1.x1) / 2 - a0.x0) / a0.width,
                                   -below_in / (a0.height * axes[0].figure.get_figheight()))


def _letter_at(ax, letter: str, fig_x: float, fig_y: float | None = None) -> None:
    """Panel letter whose right edge is at figure x `fig_x` (and bottom at figure y `fig_y`, default: axes top)."""
    panel_letter(ax, letter)
    pos = ax.get_position()
    ax.texts[-1].set_x((fig_x - pos.x0) / pos.width)
    if fig_y is not None:
        ax.texts[-1].set_y((fig_y - pos.y0) / pos.height)


def _colorbar(ax, label: str, ticks=None, fmt: str = "{:g}") -> None:
    im = ax.images[-1]
    cax = ax.inset_axes([1.03, 0.0, 0.035, 1.0])
    cb = ax.figure.colorbar(im, cax=cax, ticks=ticks)
    if ticks is not None:
        cb.ax.set_yticklabels([fmt.format(t) for t in ticks])
    cb.outline.set_linewidth(0.4)
    cb.ax.tick_params(size=1.5)
    cb.set_label(label, labelpad=1)


def _panel_shap_maps(fig, cell, d: dict, letter_xy: tuple, letter: str = "a") -> list:
    """Units x time maps of the signed standardized SHAP, one shared symmetric scale, with class headers.
    `cell` is a gridspec cell (class headers sit 7.8 mm above it); letter_xy is the panel letter's (figure x, y)."""
    task_idx = [VARIABLES.index(v) for v in _TASK_ORDER]
    z = d["selectivity"]["shap_z"]
    order = np.argsort(np.argmax(np.abs(z[task_idx]).mean(axis=0), axis=0), kind="stable")   # by peak time
    maps = [z[i][:, order].T for i in task_idx] + [_movement_sum(z)[:, order].T]
    lim = np.percentile(np.abs(np.concatenate([m.ravel() for m in maps])), 99)
    titles = ["Time since\nlast press", "Last choice", "Reward ratio", "Reward", "Time until\nnext press", "Choice",
              "Sum of x, y,\nd and motion"]
    groups = (("reward_prediction", 3), ("reward_outcome", 1), ("action_planning", 2), ("movement", 1))
    gap = 0.3
    ratios = []
    for _, n in groups:
        ratios += [1] * n + [gap]
    gs_a = GridSpecFromSubplotSpec(1, len(ratios) - 1, subplot_spec=cell, wspace=0.12, width_ratios=ratios[:-1])
    cols = [c for c, r in enumerate(ratios[:-1]) if r == 1]
    axes_a = []
    U = z.shape[2]
    for k, (col, m, title) in enumerate(zip(cols, maps, titles)):
        ax = fig.add_subplot(gs_a[0, col])
        ax.imshow(m, cmap="coolwarm", vmin=-lim, vmax=lim, aspect="auto", interpolation="nearest",
                  extent=(BIN_TIMES[0] - 0.1, BIN_TIMES[-1] + 0.1, U + 0.5, 0.5))
        ax.axvline(0, color="black", lw=0.4, ls=(0, (2, 2)))
        ax.set_xticks([-2, 0, 2])
        ax.set_title(title, fontsize=5.5, linespacing=1.0, pad=2)
        for sp in ax.spines.values():
            sp.set_visible(False)
        if k == 0:
            ax.set_ylabel("Unit (sorted by peak time)")
            ax.set_yticks([1, U])
            _letter_at(ax, letter, *letter_xy)
        else:
            ax.set_yticks([])
        axes_a.append(ax)
    _center_xlabel(axes_a, "Time from press (s)")
    _colorbar(axes_a[-1], "Standardized SHAP", ticks=[-np.floor(lim * 10) / 10, 0, np.floor(lim * 10) / 10])
    start = 0
    for cls, n in groups:                                # class headers with a coloured rule
        p0, p1 = axes_a[start].get_position(), axes_a[start + n - 1].get_position()
        y = p0.y1 + 0.052 * 150 * MM / fig.get_figheight()      # 7.8 mm above the maps
        fig.add_artist(Line2D([p0.x0, p1.x1], [y, y], transform=fig.transFigure, color=CLASS[cls], lw=1.2))
        fig.text((p0.x0 + p1.x1) / 2, y + 0.006 * 150 * MM / fig.get_figheight(), _CLASS_NAME[cls], ha="center", va="bottom",
                 fontsize=6, fontweight="bold", color=_class_text(cls))
        start += n
    return axes_a


_ROW_CLASS = [_VAR_CLASS[v] for v in _TASK_ORDER] + ["movement"]
_ROW_NAME = [_VAR_NAME[v] for v in _TASK_ORDER] + [_MOVEMENT_NAME]


def _selectivity_rows(sel: dict) -> tuple:
    """(7, U) significance and effect: the six task variables, then movement (any of its four variables)."""
    task_idx = [VARIABLES.index(v) for v in _TASK_ORDER]
    sig = np.asarray(sel["significant"], bool)
    eff = np.asarray(sel["effect"], float)
    mov_eff = np.where(sig[_MOVEMENT_IDX], eff[_MOVEMENT_IDX], -np.inf).max(axis=0)
    mov_eff = np.where(np.isfinite(mov_eff), mov_eff, eff[_MOVEMENT_IDX].max(axis=0))
    return (np.vstack([sig[task_idx], np.asarray(sel["classes"], bool)[0]]),
            np.vstack([eff[task_idx], mov_eff]))


def _panel_selectivity_matrix(ax, d: dict) -> None:
    """Variable x unit standardized effects of a session; non-significant cells grey, units sorted by class."""
    sig, eff = _selectivity_rows(d["selectivity"])
    cls_flags = np.asarray(d["selectivity"]["classes"], bool)[[1, 2, 3, 0]]          # task classes, then movement
    keys = [-np.where(sig, eff, 0).max(axis=0)] + [~f for f in cls_flags[::-1]]
    order = np.lexsort(keys)
    panel_matrix(ax, eff[:, order], cmap=_SEQUENTIAL, symmetric=False, grey_mask=~sig[:, order])
    ax.set_aspect("auto")
    threshold = d["selectivity"]["min_effect"]          # coloured (significant) cells are at least this
    if threshold == "knee":
        threshold = float(np.min(d["selectivity"]["min_effect_by_variable"]))
    top = max(np.percentile(eff[sig], 99) if sig.any() else threshold, threshold + 1)
    ax.images[-1].set_clim(threshold, top)
    ax.set_yticks(range(len(_ROW_NAME)), _ROW_NAME, fontsize=5)
    for lab, cls in zip(ax.get_yticklabels(), _ROW_CLASS):
        lab.set_color(_class_text(cls))
    ax.tick_params(length=0)
    ax.set_xlabel(f"Unit ({sig.shape[1]}), sorted by class selectivity")
    _colorbar(ax, "Standardized\neffect", ticks=[threshold, int(top)], fmt="{:.3g}")


def figure_6(data: dict, group: str, example: str | None = None):
    """Fig. 6: when each variable matters around the press, 183 x 150 mm, panels a-d."""
    set_paper_style()
    sessions, ex = _selectivity_sessions(data, group, example)
    task_idx = [VARIABLES.index(v) for v in _TASK_ORDER]
    fig = new_figure(183, 150)

    # a: example session, units x time maps of the signed standardized SHAP, one shared symmetric scale
    cell_a = GridSpec(1, 1, figure=fig, left=0.075, right=0.915, top=0.885, bottom=0.675)[0, 0]
    axes_a = _panel_shap_maps(fig, cell_a, ex, letter_xy=(0.035, 0.955))
    U = ex["selectivity"]["shap_z"].shape[2]
    fig.text(axes_a[0].get_position().x0, 0.975, f"Example session: {_session_title(ex['name'])} ({U} units)",
             ha="left", va="top", fontsize=6, fontweight="bold")

    # b: population time course per task variable, mean and 95% CI across sessions per monkey
    curves = [time_course(d["selectivity"]["shap_z"]) for d in sessions]
    gs_b = GridSpec(1, 7, figure=fig, left=0.075, right=0.985, top=0.555, bottom=0.42, wspace=0.42,
                    width_ratios=[1] * 6 + [0.55])
    axes_b = []
    for j, (v, i) in enumerate(zip(_TASK_ORDER, task_idx)):
        ax = fig.add_subplot(gs_b[0, j])
        ax.set_label("fig6b")
        ax.axvspan(*_SELECTIVITY_WINDOW, color="grey", alpha=0.06, lw=0, zorder=0)
        by_monkey = {}
        for d, c in zip(sessions, curves):
            by_monkey.setdefault(d["monkey"], []).append(c[i])
        panel_time_course(ax, by_monkey, BIN_TIMES, "Mean |standardized\nSHAP| over units" if j == 0 else "")
        ax.get_legend().remove()
        ax.axvline(0, color="grey", lw=0.4, ls=(0, (2, 2)), zorder=0)
        ax.set_xticks([-2, -1, 0, 1, 2], ["−2", "", "0", "", "2"])
        ax.set_ylim(0, None)
        ax.locator_params(axis="y", nbins=3)
        ax.set_title(_VAR_NAME[v], fontsize=5.5, pad=2, color=_class_text(_VAR_CLASS[v]))
        if j == 0:
            _letter_at(ax, "b", 0.035)
        axes_b.append(ax)
    _center_xlabel(axes_b, "Time from press (s)")
    axes_b[-1].legend(loc="upper left", bbox_to_anchor=(1.08, 1.0), title="mean ± 95% CI\nacross sessions",
                      title_fontsize=5, alignment="left")
    axes_b[-1].text(1.1, 0.25, "shaded: −1 to +2 s,\nselectivity window", transform=axes_b[-1].transAxes,
                    ha="left", va="top", fontsize=5, color="grey")

    # c: peak time per session and variable, variables ordered by the median peak
    gs_c = GridSpec(1, 2, figure=fig, left=0.15, right=0.915, top=0.29, bottom=0.065, wspace=0.95,
                    width_ratios=[1, 1])
    ax = fig.add_subplot(gs_c[0, 0])
    style_b(ax)
    peaks = np.array([peak_times(c)[task_idx] for c in curves])            # (sessions, 6)
    med = np.median(peaks, axis=0)
    rows = np.argsort(med, kind="stable")
    rng = np.random.default_rng(0)
    for r, j in enumerate(rows):
        for d, t in zip(sessions, peaks[:, j]):
            _session_dot(ax, t + rng.uniform(-0.05, 0.05), r + rng.uniform(-0.25, 0.25), d["monkey"], d["n_units"])
        ax.plot([med[j]] * 2, [r - 0.35, r + 0.35], color="black", lw=1.2, zorder=3, solid_capstyle="butt")
    ax.axvline(0, color="grey", lw=0.4, ls=(0, (2, 2)), zorder=0)
    ax.set_yticks(range(len(rows)), [_VAR_NAME[_TASK_ORDER[j]] for j in rows])
    for lab, j in zip(ax.get_yticklabels(), rows):
        lab.set_color(_class_text(_VAR_CLASS[_TASK_ORDER[j]]))
    ax.set_ylim(len(rows) - 0.5, -0.5)
    ax.set_xlim(-2.15, 2.15)
    ax.set_xticks([-2, -1, 0, 1, 2])
    ax.set_xlabel("Peak time of the mean |standardized SHAP| (s)")
    ax.set_title(_sessions_title(sessions), loc="left", fontweight="bold", pad=4)
    ax.legend(handles=_monkey_handles([d["monkey"] for d in sessions], [d["n_units"] for d in sessions])
              + [Line2D([], [], color="black", lw=1.2, label="median")],
              loc="upper left", bbox_to_anchor=(1.01, 1.0), handletextpad=0.2)
    _letter_at(ax, "c", 0.035)

    # d: variable x time map of the mean over sessions
    ax = fig.add_subplot(gs_c[0, 1])
    M = np.array([np.mean([c[i] for c in curves], axis=0) for i in task_idx]
                 + [np.mean([np.abs(_movement_sum(d["selectivity"]["shap_z"])).mean(axis=1) for d in sessions],
                            axis=0)])
    vmax = M[:len(task_idx)].max()                       # task rows set the scale; the movement row may saturate
    ax.imshow(M, cmap=_SEQUENTIAL, vmin=0, vmax=vmax, aspect="auto", interpolation="nearest",
              extent=(BIN_TIMES[0] - 0.1, BIN_TIMES[-1] + 0.1, len(M) - 0.5, -0.5))
    ax.axvline(0, color="black", lw=0.4, ls=(0, (2, 2)))
    for sp in ax.spines.values():
        sp.set_visible(False)
    labels = [_VAR_NAME[v] for v in _TASK_ORDER] + [_MOVEMENT_NAME]
    ax.set_yticks(range(len(M)), labels)
    for lab, cls in zip(ax.get_yticklabels(), [_VAR_CLASS[v] for v in _TASK_ORDER] + ["movement"]):
        lab.set_color(_class_text(cls))
    ax.set_xticks([-2, -1, 0, 1, 2])
    ax.set_xlabel("Time from press (s)")
    note = "; colour scale set by the task rows,\nthe movement row saturates" if M[-1].max() > vmax else ""
    ax.set_title(f"Mean over {len(sessions)} sessions{note}", loc="left", fontsize=5.5, color="grey", pad=4)
    _colorbar(ax, "Mean |standardized SHAP|", ticks=[0, np.floor(vmax * 10) / 10])
    panel_letter(ax, "d", dx=-0.62)
    return fig


def figure_7(data: dict, group: str, example: str | None = None):
    """Fig. 7: who encodes what, 183 x 150 mm, panels a-e."""
    set_paper_style()
    sessions, ex = _selectivity_sessions(data, group, example)
    task_idx = [VARIABLES.index(v) for v in _TASK_ORDER]
    monkeys = [d["monkey"] for d in sessions]
    n_units = [d["n_units"] for d in sessions]
    fig = new_figure(183, 150)

    row_class, row_name = _ROW_CLASS, _ROW_NAME
    sig_rows = [_selectivity_rows(d["selectivity"])[0] for d in sessions]
    by_threshold = {}
    for d in sessions:
        by_threshold.setdefault(d["selectivity"]["min_effect"], []).append(d["name"])
    if len(by_threshold) > 1:
        raise ValueError("Sessions disagree on the selectivity threshold min_effect (selectivity/thresholds.pkl): "
                         + "; ".join(f"{v} in {', '.join(n)}" for v, n in by_threshold.items()))
    threshold = next(iter(by_threshold))

    # a: % selective units per variable, grouped by class; session dots and the pooled line
    gs1 = GridSpec(1, 2, figure=fig, left=0.155, right=0.985, top=0.92, bottom=0.7, wspace=0.33,
                   width_ratios=[1, 1.5])
    ax = fig.add_subplot(gs1[0, 0])
    style_b(ax)
    ypos, y, prev = [], 0.0, None
    headers = []
    for cls in row_class:
        if cls != prev:
            headers.append((cls, y))
            y += 1.0
            prev = cls
        ypos.append(y)
        y += 1.0
    rng = np.random.default_rng(0)
    for r, yr in enumerate(ypos):
        for s, sig in enumerate(sig_rows):
            _session_dot(ax, 100 * sig[r].mean(), yr + rng.uniform(-0.25, 0.25), monkeys[s], n_units[s])
        pooled = 100 * np.concatenate([sig[r] for sig in sig_rows]).mean()
        ax.plot([pooled] * 2, [yr - 0.38, yr + 0.38], color="black", lw=1.2, zorder=3, solid_capstyle="butt")
        ax.text(121, yr, f"{pooled:.0f}%", ha="right", va="center", fontsize=5)
    for cls, yh in headers:
        ax.text(-0.02, yh + 0.15, _CLASS_NAME[cls], transform=ax.get_yaxis_transform(), ha="right",
                va="center", fontsize=5.5, fontweight="bold", color=_class_text(cls))
    ax.set_yticks(ypos, ["Any of x, y, d, motion" if c == "movement" else n for c, n in zip(row_class, row_name)])
    for lab, cls in zip(ax.get_yticklabels(), row_class):
        lab.set_color(_class_text(cls))
    ax.tick_params(axis="y", length=0)
    ax.spines["left"].set_visible(False)
    ax.set_ylim(y - 0.4, -0.6)
    ax.text(121, headers[0][1], "pooled", ha="right", va="center", fontsize=5, color="grey")
    ax.set_xlim(-3, 121)
    ax.set_xticks([0, 50, 100])
    ax.spines["bottom"].set_bounds(0, 100)
    ax.set_xlabel("Selective units (%)")
    pos = ax.get_position()
    ax.set_title(_sessions_title(sessions), loc="left", fontweight="bold", pad=4, x=(0.045 - pos.x0) / pos.width)
    ax.legend(handles=_monkey_handles(monkeys, n_units) + [Line2D([], [], color="black", lw=1.2,
                                                                     label="all units pooled")],
              loc="upper left", bbox_to_anchor=((0.045 - pos.x0) / pos.width, -0.2), ncol=5, handletextpad=0.2,
              columnspacing=0.8, fontsize=5)
    _letter_at(ax, "a", 0.035)

    # b: ranked effect sizes per task variable, a line per session (x = rank as a fraction of the units)
    sub = GridSpecFromSubplotSpec(2, 3, subplot_spec=gs1[0, 1], hspace=0.55, wspace=0.18)
    grid = np.linspace(0, 1, 101)
    axes_b = []
    for j, (v, i) in enumerate(zip(_TASK_ORDER, task_idx)):
        ax = fig.add_subplot(sub[j // 3, j % 3], sharey=axes_b[0] if axes_b else None)
        style_b(ax)
        ranked = []
        for d in sessions:
            e = np.sort(np.asarray(d["selectivity"]["effect"], float)[i])[::-1]
            frac = np.linspace(0, 1, len(e))
            ax.plot(frac, e, color=MONKEY[d["monkey"]], lw=0.4, alpha=0.6)
            ranked.append(np.interp(grid, frac, e))
        ax.plot(grid, np.mean(ranked, axis=0), color="black", lw=1.2)
        if threshold == "knee":                               # the knee of every monkey, in its colour
            for m, t in {d["monkey"]: d["selectivity"]["min_effect_by_variable"][i] for d in sessions}.items():
                if np.isfinite(t):
                    ax.axhline(t, color=MONKEY[m], lw=0.7, ls=(0, (2, 2)), zorder=3)
        else:
            ax.axhline(threshold, color="black", lw=0.5, ls=(0, (2, 2)))
        ax.set_title(_VAR_NAME[v], fontsize=5.5, pad=2, color=_class_text(_VAR_CLASS[v]))
        ax.set_xticks([0, 0.5, 1], ["0", "0.5", "1"] if j >= 3 else [])
        ax.set_xlim(0, 1)
        if j % 3:
            plt.setp(ax.get_yticklabels(), visible=False)
        if j == 0:
            panel_letter(ax, "b", dx=-0.4)
        axes_b.append(ax)
    axes_b[0].set_ylabel("Standardized effect")
    axes_b[3].set_ylabel("Standardized effect")
    _center_xlabel(axes_b[3:], "Unit rank (fraction of the session's units)", below_in=0.24)
    axes_b[2].legend(handles=[Line2D([], [], color=MONKEY[m], lw=0.6, label=f"{m} session")
                              for m in dict.fromkeys(monkeys)]
                     + [Line2D([], [], color="black", lw=1.2, label="mean"),
                        Line2D([], [], color="black", lw=0.5, ls=(0, (2, 2)), label="threshold (knee)" if threshold == "knee" else f"threshold ({threshold:g})")],
                     loc="upper right", fontsize=4.8, handlelength=1.4, labelspacing=0.2)

    # c: session x variable matrix of % selective; grey: no selective unit in that session
    gs2 = GridSpec(1, 2, figure=fig, left=0.135, right=0.985, top=0.545, bottom=0.355, wspace=0.5,
                   width_ratios=[1, 1.25])
    ax = fig.add_subplot(gs2[0, 0])
    ax.set_label("fig7c")
    pct = np.array([100 * sig.mean(axis=1) for sig in sig_rows])            # (sessions, 7)
    any_sel = np.array([sig.any(axis=1) for sig in sig_rows])
    panel_matrix(ax, pct, cmap=_SEQUENTIAL, symmetric=False, grey_mask=~any_sel)
    ax.set_aspect("auto")
    ax.images[-1].set_clim(0, 100)
    bands = {m: [k for k, mk in enumerate(monkeys) if mk == m] for m in dict.fromkeys(monkeys)}  # rows by monkey
    for rows in list(bands.values())[1:]:
        ax.axhline(rows[0] - 0.5, color="white", lw=1.0)
    row_mm = ax.get_position().height * fig.get_figheight() / MM / len(sessions)
    if row_mm >= 2:                                      # a 5 pt label per session fits
        titles = [_session_title(d["name"]) for d in sessions]
        titles = [t + (f", block {d['name'].rsplit('block', 1)[-1]}" if titles.count(t) > 1 else "")
                  for t, d in zip(titles, sessions)]                           # two blocks recorded on one day
        ax.set_yticks(range(len(sessions)), titles, fontsize=5)
        for lab, m in zip(ax.get_yticklabels(), monkeys):
            lab.set_color(MONKEY[m])
    else:                                                # too many rows: a bracket per monkey, sessions by date
        for m, rows in bands.items():
            ax.plot([-0.03] * 2, [rows[0] - 0.4, rows[-1] + 0.4], transform=ax.get_yaxis_transform(),
                    color=MONKEY[m], lw=1.2, clip_on=False, solid_capstyle="butt")
            ax.annotate(f"{m}\n(n = {len(rows)})", xy=(-0.03, (rows[0] + rows[-1]) / 2),
                        xycoords=ax.get_yaxis_transform(), xytext=(-3, 0), textcoords="offset points",
                        ha="right", va="center", fontsize=5.5, color=MONKEY[m], linespacing=1.0)
        ax.set_ylabel("Sessions (by date)", labelpad=34)
    ax.set_xticks(range(len(row_name)), ["Movement" if c == "movement" else n for c, n in zip(row_class, row_name)],
                  rotation=40, ha="right", rotation_mode="anchor")
    for lab, cls in zip(ax.get_xticklabels(), row_class):
        lab.set_color(_class_text(cls))
    ax.tick_params(length=0)
    for j in range(len(row_name)):                      # 2 pt above the matrix, clear of the row labels
        ax.annotate(f"{any_sel[:, j].sum()}/{len(sessions)}", xy=(j, 1), xycoords=("data", "axes fraction"),
                    xytext=(0, 2), textcoords="offset points", ha="center", va="bottom", fontsize=5)
    ax.annotate("Sessions with a\nselective unit", xy=(0, 1), xycoords="axes fraction", xytext=(-3, 2),
                textcoords="offset points", ha="right", va="bottom", fontsize=5, color="grey", linespacing=1.0)
    _colorbar(ax, "Selective units (%)", ticks=[0, 50, 100])
    _letter_at(ax, "c", 0.035)

    # d: overlap of the task classes, pooled over all units (UpSet), and the movement-selective count
    sub = GridSpecFromSubplotSpec(2, 1, subplot_spec=gs2[0, 1], height_ratios=[2.2, 1], hspace=0.08)
    ax = fig.add_subplot(sub[0])
    style_b(ax)
    classes = np.concatenate([np.asarray(d["selectivity"]["classes"], bool) for d in sessions], axis=1)
    overlap = class_overlap(classes)
    n_total = classes.shape[1]
    combos = list(overlap)
    x_mov = len(combos) + 0.8
    for x, key in enumerate(combos):
        members = [] if key == "none" else key.split("+")
        colour = CLASS[members[0]] if len(members) == 1 else "#C9C9C9" if key == "none" else "#4D4D4D"
        ax.bar(x, overlap[key], width=0.65, color=colour, lw=0)
        ax.text(x, overlap[key], f"{overlap[key]}", ha="center", va="bottom", fontsize=5)
    ax.bar(x_mov, classes[0].sum(), width=0.65, color=CLASS["movement"], lw=0)
    ax.text(x_mov, classes[0].sum(), f"{classes[0].sum()}", ha="center", va="bottom", fontsize=5)
    ax.axvline(len(combos) - 0.1, color="lightgrey", lw=0.5)
    ax.set_xlim(-0.6, x_mov + 0.6)
    ax.set_xticks([])
    ax.spines["bottom"].set_visible(False)
    ax.set_ylabel("Units")
    ax.set_title(f"Mixed selective (≥ 2 task classes): {100 * mixed_fraction(classes):.0f}% of {n_total} units",
                 loc="left", fontsize=5.5, pad=4)
    panel_letter(ax, "d", dx=-0.16)
    dots = fig.add_subplot(sub[1], sharex=ax)
    for x, key in enumerate(combos):
        members = [] if key == "none" else key.split("+")
        ys = [2 - k for k, c in enumerate(_TASK_CLASSES) if c in members]
        if len(ys) > 1:
            dots.plot([x, x], [min(ys), max(ys)], color="#4D4D4D", lw=0.8, zorder=1)
        for k, c in enumerate(_TASK_CLASSES):
            dots.scatter(x, 2 - k, s=9, color=CLASS[c] if c in members else "#E3E3E3", lw=0, zorder=2)
    dots.text(len(combos) - 1, -0.95, "none", ha="center", va="center", fontsize=5, color="grey")
    dots.text(x_mov, 1, "Movement\n(x, y, d,\nmotion)", ha="center", va="center", fontsize=5,
              color=_class_text("movement"), linespacing=1.0)
    dots.set_yticks([2, 1, 0], [_CLASS_NAME[c] for c in _TASK_CLASSES])
    for lab, c in zip(dots.get_yticklabels(), _TASK_CLASSES):
        lab.set_color(_class_text(c))
    dots.set_ylim(-1.4, 2.5)
    dots.tick_params(length=0)
    dots.set_xticks([])
    for sp in dots.spines.values():
        sp.set_visible(False)

    # e: example session, variable x unit effect sizes; non-significant cells grey, units sorted by class
    gs3 = GridSpec(1, 1, figure=fig, left=0.135, right=0.9, top=0.2, bottom=0.05)
    ax = fig.add_subplot(gs3[0, 0])
    _panel_selectivity_matrix(ax, ex)
    ax.set_title(f"Example session: {_session_title(ex['name'])}; grey: not selective", loc="left",
                 fontweight="bold", pad=4)
    _letter_at(ax, "e", 0.035)
    return fig


# ----- paper figure 3 (data and task) and the per-session galleries -----
_TRIALS_MISSING = "cleaned trials not exported"
_TASK_VAR_CLASS = {"tslp": "reward_prediction", "tunp": "action_planning", "rew_ratio": "reward_prediction"}


def _task_var(tr: dict, name: str) -> np.ndarray:
    return np.asarray(tr["task_vars"], float)[:, list(tr["task_var_names"]).index(name)]


def _panel_press_heatmap(fig, ax, d: dict, tr: dict, title: str | None = None) -> None:
    """Units x time heatmap of the trial-averaged rate, z-scored per unit, units sorted by peak time. The default
    title names the session as Fig. 3's example."""
    rate = np.asarray(tr["spikes"], float).mean(axis=0) / BIN_WIDTH                   # (units, bins)
    sd = rate.std(axis=1, keepdims=True)
    z = (rate - rate.mean(axis=1, keepdims=True)) / np.where(sd > 0, sd, 1)
    z = z[np.argsort(np.argmax(z, axis=1), kind="stable")]
    lim = np.percentile(np.abs(z), 99)
    U = len(z)
    ax.set_label("fig3b")
    ax.imshow(z, cmap="coolwarm", vmin=-lim, vmax=lim, aspect="auto", interpolation="nearest",
              extent=(BIN_TIMES[0] - 0.1, BIN_TIMES[-1] + 0.1, U + 0.5, 0.5))
    ax.axvline(0, color="black", lw=0.4, ls=(0, (2, 2)))
    for sp in ax.spines.values():
        sp.set_visible(False)
    ax.set_xticks([-2, -1, 0, 1, 2])
    ax.set_yticks([1, U])
    ax.set_xlabel("Time from press (s)")
    ax.set_ylabel("Unit (sorted by peak time)")
    if title is None:
        title = f"Example session: {_session_title(d['name'])} ({U} units)"
    ax.set_title(title, loc="left", fontweight="bold", pad=4)
    _colorbar(ax, "Rate (z-score)", ticks=[-np.floor(lim), 0, np.floor(lim)], fmt="{:.0f}")


def _panel_task_variables(fig, cell, tr: dict) -> list:
    """Three task-variable distributions and P(switch) after rewarded vs unrewarded presses."""
    sub = GridSpecFromSubplotSpec(1, 4, subplot_spec=cell, wspace=0.55, width_ratios=[1, 1, 1, 1.05])
    axes = []
    labels = {"tslp": "Time since last\npress (s)", "tunp": "Time until next\npress (s)", "rew_ratio": "Reward ratio\n"}
    for j, name in enumerate(("tslp", "tunp", "rew_ratio")):
        ax = fig.add_subplot(sub[0, j])
        v = _task_var(tr, name)
        v = v[np.isfinite(v)]
        hi = np.percentile(v, 99)
        ax.hist(v[v <= hi], bins=25, color=CLASS[_TASK_VAR_CLASS[name]], lw=0)
        ax.set_xlabel(labels[name])
        ax.set_ylabel("Trials" if j == 0 else "")
        ax.locator_params(axis="both", nbins=4)
        axes.append(ax)
    ax = fig.add_subplot(sub[0, 3])
    rew, switch = _task_var(tr, "rew") > 0.5, _task_var(tr, "choice") > 0.5
    for k, (mask, label, colour) in enumerate(((rew, "Rewarded", CLASS["reward_outcome"]),
                                                (~rew, "Unrewarded", "#C9C9C9"))):
        p = switch[mask].mean() if mask.any() else np.nan
        ax.bar(k, 0 if np.isnan(p) else p, color=colour, width=0.65, lw=0)
        ax.text(k, 0 if np.isnan(p) else p, "n/a" if np.isnan(p) else f"{p:.2f}", ha="center", va="bottom", fontsize=5)
        ax.text(k, -0.04, f"n = {int(mask.sum())}", ha="center", va="top", fontsize=5, color="grey",
                transform=ax.get_xaxis_transform())
    ax.set_xticks([0, 1], ["Rewarded", "Not\nrewarded"], fontsize=5)
    ax.set_xlim(-0.6, 1.6)
    ax.tick_params(axis="x", length=0, pad=9)
    ax.set_ylim(0, 1.1)
    ax.set_ylabel("P(switch box)")
    axes.append(ax)
    return axes


def figure_3(data: dict, trials: dict, group: str, example: str | None = None):
    """Fig. 3: data and task, 183 x 140 mm, panels a-e. b, c and e need the cleaned trials (`trials` maps session
    names to load_trials results or None); without them the panel is a placeholder."""
    set_paper_style()
    sessions = _group_sessions(data, group)
    ex = data[example or EXAMPLE[group]]
    ex_trials = trials.get(ex["name"])
    fig = new_figure(183, 125)
    left, right = 0.09, 0.96

    # a: arena and task schematic (hand-drawn later); b: example session heatmap
    gs = GridSpec(1, 2, figure=fig, left=left, right=right, top=0.93, bottom=0.67, wspace=0.28,
                  width_ratios=[1.1, 1])
    ax = fig.add_subplot(gs[0, 0])
    panel_placeholder(ax, "arena and task schematic")
    _letter_at(ax, "a", 0.035)
    ax = fig.add_subplot(gs[0, 1])
    if ex_trials is None:
        panel_placeholder(ax, _TRIALS_MISSING)
    else:
        _panel_press_heatmap(fig, ax, ex, ex_trials)
    _letter_at(ax, "b", 0.52)

    # c: task variables of the example session
    cell = GridSpec(1, 1, figure=fig, left=left, right=right, top=0.49, bottom=0.355)[0, 0]
    if ex_trials is None:
        ax = fig.add_subplot(cell)
        panel_placeholder(ax, _TRIALS_MISSING)
        axes_c = [ax]
    else:
        axes_c = _panel_task_variables(fig, cell, ex_trials)
        fig.text(left, 0.535, f"Example session: {_session_title(ex['name'])}", ha="left", va="center",
                 fontsize=6, fontweight="bold")
    _letter_at(axes_c[0], "c", 0.035, 0.52 if ex_trials is not None else None)

    gs = GridSpec(1, 2, figure=fig, left=left, right=right, top=0.22, bottom=0.08, wspace=0.28)
    # d: units vs trials per session
    ax = fig.add_subplot(gs[0, 0])
    style_b(ax)
    for d in sessions:
        _session_dot(ax, d["n_units"], d["n_trials_valid"], d["monkey"], d["n_units"])
    monkeys = [m for m in ("Tony", "Gin") if any(d["monkey"] == m for d in sessions)]
    for i, m in enumerate(monkeys):
        mine = [d for d in sessions if d["monkey"] == m]
        ax.text(0.02, 0.98 - 0.13 * i, f"{m}: {sum(d['n_units'] for d in mine)} units, "
                f"{sum(d['n_trials_valid'] for d in mine)} trials", transform=ax.transAxes, ha="left", va="top",
                color=MONKEY[m], fontsize=5.5)
    ax.set_ylim(0, None)
    ax.set_xlabel("Units per session")
    ax.set_ylabel("Trials per session")
    ax.set_title(_sessions_title(sessions), loc="left", fontweight="bold", pad=4)
    ax.margins(x=0.08)
    _letter_at(ax, "d", 0.035, 0.25)

    # e: press-aligned PSTH of all units, median and IQR across units, per monkey
    ax = fig.add_subplot(gs[0, 1])
    drawn = False
    for m in monkeys:
        rates = [np.asarray(trials[d["name"]]["spikes"], float).mean(axis=0) / BIN_WIDTH
                 for d in sessions if d["monkey"] == m and trials.get(d["name"]) is not None]
        if not rates:
            continue
        r = np.concatenate(rates)
        q1, med, q3 = np.percentile(r, [25, 50, 75], axis=0)
        ax.fill_between(BIN_TIMES, q1, q3, color=MONKEY[m], alpha=0.25, lw=0)
        ax.plot(BIN_TIMES, med, color=MONKEY[m], lw=1.2, label=f"{m} (n = {len(rates)} sessions, {len(r)} units)")
        drawn = True
    if drawn:
        ax.axvline(0, color="grey", lw=0.4, ls=(0, (2, 2)), zorder=0)
        ax.set_xlim(BIN_TIMES[0], BIN_TIMES[-1])
        ax.set_ylim(0, 1.5 * ax.get_ylim()[1])           # headroom: the legend sits above the curves
        ax.set_xlabel("Time from press (s)")
        ax.set_ylabel("Firing rate (spikes s$^{-1}$)")
        ax.legend(loc="upper left", title="median and IQR across units", title_fontsize=5, alignment="left")
    else:
        panel_placeholder(ax, _TRIALS_MISSING)
    _letter_at(ax, "e", 0.52, 0.25)
    return fig


def session_gallery(d: dict, trials: dict | None):
    """One page per session with the single-session panels of Figs 3-7: example traces and the two unit scatters, the
    shared-correlation matrix, the selectivity matrix and the SHAP maps when the session has selectivity results,
    and, when its cleaned trials are exported (`trials` from load_trials, else None), the activity around the press
    and the task variables of Fig. 3b-c."""
    set_paper_style()
    has_sel = d["selectivity"] is not None
    base = 163 if has_sel else 113
    height = base + (50 if trials is not None else 0)
    fig = new_figure(183, height)

    def frac(mm_from_top: float) -> float:
        return 1 - mm_from_top / height

    fig.text(0.02, frac(4), f"{_session_title(d['name'])} ({d['n_units']} units)", ha="left", va="center",
             fontsize=7, fontweight="bold")
    gs = GridSpec(1, 3, figure=fig, left=0.065, right=0.955, top=frac(17), bottom=frac(57), wspace=0.42,
                  width_ratios=[1.25, 1, 1])
    _panel_example_traces(fig, gs[0, 0], d, "mean", "mean_cov", letter_dx=-0.16)
    for a in fig.axes:
        if a.get_title(loc="left").startswith("Example session"):
            a.set_title("One held-out trial", loc="left", pad=11, fontweight="bold")
    for j, (x_model, y_model, flags, better_y, better_x, letter) in enumerate((
            ("baseline", "mean", "improved_mean", "task mean better", "PSTH better", "b"),
            ("mean", "mean_cov", "improved", "mean + shared better", "task mean better", "c"))):
        ax = fig.add_subplot(gs[0, 1 + j])
        _panel_model_scatter(ax, [d], d, "all", False, x_model, y_model, flags, better_y, better_x)
        panel_letter(ax, letter, dx=-0.24)
    ax = fig.add_subplot(GridSpec(1, 1, figure=fig, left=0.085, right=0.255, top=frac(69), bottom=frac(106))[0, 0])
    if d["shared"] is None:
        panel_placeholder(ax, "No shared model")
    else:
        panel_matrix(ax, d["shared"]["corr"], cluster=True, colorbar_label="Learned shared correlation")
        ax.set_xlabel(f"Unit (n = {d['shared']['corr'].shape[0]}, clustered)")
        ax.set_ylabel("Unit")
    _letter_at(ax, "d", 0.035)
    if has_sel:
        ax = fig.add_subplot(GridSpec(1, 1, figure=fig, left=0.5, right=0.9, top=frac(69), bottom=frac(96))[0, 0])
        _panel_selectivity_matrix(ax, d)
        ax.set_title("Selectivity; grey: not selective", loc="left", fontweight="bold", pad=4)
        _letter_at(ax, "e", 0.31)
        cell = GridSpec(1, 1, figure=fig, left=0.075, right=0.915, top=frac(123), bottom=frac(150))[0, 0]
        _panel_shap_maps(fig, cell, d, letter_xy=(0.035, frac(110)), letter="f")
    if trials is not None:
        # Fig. 3b-c for this session: activity around the press, task variables and switching
        first, second = ("g", "h") if has_sel else ("e", "f")
        ax = fig.add_subplot(GridSpec(1, 1, figure=fig, left=0.085, right=0.29, top=frac(base + 10),
                                      bottom=frac(base + 42))[0, 0])
        _panel_press_heatmap(fig, ax, d, trials, title="Activity around the press")
        _letter_at(ax, first, 0.035)
        cell = GridSpec(1, 1, figure=fig, left=0.42, right=0.955, top=frac(base + 14), bottom=frac(base + 38))[0, 0]
        axes = _panel_task_variables(fig, cell, trials)
        axes[0].set_title("Task variables and switching", loc="left", fontweight="bold", pad=4)
        _letter_at(axes[0], second, 0.375)
    return fig


# ----- paper figures 1 and 2 (synthetic validation) and the synthetic supplementary figures -----
import warnings

from matplotlib import patheffects

_SYNTH_SHARED = ("Baseline / Shared", "Conditional / Shared")
# five models: the mean sets the hue as in Figs 4-5 (Baseline = PSTH grey, Conditional = task-mean blue); the shared
# covariance darkens it (Baseline / Shared dark grey, Conditional / Shared dark blue); Zero is an open grey circle
_SYNTH_COLOUR = {"Zero / Identity": "white", "Baseline / Identity": MODEL["baseline"], "Baseline / Shared": "#7A7A7A",
                 "Conditional / Identity": MODEL["mean"], "Conditional / Shared": "#1F4E79"}
_SYNTH_EDGE = {"Zero / Identity": "#7A7A7A"}
_SYNTH_SHORT = {"Zero / Identity": "Zero / Id.", "Baseline / Identity": "Base. / Id.",
                "Baseline / Shared": "Base. / Sh.", "Conditional / Identity": "Cond. / Id.",
                "Conditional / Shared": "Cond. / Sh."}
_DATASET_CAPTION = ("Constant rate", "PSTH", "Task tuning", "Hidden variable", "Recorded residual covariance",
                    "Designed block covariance")
_SYNTH_METRIC_NAME = {"correlation": "Correlation", "r2": "R²", "mse": "MSE"}
_SYNTH_EXAMPLE_TRIAL = 0          # Fig. 1b trial, as RASTER_TRIAL in R/fig1_datasets.R
_PAIRWISE_THRESHOLD = {"pearson": 0.015, "pearson_pooled": 0.015, "r2": 0.01, "mse": 0.01}  # plot_statistics_heatmap
_PAIRWISE_ORDER = ("Zero / Identity", "Baseline / Identity", "Conditional / Identity", "Baseline / Shared",
                   "Conditional / Shared")                        # identity models first, as the earlier supplement
# Fig. 1e comparisons (model, reference) per dataset: the notebook's COMPARISON_CONFIG
_SYNTH_COMPARISONS = {
    "step1": (("Baseline / Identity", "Zero / Identity"),),
    "step2": (("Baseline / Identity", "Zero / Identity"), ("Conditional / Identity", "Baseline / Identity")),
    "step3": (("Conditional / Identity", "Baseline / Identity"), ("Conditional / Shared", "Conditional / Identity")),
    "step4": (("Conditional / Shared", "Conditional / Identity"), ("Baseline / Shared", "Conditional / Identity"),
              ("Conditional / Shared", "Baseline / Shared")),
    "step5": (("Conditional / Shared", "Conditional / Identity"), ("Conditional / Shared", "Baseline / Shared")),
    "step6": (("Conditional / Shared", "Conditional / Identity"), ("Conditional / Shared", "Baseline / Shared")),
}
# better / worse as the pairwise-test colours (coolwarm ends: red = first model better)
_IMPROVED_COLOUR = {"better": "#B40426", "ns": "#DDDDDD", "worse": "#3B4CC0"}
_COOLWARM_BLANK = mpl.colormaps["coolwarm"].with_extremes(bad="white")
_WHITE_EDGE = [patheffects.withStroke(linewidth=1.6, foreground="white")]


def _fold_pairwise_tests(values: dict, models, metric: str) -> dict:
    """Every model pair compared on the 10 fold means, as plot_statistics_heatmap: a difference below the metric's
    threshold is "no difference" (not tested); otherwise a two-sided Wilcoxon over folds, BH-FDR over the tested
    pairs. Returns "advantage" (M, M) of the row model (positive = row better), "nd" (M, M) and "p_adj" (M, M)."""
    n = len(models)
    delta, p_raw = np.zeros((n, n)), np.full((n, n), np.nan)
    nd = np.zeros((n, n), bool)
    for i in range(n):
        for j in range(n):
            if i == j:
                continue
            a, b = np.asarray(values[models[i]], float), np.asarray(values[models[j]], float)
            ok = np.isfinite(a) & np.isfinite(b)
            a, b = a[ok], b[ok]
            if len(a) < 5:
                continue
            if abs(a.mean() - b.mean()) < _PAIRWISE_THRESHOLD[metric]:
                nd[i, j] = True
                continue
            delta[i, j] = a.mean() - b.mean()
            if i > j:
                try:
                    p_raw[i, j] = 1.0 if np.all(a == b) else stats.wilcoxon(a, b, alternative="two-sided")[1]
                except ValueError:
                    pass
    lower = np.tril(np.ones((n, n), bool), k=-1)
    vec = p_raw[lower]
    ok = np.isfinite(vec)
    if ok.any():
        vec[ok] = multipletests(vec[ok], alpha=0.05, method="fdr_bh")[1]
    p_adj = np.full((n, n), np.nan)
    p_adj[lower] = vec
    p_adj = np.where(lower, p_adj, p_adj.T)
    return {"advantage": (-1 if metric == "mse" else 1) * delta, "nd": nd, "p_adj": p_adj}


def synthetic_figure_data() -> dict:
    """Everything Figs 1, 2 and the synthetic supplement draw, from src.paper_synthetic and the notebook's metric
    caches (a few minutes). Nothing is written to disk.

    Keys: steps, models, bin_times; example {fold, trial, z: {step: (N, K)}}; tuning (paper_synthetic.tuning_maps);
    fold_correlation {step: {model: (10,)}}; improved {metric: {step: (M, M) fraction of units improved by the row
    model over the column model, paper_synthetic.improved_fraction; NaN diagonal}}; notebook_fold_means {metric:
    {step: {model: (10,)}}} for pearson, pearson_pooled, r2, mse: the notebook's per-fold MEAN over all units (and
    trials), deliberately not fold_metric's median, because the pairwise tests reproduce the notebook on it;
    pairwise_tests {metric: {step: _fold_pairwise_tests}};
    attribution (ensemble); shared_fraction {step: {shared model: (10,)}}; covariance {step 4-6: (truth, learned)
    (N, N)}; bin_covariance (truth, learned) (K, K) of dataset 6; cov_parameters {step: {shared model: dict}};
    training {step: {model: {train, valid}}} (loss per epoch, fold 10)."""
    from src import paper_synthetic as ps
    prep = ps.prepare()
    datasets = ps.generate_all(prep)
    results = ps.load_results()
    steps, models = ps.STEPS, ps.MODEL_LABELS

    # the fold that holds the example trial out
    blocks = ps.fold_trial_indices(len(prep["task_vars"]))
    trial = _SYNTH_EXAMPLE_TRIAL
    fold = next(k for k, b in enumerate(blocks) if trial in b)          # the fold that holds the trial out

    # % of units improved (paper_synthetic.improved_fraction: the notebook's plot_model_metric_improvement)
    improved = {}
    for metric in ("correlation", "r2", "mse"):
        improved[metric] = {}
        for s in steps:
            P = np.full((len(models), len(models)), np.nan)
            for i, better in enumerate(models):
                for j, base in enumerate(models):
                    if i != j:
                        P[i, j] = ps.improved_fraction(results, s, base, better, metric)
            improved[metric][s] = P

    # pairwise tests as the notebook's plot_statistics_heatmap calls: it pairs on a column named 'unit' that holds
    # the FOLD index (df_units_all: one row per fold, np.nanmean(fm[...]) over all units and trials; pooled r:
    # mean over units per fold, fold renamed to 'unit'), so every metric is tested on the 10 fold means
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)  # all-NaN folds (Zero / Identity correlation)
        fold_means = {metric: {s: {m: np.array([np.nanmean(np.asarray(f[key], float)) for f in results[s][m]])
                                   for m in models} for s in steps}
                      for metric, key in (("pearson", "corr"), ("r2", "r2"), ("mse", "mse"))}
    pooled_r = (pd.read_csv(ps.ROOT / "metrics_csv" / "synthetic" / "pearson_across_trials_others.csv")
                .groupby(["step", "model_label", "fold"])["pearson_pooled"].mean())
    fold_means["pearson_pooled"] = {s: {m: pooled_r.loc[(s, m)].sort_index().to_numpy() for m in models}
                                    for s in steps}
    pairwise_tests = {metric: {s: _fold_pairwise_tests(fold_means[metric][s], models, metric) for s in steps}
                      for metric in fold_means}

    training = {}
    for s in steps:
        training[s] = {}
        for m in models:
            cbs = torch.load(ps.checkpoint_path(s, m, ps.N_FOLDS - 1), map_location="cpu",
                             weights_only=False).get("callbacks", {})
            h = next((v["history"] for k, v in cbs.items() if "History" in k), {})
            training[s][m] = {"train": np.asarray(h.get("train_loss_epoch", []), float),
                              "valid": np.asarray(h.get("valid_loss_epoch", []), float)}

    return {
        "steps": steps, "models": models, "bin_times": np.asarray(prep["bin_times"], float),
        "example": {"fold": fold, "trial": trial, "z": ps.example_trial(datasets, trial)},
        "tuning": ps.tuning_maps(prep, datasets),
        "fold_correlation": {s: {m: ps.fold_metric(results, s, m) for m in models} for s in steps},
        "improved": improved, "notebook_fold_means": fold_means, "pairwise_tests": pairwise_tests,
        "attribution": ps.attribution_recovery(ensemble=True),
        "shared_fraction": {s: {m: ps.shared_fraction(s, m) for m in _SYNTH_SHARED} for s in steps},
        "covariance": {s: ps.covariance_pair(s) for s in ("step4", "step5", "step6")},
        "bin_covariance": ps.bin_covariance_pair("step6", "Conditional / Shared"),
        "cov_parameters": {s: {m: ps.cov_parameters(s, m) for m in _SYNTH_SHARED} for s in steps},
        "training": training,
    }


def _dataset_title(synth: dict, step: str) -> str:
    return f"Dataset {synth['steps'].index(step) + 1}"


def _synth_dot(ax, x, y, model: str, s: float = 5, z: int = 2) -> None:
    ax.scatter(x, y, s=s, color=_SYNTH_COLOUR[model], edgecolor=_SYNTH_EDGE.get(model, "white"), lw=0.3, zorder=z)


def _synth_handles(models) -> list:
    return [Line2D([], [], ls="", marker="o", ms=3.2, color=_SYNTH_COLOUR[m],
                   markeredgecolor=_SYNTH_EDGE.get(m, _SYNTH_COLOUR[m]), markeredgewidth=0.5, label=m)
            for m in models]


def _off_diagonal(M) -> np.ndarray:
    M = np.asarray(M, float)
    return M[~np.eye(len(M), dtype=bool)]


def _image(ax, M, lim: float, extent=None, cmap=_COOLWARM_BLANK, label: str | None = None) -> None:
    """Matrix on a symmetric scale +-lim, no frame and no ticks."""
    ax.imshow(M, cmap=cmap, vmin=-lim, vmax=lim, interpolation="nearest", aspect="auto", extent=extent)
    ax.set_xticks([])
    ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_visible(False)
    if label is not None:
        ax.set_label(label)


def _map_axes(ax, t_ticks: bool) -> None:
    """Unit x time map axes: dashed press line, no frame, time ticks with or without labels."""
    ax.axvline(0, color="black", lw=0.4, ls=(0, (2, 2)))
    ax.set_xticks([-2, 0, 2], ["−2", "0", "2"] if t_ticks else [])
    ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_visible(False)


def figure_1(synth: dict):
    """Fig. 1: the six synthetic datasets and recovery of the mean, 183 x 240 mm, panels a-f."""
    set_paper_style()
    steps, models = synth["steps"], synth["models"]
    t = synth["bin_times"]
    ext = (t[0] - 0.1, t[-1] + 0.1)
    H = 240
    fig = new_figure(183, H)

    def y(mm: float) -> float:                         # figure y of a distance from the top, in mm
        return 1 - mm / H

    # a: schematic; b: one held-out trial of every dataset, activity above each unit's mean (z-score, as the
    # earlier version of this figure), units in generator order
    gs = GridSpec(1, 7, figure=fig, left=0.035, right=0.915, top=y(20), bottom=y(53), wspace=0.18,
                  width_ratios=[1.3] + [1] * 6)
    ax = fig.add_subplot(gs[0, 0])
    panel_placeholder(ax, "model schematic")
    _letter_at(ax, "a", 0.03, y(9))
    z = synth["example"]["z"]
    axes_b = []
    for j, s in enumerate(steps):
        ax = fig.add_subplot(gs[0, 1 + j])
        N = z[s].shape[0]
        ax.imshow(z[s], cmap="Blues", vmin=0, vmax=3, interpolation="nearest", aspect="auto",
                  extent=(*ext, N + 0.5, 0.5))
        _map_axes(ax, True)
        ax.set_title(f"{_dataset_title(synth, s)}\n{_caption_lines(j)}", fontsize=5.5, pad=3)
        if j == 0:
            ax.set_yticks([1, N])
            ax.set_ylabel("Unit", labelpad=0)
            _letter_at(ax, "b", ax.get_position().x0 - 0.012, y(9))
        axes_b.append(ax)
    _colorbar(axes_b[-1], "Activity above the\nunit's mean (z)", ticks=[0, 1, 2, 3])
    _center_xlabel(axes_b, "Time from press (s)", below_in=0.14)
    fig.text(axes_b[0].get_position().x0, y(3),
             f"One trial (trial {synth['example']['trial'] + 1}, held out in fold {synth['example']['fold'] + 1}), "
             "every unit; same trial and units in all six datasets", ha="left", va="top", fontsize=5.5, color="grey")

    # c: tuning maps (as plot_task_tuning_maps): recorded vs datasets 3-6, one group per variable, units sorted by
    # their mean tuning in the recorded data with the most negative at the bottom
    shown = ["real"] + list(steps[2:])
    n = len(shown)
    gs_c = GridSpec(1, 2 * n + 1, figure=fig, left=0.1, right=0.935, top=y(80), bottom=y(112), wspace=0.15,
                    width_ratios=[1] * n + [0.9] + [1] * n)
    for g, v in enumerate(("tslp", "rew")):
        tm = synth["tuning"][v]
        group = []
        for j, name in enumerate(shown):
            ax = fig.add_subplot(gs_c[0, g * (n + 1) + j])
            M = np.asarray(tm["maps"][name])[tm["order"][::-1]]
            _image(ax, M, tm["vmax"], extent=(*ext, len(M) + 0.5, 0.5))
            _map_axes(ax, j == 0)
            ax.set_title("Recorded\n" if name == "real"
                         else f"{_dataset_title(synth, name)}\nr = {tm['similarity'][name]:.2f}", fontsize=5.5,
                         pad=2)
            group.append(ax)
        tick = np.floor(tm["vmax"] * 100) / 100
        _colorbar(ax, "Tuning r", ticks=[-tick, 0, tick], fmt="{:.2f}")
        _center_xlabel(group, "Time from press (s)", below_in=0.14)
        a0, a1 = group[0].get_position(), group[-1].get_position()
        fig.text((a0.x0 + a1.x1) / 2, y(71), _VAR_NAME[v], ha="center", va="bottom", fontsize=6,
                 fontweight="bold", color=_class_text(_VAR_CLASS[v]))
        if g == 0:
            group[0].set_ylabel("Unit (sorted by\nrecorded tuning)", labelpad=2)
            _letter_at(group[0], "c", 0.03, y(65))
    fig.text(0.1, y(64), "Correlation over trials of each unit's count with the task variable; r: similarity of "
             "the map to the recorded map", ha="left", va="top", fontsize=5.5, color="grey")

    # d: held-out within-trial correlation per dataset, five models, one dot per fold, median bar
    gs_d = GridSpec(1, len(steps), figure=fig, left=0.1, right=0.985, top=y(137), bottom=y(163), wspace=0.12)
    rng = np.random.default_rng(0)
    axes_d = []
    for i, s in enumerate(steps):
        ax = fig.add_subplot(gs_d[0, i], sharey=axes_d[0] if axes_d else None)
        style_b(ax)
        for j, m in enumerate(models):
            v = np.asarray(synth["fold_correlation"][s][m], float)
            _synth_dot(ax, j + rng.uniform(-0.13, 0.13, len(v)), v, m, s=5)
            ax.plot([j - 0.32, j + 0.32], [np.nanmedian(v)] * 2, color="black", lw=0.9, zorder=3,
                    solid_capstyle="butt", path_effects=_WHITE_EDGE)
        ax.set_xticks([])
        ax.spines["bottom"].set_visible(False)
        ax.set_xlim(-0.6, len(models) - 0.4)
        ax.axhline(0, color="lightgrey", lw=0.4, zorder=0)
        ax.set_title(_dataset_title(synth, s), fontsize=5.5, pad=2)
        if i:
            ax.tick_params(labelleft=False)
        axes_d.append(ax)
    axes_d[0].set_ylabel("Held-out within-trial\ncorrelation\n(median over units)")
    axes_d[0].legend(handles=_synth_handles(models) + [Line2D([], [], color="black", lw=0.9,
                                                              label="median of 10 folds")],
                     loc="lower left", bbox_to_anchor=(0, 1.2), ncol=6, columnspacing=1.0, handletextpad=0.1)
    _letter_at(axes_d[0], "d", 0.03, y(127))

    # e: per-unit improvement for the notebook's comparisons (COMPARISON_CONFIG), R² and MSE: share of units
    # significantly better, not significant, significantly worse (Wilcoxon over all held-out trials, BH-FDR)
    comps = [(s, model, ref) for s, pairs in _SYNTH_COMPARISONS.items() for model, ref in pairs]
    ypos, yy, prev = [], 0.0, None
    for s, _, _ in comps:
        yy += 1.0 + (0.6 if prev is not None and s != prev else 0.0)
        ypos.append(yy)
        prev = s
    gs_e = GridSpec(1, 2, figure=fig, left=0.215, right=0.48, top=y(186), bottom=y(226), wspace=0.25)
    axes_e = []
    for k, metric in enumerate(("r2", "mse")):
        ax = fig.add_subplot(gs_e[0, k])
        style_b(ax)
        for yv, (s, model, ref) in zip(ypos, comps):
            i, j = models.index(model), models.index(ref)
            better, worse = 100 * synth["improved"][metric][s][i, j], 100 * synth["improved"][metric][s][j, i]
            for left, width, colour in ((0, better, _IMPROVED_COLOUR["better"]),
                                        (better, 100 - better - worse, _IMPROVED_COLOUR["ns"]),
                                        (100 - worse, worse, _IMPROVED_COLOUR["worse"])):
                ax.barh(yv, width, left=left, height=0.8, color=colour, lw=0)
            ax.text(2, yv, f"{better:.0f}", ha="left", va="center", fontsize=4.8,
                    color="white" if better > 12 else "black")
        ax.set_ylim(ypos[-1] + 0.7, ypos[0] - 0.7)
        ax.set_xlim(0, 100)
        ax.set_xticks([0, 50, 100])
        ax.set_yticks(ypos, [f"{_SYNTH_SHORT[m]} vs {_SYNTH_SHORT[r]}" for _, m, r in comps] if k == 0 else [],
                      fontsize=5)
        ax.tick_params(axis="y", length=0)
        ax.spines["left"].set_visible(False)
        ax.set_title(_SYNTH_METRIC_NAME[metric], fontsize=6, pad=2, fontweight="bold")
        axes_e.append(ax)
    _center_xlabel(axes_e, "Units (%)", below_in=0.17)
    to_fig = mpl.transforms.blended_transform_factory(fig.transFigure, axes_e[0].transData)
    for s in _SYNTH_COMPARISONS:
        rows = [yv for yv, c in zip(ypos, comps) if c[0] == s]
        axes_e[0].text(0.03, np.mean(rows), _dataset_title(synth, s), transform=to_fig, ha="left", va="center",
                       fontsize=5.5, fontweight="bold")
    handles = [mpl.patches.Patch(color=_IMPROVED_COLOUR[k], label=n) for k, n in
               (("better", "Significantly better"), ("ns", "Not significant"), ("worse", "Significantly worse"))]
    fig.legend(handles=handles, loc="center left", bbox_to_anchor=(0.03, y(236)), ncol=3, columnspacing=1.0,
               handlelength=1.0)
    fig.text(0.03, y(180), "First model vs second, per unit: Wilcoxon over all held-out trials,\nBH-FDR over "
             "units; number: % of units significantly better", ha="left", va="center", fontsize=5.5, color="grey")
    _letter_at(axes_e[0], "e", 0.03, y(173))

    # f: attribution recovery, dataset 3: exact vs model mean |SHAP| maps and every SHAP value, one row per variable
    gs_f = GridSpec(2, 2, figure=fig, left=0.565, right=0.79, top=y(186), bottom=y(226), wspace=0.15, hspace=0.45)
    gs_fs = GridSpec(2, 1, figure=fig, left=0.885, right=0.985, top=y(186), bottom=y(226), hspace=0.45)
    att = synth["attribution"]
    for r, v in enumerate(("tslp", "rew")):
        colour = CLASS[_VAR_CLASS[v]]
        # as the earlier version of this figure: units sorted by the true effect (largest on top), both maps
        # scaled to the generator's maximum, pattern r printed on the model map
        exact, model = np.asarray(att[v]["exact_map"]).T, np.asarray(att[v]["model_map"]).T     # (N, K)
        order = np.argsort(exact.mean(axis=1))[::-1]
        vmax = float(exact.max())
        for j, (M, head) in enumerate(zip((exact, model), ("Exact (generator)", "Model (100 refits)"))):
            ax = fig.add_subplot(gs_f[r, j])
            ax.imshow(M[order] / vmax, cmap=_SEQUENTIAL, vmin=0, vmax=1, aspect="auto", interpolation="nearest",
                      extent=(*ext, len(M) + 0.5, 0.5))
            _map_axes(ax, r == 1)
            if r == 0:
                ax.set_title(head, fontsize=5.5, pad=2)
            if j == 0:
                ax.set_ylabel(_VAR_NAME[v].replace("since ", "since\n"), color=_class_text(_VAR_CLASS[v]),
                              labelpad=2)
                first = ax
            else:
                ax.text(0.03, 0.03, f"pattern r = {att[v]['pattern_r']:.2f}", transform=ax.transAxes, ha="left",
                        va="bottom", fontsize=4.8, bbox=dict(facecolor="white", edgecolor="none", pad=0.5, alpha=0.8))
                _colorbar(ax, "Mean |SHAP|\n÷ exact max", ticks=[0, 0.5, 1], fmt="{:g}")
                fig.axes[-1].yaxis.label.set_size(5)
        if r == 0:
            _letter_at(first, "f", 0.535, y(173))
        else:
            _center_xlabel([first, ax], "Time from press (s)", below_in=0.14)
        # every value as a 2-D histogram (log counts), as the earlier version: no overplotting
        ax = fig.add_subplot(gs_fs[r, 0])
        style_b(ax)
        x, yv = np.ravel(att[v]["exact"]), np.ravel(att[v]["model"])
        lo, hi = min(x.min(), yv.min()), max(x.max(), yv.max())
        ax.hist2d(x, yv, bins=60, range=[[lo, hi], [lo, hi]], norm=mpl.colors.LogNorm(), rasterized=True,
                  cmap=LinearSegmentedColormap.from_list(v, [mix(colour, 0.15), colour, "black"]))
        ax.plot([lo, hi], [lo, hi], color="grey", lw=0.5, ls=(0, (2, 2)), zorder=3)
        ax.set_xlim(lo, hi)
        ax.set_ylim(lo, hi)
        ax.set_aspect("equal")
        ax.locator_params(nbins=3)
        ax.set_ylabel("Model SHAP", labelpad=1)
        if r == 1:
            ax.set_xlabel("Exact SHAP")
        ax.set_title(f"R² = {att[v]['r2']:.2f}, slope = {att[v]['slope']:.2f}", fontsize=5, pad=2,
                     color=_class_text(_VAR_CLASS[v]))
    fig.text(0.565, y(180), "Dataset 3, held-out trials of fold 1", ha="left", va="center", fontsize=5.5,
             color="grey")
    return fig


_SHARED_FLOOR = 1e-4                # Fig. 2a: shared fractions below this are numerical zeros, drawn on the floor


def _caption_lines(j: int) -> str:
    return _DATASET_CAPTION[j].replace("residual cov", "residual\ncov").replace("block cov", "block\ncov")


def figure_2(synth: dict):
    """Fig. 2: synthetic covariance recovery, 183 x 170 mm, panels a-e."""
    set_paper_style()
    steps = synth["steps"]
    t = synth["bin_times"]
    fig = new_figure(183, 170)

    # a: learned shared variance per dataset under each mean, paired across folds
    ax = fig.add_subplot(GridSpec(1, 1, figure=fig, left=0.085, right=0.33, top=0.92, bottom=0.47)[0, 0])
    style_b(ax)
    raw = np.array([[synth["shared_fraction"][s][m] for m in _SYNTH_SHARED] for s in steps], float)  # (6, 2, 10)
    y = np.maximum(raw, _SHARED_FLOOR)
    rng = np.random.default_rng(0)
    for i in range(len(steps)):
        for k in range(y.shape[2]):
            jit = rng.uniform(-0.04, 0.04)
            ax.plot([i - 0.17 + jit, i + 0.17 + jit], y[i, :, k], color="grey", lw=0.3, alpha=0.6, zorder=1)
            for j, m in enumerate(_SYNTH_SHARED):
                _synth_dot(ax, i + (j - 0.5) * 0.34 + jit, y[i, j, k], m, s=4)
    ax.set_yscale("log")
    ax.set_ylim(_SHARED_FLOOR / 1.8, 1.0)
    ax.set_yticks([1e-4, 1e-3, 1e-2, 1e-1, 1], ["≈ 0", "0.001", "0.01", "0.1", "1"])
    ax.yaxis.set_minor_formatter(mpl.ticker.NullFormatter())
    ax.set_xticks(range(len(steps)), [str(i + 1) for i in range(len(steps))])
    ax.set_xlim(-0.5, len(steps) - 0.5)
    ax.set_xlabel("Dataset")
    ax.set_ylabel("Learned shared variance\n(fraction of total, log scale)")
    tiny = raw[raw < _SHARED_FLOOR]
    if tiny.size:
        ax.text(0.02, 0.0, f"≈ 0: below 0.0001 (at most {tiny.max():.0e}, numerical zero)", transform=ax.transAxes,
                ha="left", va="bottom", fontsize=5, color="grey")
    i3 = steps.index("step3")
    ax.annotate("Baseline mean misses\nthe task tuning:\nspurious shared variance", xy=(i3 - 0.2, np.median(y[i3, 0])),
                xytext=(i3 - 2.5, 0.12), fontsize=5, ha="left", va="center",
                arrowprops=dict(arrowstyle="-|>", lw=0.5, color="black", mutation_scale=5, shrinkB=2))
    ax.legend(handles=_synth_handles(_SYNTH_SHARED), loc="lower left", bbox_to_anchor=(0, 1.0), ncol=2,
              columnspacing=0.8, handletextpad=0.1, title="paired by fold (10 folds)", title_fontsize=5,
              alignment="left")
    _letter_at(ax, "a", 0.03, 0.965)

    # b: truth | learned same-bin unit x unit covariance, datasets 4-6; c: every unit pair, learned vs true
    rows = ("step4", "step5", "step6")
    gs_b = GridSpec(3, 2, figure=fig, left=0.44, right=0.7, top=0.92, bottom=0.42, wspace=0.08, hspace=0.18)
    gs_c = GridSpec(3, 1, figure=fig, left=0.82, right=0.985, top=0.92, bottom=0.42, hspace=0.18)
    for r, s in enumerate(rows):
        truth, learned = (np.array(m, float) for m in synth["covariance"][s])
        for j, M in enumerate((truth, learned)):
            # each matrix scaled to its largest |off-diagonal| value, as plot_covariance_matrix_by_unit and the earlier
            # version of this figure: the learned covariance is several times smaller than the truth (slope in c),
            # and on one scale per row it would be blank
            lim = float(np.abs(_off_diagonal(M)).max())
            ax = fig.add_subplot(gs_b[r, j])
            M = M / lim
            np.fill_diagonal(M, np.nan)
            _image(ax, M, 1.0, label="fig2b")
            ax.set_aspect("equal")
            ax.text(0.98, 0.98, f"±{lim:.2g}", transform=ax.transAxes, ha="right", va="top", fontsize=5,
                    bbox=dict(facecolor="white", edgecolor="none", pad=0.6, alpha=0.8))
            if r == 0:
                ax.set_title(("Ground truth\n(injected noise)", "Learned\n(Conditional / Shared)")[j], fontsize=5.5,
                             pad=3)
            if j == 0:
                ax.set_ylabel(f"{_dataset_title(synth, s)}\n{_caption_lines(steps.index(s))}", labelpad=3)
                if r == 0:
                    _letter_at(ax, "b", 0.4, 0.965)
            elif r == 1:
                _colorbar(ax, "Covariance, scaled to the\n±limit printed in each matrix", ticks=[-1, 0, 1],
                          fmt="{:g}")
        if r == 2:
            ax.text(-0.04, -0.05, "units in generator order; diagonal left blank", transform=ax.transAxes,
                    ha="center", va="top", fontsize=5, color="grey")
        ax = fig.add_subplot(gs_c[r, 0])
        style_b(ax)
        iu = np.triu_indices(len(truth), 1)
        x, yv = truth[iu], learned[iu]
        ax.scatter(x, yv, s=1, lw=0, alpha=0.4, color=_SYNTH_COLOUR["Conditional / Shared"], rasterized=True)
        slope, icept = np.polyfit(x, yv, 1)
        xs = np.array([x.min(), x.max()])
        ax.plot(xs, icept + slope * xs, color="black", lw=0.7)
        ax.axhline(0, color="lightgrey", lw=0.4, zorder=0)
        ax.axvline(0, color="lightgrey", lw=0.4, zorder=0)
        ax.locator_params(nbins=3)
        ax.text(0.03, 0.97, f"r = {np.corrcoef(x, yv)[0, 1]:.2f}\nslope = {slope:.2g}", transform=ax.transAxes,
                ha="left", va="top", fontsize=5)
        if r == 1:
            ax.set_ylabel("Learned covariance")
        if r == 2:
            ax.set_xlabel("True covariance")
        if r == 0:
            ax.set_title("Every unit pair; line: least squares", fontsize=5, color="grey", pad=3)
            _letter_at(ax, "c", 0.745, 0.965)

    # d: dataset 6 time structure, bin x bin covariance averaged over units, and its decay with lag
    gs_d = GridSpec(1, 3, figure=fig, left=0.085, right=0.45, top=0.28, bottom=0.08, wspace=0.6,
                    width_ratios=[1, 1, 1.1])
    ext = (t[0] - 0.1, t[-1] + 0.1, t[-1] + 0.1, t[0] - 0.1)
    profiles = {}
    for j, (M, head) in enumerate(zip(synth["bin_covariance"], ("Ground truth", "Learned (shared)"))):
        M = np.asarray(M, float)
        lim = float(np.abs(M).max())
        ax = fig.add_subplot(gs_d[0, j])
        _image(ax, M, lim, extent=ext)
        ax.set_aspect("equal")
        ax.set_xticks([-2, 0, 2], ["−2", "0", "2"])
        ax.set_title(f"{head}\nscale ±{lim:.2f}", fontsize=5.5, pad=2)
        if j == 0:
            ax.set_yticks([-2, 0, 2], ["−2", "0", "2"])
            ax.set_ylabel("Time (s)")
            _letter_at(ax, "d", 0.03, 0.32)
            first = ax
        profiles[head] = np.array([np.diagonal(M, k).mean() for k in range(len(M))]) / np.diagonal(M).mean()
    _center_xlabel([first, ax], "Time (s)", below_in=0.14)
    ax = fig.add_subplot(gs_d[0, 2])
    style_b(ax)
    lag = np.arange(len(t)) * (t[1] - t[0])
    ax.plot(lag, profiles["Ground truth"], color="grey", lw=1.0, ls=(0, (2, 1.5)), label="Ground truth")
    ax.plot(lag, profiles["Learned (shared)"], color=_SYNTH_COLOUR["Conditional / Shared"], lw=0.9, label="Learned")
    ax.set_xlim(0, 2)
    ax.set_ylim(None, 1.05)
    ax.set_xlabel("Lag (s)")
    ax.set_ylabel("Covariance / lag 0")
    ax.legend(loc="upper right")
    fig.text(0.085, 0.335, "Dataset 6: covariance between time bins, averaged over units", ha="left", va="top",
             fontsize=5.5, color="grey")

    # e: learned latents of Conditional / Shared, length-scale and loading norm, per dataset
    gs_e = GridSpec(1, len(steps), figure=fig, left=0.56, right=0.985, top=0.28, bottom=0.08, wspace=0.12)
    axes_e = []
    bin_width = t[1] - t[0]
    top = max(np.max(synth["cov_parameters"][s]["Conditional / Shared"]["loading_norm"]) for s in steps)
    for i, s in enumerate(steps):
        ax = fig.add_subplot(gs_e[0, i], sharey=axes_e[0] if axes_e else None)
        style_b(ax)
        p = synth["cov_parameters"][s]["Conditional / Shared"]
        ax.scatter(np.asarray(p["length_scales"]) * bin_width, p["loading_norm"], s=5, lw=0.3, edgecolor="white",
                   color=_SYNTH_COLOUR["Conditional / Shared"], zorder=2)
        ax.set_xscale("log")
        ax.set_xlim(0.03, 5)
        ax.set_xticks([0.1, 1], ["0.1", "1"])
        ax.xaxis.set_minor_locator(mpl.ticker.NullLocator())
        ax.set_ylim(-0.04 * top, 1.08 * top)
        ax.set_title(_dataset_title(synth, s), fontsize=5.5, pad=2)
        if i:
            ax.tick_params(labelleft=False)
        axes_e.append(ax)
    axes_e[0].set_ylabel("Loading norm")
    _center_xlabel(axes_e, "Latent length-scale (s)", below_in=0.17)
    fig.text(axes_e[0].get_position().x0, 0.335,
             "Learned latents (Conditional / Shared, fold 10); unused latents sit at 0",
             ha="left", va="top", fontsize=5.5, color="grey")
    _letter_at(axes_e[0], "e", 0.51, 0.32)
    return fig


def _panel_fold_dots(fig, gs, synth: dict, values: dict, ylabel: str, letter: str, letter_y: float,
                     legend: bool) -> None:
    """One small axes per dataset: the five models' fold values (dots) and their median (bar)."""
    steps, models = synth["steps"], synth["models"]
    rng = np.random.default_rng(0)
    axes = []
    for i, s in enumerate(steps):
        ax = fig.add_subplot(gs[0, i], sharey=axes[0] if axes else None)
        style_b(ax)
        for j, m in enumerate(models):
            v = np.asarray(values[s][m], float)
            _synth_dot(ax, j + rng.uniform(-0.12, 0.12, len(v)), v, m, s=4)
            ax.plot([j - 0.3, j + 0.3], [np.nanmedian(v)] * 2, color="black", lw=0.9, zorder=3,
                    path_effects=_WHITE_EDGE)
        ax.set_xticks([])
        ax.spines["bottom"].set_visible(False)
        ax.axhline(0, color="lightgrey", lw=0.4, zorder=0)
        ax.set_xlim(-0.6, len(models) - 0.4)
        ax.set_title(f"{_dataset_title(synth, s)}\n{_caption_lines(i)}", fontsize=5.5, pad=2)
        if i:
            ax.tick_params(labelleft=False)
        axes.append(ax)
    axes[0].set_ylabel(ylabel)
    _letter_at(axes[0], letter, 0.03, letter_y)
    if legend:
        axes[0].legend(handles=_synth_handles(models), loc="upper left", handletextpad=0.1, fontsize=5)


def _supp_performance(synth: dict):
    """Supplementary: within-trial correlation and correlation across trials (pooled r) per fold, five models."""
    fig = new_figure(183, 110)
    _panel_fold_dots(fig, GridSpec(1, 6, figure=fig, left=0.11, right=0.985, top=0.86, bottom=0.6, wspace=0.15),
                     synth, synth["fold_correlation"], "Within-trial correlation\n(median over units,\nper fold)",
                     "a", 0.95, legend=True)
    _panel_fold_dots(fig, GridSpec(1, 6, figure=fig, left=0.11, right=0.985, top=0.36, bottom=0.08, wspace=0.15),
                     synth, synth["notebook_fold_means"]["pearson_pooled"],
                     "Correlation across trials\n(pooled r, mean over\nunits, per fold)", "b", 0.45, legend=False)
    fig.text(0.11, 0.99, "One dot per validation fold, bar: median of the 10 folds", ha="left", va="top",
             fontsize=5.5, color="grey")
    fig.text(0.11, 0.5, "Pooled r: per unit, observed and predicted activity pooled over all validation trials and "
             "bins, so trial-to-trial changes in level count.\nPer fold the mean over units (the value the pairwise "
             "tests use), not the median of panel a.", ha="left", va="top", fontsize=5.5, color="grey",
             linespacing=1.4)
    return fig


def _supp_pairwise(synth: dict):
    """Supplementary: every pair of models compared on the 10 fold means, as the notebook's plot_statistics_heatmap,
    for every dataset and metric; layout of the earlier supp5_pairwise_tests_order_identity_first (identity models
    first, lower triangle: row model vs column model, diagonal grey)."""
    steps, models = synth["steps"], synth["models"]
    names = {"pearson_pooled": "Correlation r\n(across trials)", "r2": "R²", "mse": "MSE"}
    order = [models.index(m) for m in _PAIRWISE_ORDER]
    n = len(order)
    fig = new_figure(183, 150)
    gs = GridSpec(len(names), len(steps), figure=fig, left=0.17, right=0.995, top=0.865, bottom=0.2, wspace=0.06,
                  hspace=0.06)
    diag = np.ma.masked_where(~np.eye(n, dtype=bool), np.ones((n, n)))
    for r, metric in enumerate(names):
        for i, s in enumerate(steps):
            ax = fig.add_subplot(gs[r, i])
            res = synth["pairwise_tests"][metric][s]
            adv = np.asarray(res["advantage"], float)[np.ix_(order, order)]
            nd, p_adj = np.asarray(res["nd"])[np.ix_(order, order)], np.asarray(res["p_adj"])[np.ix_(order, order)]
            lower = np.tril(np.ones((n, n), bool), k=-1)
            lim = np.abs(adv[lower]).max() or 1.0
            ax.imshow(np.where(lower, adv / lim, np.nan), cmap=_COOLWARM_BLANK, vmin=-1, vmax=1,
                      interpolation="nearest")
            ax.imshow(diag, cmap=mpl.colors.ListedColormap(["#D9D9D9"]), interpolation="nearest")
            for a in range(n):
                for b in range(a):
                    p = p_adj[a, b]
                    label = ("=" if nd[a, b] else "n.s." if not np.isfinite(p) or p >= 0.05
                             else "***" if p < 0.001 else "**" if p < 0.01 else "*")
                    ax.text(b, a, label, ha="center", va="center", fontsize=4.5)
            ax.set_xticks(range(n), list(_PAIRWISE_ORDER) if r == len(names) - 1 else [], rotation=90, fontsize=4.8)
            ax.set_yticks(range(n), list(_PAIRWISE_ORDER) if i == 0 else [], fontsize=4.8)
            ax.tick_params(length=0)
            for sp in ax.spines.values():
                sp.set_visible(False)
            if r == 0:
                ax.set_title(f"{_dataset_title(synth, s)}\n{_caption_lines(i)}", fontsize=5.5, pad=2)
            if i == 0:
                ax.text(-0.95, 0.5, names[metric], transform=ax.transAxes, rotation=90, ha="center", va="center",
                        fontweight="bold")
    cax = fig.add_axes([0.42, 0.035, 0.3, 0.012])
    cb = fig.colorbar(mpl.cm.ScalarMappable(norm=mpl.colors.Normalize(-1, 1), cmap=_COOLWARM_BLANK), cax=cax,
                      orientation="horizontal", ticks=[-1, 0, 1])
    cb.ax.set_xticklabels(["column model\nbetter", "0", "row model\nbetter"])
    cb.outline.set_linewidth(0.4)
    cb.set_label("Advantage of the row model (scaled to the largest difference in each matrix)", labelpad=2)
    cb.ax.xaxis.set_label_position("top")
    fig.text(0.17, 0.985, "Every pair of models compared on the 10 cross-validation fold means. =: difference below "
             "0.015 for r or 0.01 for R² and MSE, not tested.", ha="left", va="top", fontsize=5.5, color="grey")
    fig.text(0.17, 0.965, "Stars: Wilcoxon signed-rank test, Benjamini–Hochberg corrected within each matrix "
             "(* < 0.05, ** < 0.01, *** < 0.001); n.s.: not significant.", ha="left", va="top", fontsize=5.5,
             color="grey")
    fig.text(0.17, 0.945, "Paired observations: the 10 folds. Value per fold: r across trials, each unit's r pooled "
             "over trials and bins, averaged over units; R² and MSE, the mean over all units and trials.",
             ha="left", va="top", fontsize=5.5, color="grey")
    return fig


def _zero_marker(model: str) -> dict:
    """Zero / Identity has a one-epoch history: an open circle, so the single point shows."""
    return dict(marker="o", ms=2.5, mfc="white") if model == "Zero / Identity" else {}


def _supp_training(synth: dict):
    """Supplementary: training curves of the five models (fold 10)."""
    steps, models = synth["steps"], synth["models"]
    fig = new_figure(183, 100)
    gs = GridSpec(2, 3, figure=fig, left=0.08, right=0.8, top=0.9, bottom=0.11, wspace=0.3, hspace=0.45)
    for i, s in enumerate(steps):
        ax = fig.add_subplot(gs[i // 3, i % 3])
        style_b(ax)
        for m in models:
            h = synth["training"][s][m]
            c = _SYNTH_EDGE.get(m, _SYNTH_COLOUR[m])
            mark = _zero_marker(m)
            ax.plot(np.arange(1, len(h["valid"]) + 1), h["valid"], color=c, lw=0.9, **mark)
            ax.plot(np.arange(1, len(h["train"]) + 1), h["train"], color=c, lw=0.5, alpha=0.5, **mark)
        ax.set_title(f"{_dataset_title(synth, s)}: {_DATASET_CAPTION[i]}", fontsize=5.5, pad=2)
        ax.locator_params(axis="y", nbins=4)
        if i % 3 == 0:
            ax.set_ylabel("Loss")
        if i >= 3:
            ax.set_xlabel("Epoch")
    handles = [Line2D([], [], color=_SYNTH_EDGE.get(m, _SYNTH_COLOUR[m]), lw=0.9, label=m, **_zero_marker(m))
               for m in models]
    handles += [Line2D([], [], color="black", lw=0.9, label="validation"),
                Line2D([], [], color="black", lw=0.5, alpha=0.5, label="training")]
    fig.legend(handles=handles, loc="upper left", bbox_to_anchor=(0.82, 0.9))
    fig.text(0.08, 0.975, "Loss per epoch, fold 10 (the checkpoint the analysis restores)", ha="left", va="top",
             fontsize=5.5, color="grey")
    return fig


def _supp_cov_parameters(synth: dict):
    """Supplementary: learned covariance parameters of both shared models (fold 10): latents and the independent
    noise variance per unit and bin."""
    steps = synth["steps"]
    t = synth["bin_times"]
    bin_width = t[1] - t[0]
    fig = new_figure(183, 150)
    gs = GridSpec(1, len(steps), figure=fig, left=0.1, right=0.9, top=0.92, bottom=0.73, wspace=0.15)
    top = max(np.max(synth["cov_parameters"][s][m]["loading_norm"]) for s in steps for m in _SYNTH_SHARED)
    axes = []
    for i, s in enumerate(steps):
        ax = fig.add_subplot(gs[0, i], sharey=axes[0] if axes else None)
        axes.append(ax)
        style_b(ax)
        for m in _SYNTH_SHARED:
            p = synth["cov_parameters"][s][m]
            _synth_dot(ax, np.asarray(p["length_scales"]) * bin_width, p["loading_norm"], m, s=5)
        ax.set_xscale("log")
        ax.set_xlim(0.03, 5)
        ax.set_xticks([0.1, 1], ["0.1", "1"])
        ax.xaxis.set_minor_locator(mpl.ticker.NullLocator())
        ax.set_ylim(-0.04 * top, 1.08 * top)
        ax.set_title(f"{_dataset_title(synth, s)}\n{_caption_lines(i)}", fontsize=5.5, pad=2)
        if i:
            ax.tick_params(labelleft=False)
        else:
            ax.set_ylabel("Loading norm")
            _letter_at(ax, "a", 0.03, 0.965)
            ax.legend(handles=_synth_handles(_SYNTH_SHARED), loc="upper right", handletextpad=0.1, fontsize=5)
    _center_xlabel(axes, "Latent length-scale (s)", below_in=0.17)

    noise = {(s, m): np.asarray(synth["cov_parameters"][s][m]["noise"], float).T for s in steps for m in _SYNTH_SHARED}
    vals = np.concatenate([v.ravel() for v in noise.values()])
    norm = mpl.colors.LogNorm(vmin=max(vals[vals > 0].min(), 1e-8), vmax=vals.max())
    gs = GridSpec(2, len(steps), figure=fig, left=0.1, right=0.9, top=0.56, bottom=0.08, wspace=0.15, hspace=0.15)
    row = []
    for r, m in enumerate(_SYNTH_SHARED):
        for i, s in enumerate(steps):
            ax = fig.add_subplot(gs[r, i])
            if r == 1:
                row.append(ax)
            M = noise[(s, m)]
            ax.imshow(M, cmap=_SEQUENTIAL, norm=norm, aspect="auto", interpolation="nearest",
                      extent=(t[0] - 0.1, t[-1] + 0.1, len(M) + 0.5, 0.5))
            for sp in ax.spines.values():
                sp.set_visible(False)
            ax.set_xticks([-2, 0, 2], ["−2", "0", "2"] if r == 1 else [])
            ax.set_yticks([])
            if r == 0:
                ax.set_title(_dataset_title(synth, s), fontsize=5.5, pad=2)
            if i == 0:
                ax.set_ylabel(f"{m}\nunit", labelpad=2)
                if r == 0:
                    _letter_at(ax, "b", 0.03, 0.6)
            if i == len(steps) - 1:
                _colorbar(ax, "Noise variance", ticks=None)
    _center_xlabel(row, "Time from press (s)", below_in=0.14)
    fig.text(0.1, 0.62, "Independent noise variance per unit and bin (log colour scale, shared by all maps)",
             ha="left", va="top", fontsize=5.5, color="grey")
    fig.text(0.1, 0.975, "Learned latents of the shared covariance, fold 10", ha="left", va="top", fontsize=5.5,
             color="grey")
    return fig


def supplementary_synthetic(synth: dict) -> list:
    """Synthetic supplement: performance per fold, pairwise tests, training curves, covariance parameters.
    The notebook's plot_statistics_heatmap, plot_training_history and plot_prediction take no axes (they save their
    own files), so these panels are redrawn here in the paper style."""
    set_paper_style()
    return [_supp_performance(synth), _supp_pairwise(synth), _supp_training(synth), _supp_cov_parameters(synth)]
