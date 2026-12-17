"""THROWAWAY PROTOTYPE: the "shared variability" figure in three styles (A classic, B minimal, C contrast).
cwd must be the project folder (caches are read only). Usage: python proto_styles.py <out_dir> <A|B|C> [...]"""
import sys, pickle, warnings
from pathlib import Path
import numpy as np
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec, GridSpecFromSubplotSpec
from matplotlib.lines import Line2D
from scipy.stats import wilcoxon, spearmanr, t as t_dist
from scipy.cluster.hierarchy import linkage, leaves_list
from scipy.spatial.distance import squareform
from statsmodels.stats.multitest import multipletests

warnings.filterwarnings("ignore")
OUT_DIR = Path(sys.argv[1]); STYLE_NAMES = sys.argv[2:] or ["A", "B", "C"]
CACHE = Path("cache/real-analysis"); DATA_PICKLE = OUT_DIR / "proto_data.pkl"
BIN = 0.2; BIN_TIMES = np.linspace(-2, 2, 21); EXAMPLE = "Tony_04Mar16_block1"
MM = 1 / 25.4


# ================================================================ data (computed once, cached in the scratchpad)
def load(session, name):
    with open(CACHE / session / f"{name}.pkl", "rb") as f:
        return pickle.load(f)


def improved_units(trial_base, trial_model, lower_is_better=False):
    """The notebook's test (plot_model_metric_improvement): paired Wilcoxon, BH-FDR over units, significant and better."""
    p, better = [], []
    for b, m in zip(trial_base, trial_model):
        b = np.asarray(b, float); m = np.asarray(m, float)
        if not lower_is_better:
            b, m = np.nan_to_num(b), np.nan_to_num(m)
        try:
            p.append(wilcoxon(b, m)[1])
        except ValueError:
            p.append(1.0)
        better.append(np.nanmean(m) < np.nanmean(b) if lower_is_better else np.nanmean(m) > np.nanmean(b))
    return multipletests(np.nan_to_num(p, nan=1.0), alpha=0.05, method="fdr_bh")[0] & np.array(better)


def shared_covariance(state):
    lam = state["full_model.cov_model.lambda_matrix"].cpu().numpy()
    ls = np.log1p(np.exp(state["full_model.cov_model.length_scales"].cpu().numpy()))
    noise = 1 / (1 + np.exp(-state["full_model.cov_model.noise"].cpu().numpy()))
    T, U, K = lam.shape
    d = np.arange(T)[:, None] - np.arange(T)[None, :]
    Kt = np.exp(-0.5 * (d[None] / ls[:, None, None]) ** 2)
    shared = np.einsum("tuk,kts,svk->tusv", lam, Kt, lam).reshape(T * U, T * U)
    return shared, 1.0 + noise.reshape(-1), ls, np.sqrt((lam ** 2).sum(axis=(0, 1))), T, U


def compute_data():
    sessions = sorted(p.name for p in CACHE.iterdir() if (p / "r2_unit_valid_mean_cov.pkl").exists())
    S = {}
    for s in sessions:
        d = {"monkey": s.split("_")[0]}
        for m in ("baseline", "mean", "mean_cov"):
            for k in ("r2", "correlation", "mse"):
                d[f"{k}_unit_{m}"] = load(s, f"{k}_unit_valid_{m}")
                d[f"{k}_trial_{m}"] = load(s, f"{k}_trial_valid_{m}")
        d["n_units"] = len(d["r2_unit_mean"])
        d["improved"] = {
            "MSE": improved_units(d["mse_trial_mean"], d["mse_trial_mean_cov"], lower_is_better=True),
            "r": improved_units(d["correlation_trial_mean"], d["correlation_trial_mean_cov"]),
            "R²": improved_units(d["r2_trial_mean"], d["r2_trial_mean_cov"]),
        }
        shared, independent, ls, lnorm, T, U = shared_covariance(load(s, "mean_cov_lit_model_state")[0])
        d["shared_fraction"] = np.trace(shared) / (np.trace(shared) + independent.sum())
        ev = np.clip(np.linalg.eigvalsh(shared)[::-1], 0, None)
        d["spectrum"] = np.cumsum(ev) / ev.sum()
        keep = lnorm > 0.05 * lnorm.max()
        d["length_scales_s"], d["loading_norm"] = ls[keep] * BIN, lnorm[keep]
        if s == EXAMPLE:
            block = shared.reshape(T, U, T, U)
            same_bin = np.mean([block[t, :, t, :] for t in range(T)], axis=0)
            var = np.mean([np.diag(block[t, :, t, :]) + independent.reshape(T, U)[t] for t in range(T)], axis=0)
            d["corr"] = same_bin / np.sqrt(var[:, None] * var[None, :]); np.fill_diagonal(d["corr"], np.nan)
            d["Y"], d["Yh_mean"], d["Yh_cov"] = (load(s, n)[0] for n in ("Y_valid_mean", "Y_valid_mean_hat", "Y_valid_mean_cov_hat"))
        for k in [k for k in d if "_trial_" in k]:
            if s != EXAMPLE:
                del d[k]                                                  # keep the pickle small
        S[s] = d
        print("loaded", s, flush=True)
    return S


if DATA_PICKLE.exists():
    S = pickle.load(open(DATA_PICKLE, "rb"))
else:
    S = compute_data(); pickle.dump(S, open(DATA_PICKLE, "wb"))

order = [s for s in sorted(S) if s.startswith("Tony")] + [s for s in sorted(S) if s.startswith("Gin")]
n_tony = sum(s.startswith("Tony") for s in order); n_gin = len(order) - n_tony
MONKEYS = ("Tony", "Gin")

# ================================================================ styles
STYLES = {
    "A": dict(name="A  classic (Okabe-Ito, shades per monkey)",
              model={"baseline": "#9A9A9A", "mean": "#0072B2", "mean_cov": "#D55E00"},
              monkey_mode="shade", monkey_shade={"Tony": 1.0, "Gin": 0.45}, marker={"Tony": "o", "Gin": "s"},
              neutral="#3A3A3A", letter=str.lower, spine_offset=0, summary="bar", dist="violin",
              cmap="RdBu_r", panel_bg=None, grid=False, row_titles=True, fill_bars=True),
    "B": dict(name="B  minimal (Paul Tol muted, open vs filled)",
              model={"baseline": "#AAAAAA", "mean": "#332288", "mean_cov": "#CC6677"},
              monkey_mode="open", monkey_shade={"Tony": 1.0, "Gin": 1.0}, marker={"Tony": "o", "Gin": "o"},
              neutral="#555555", letter=str.lower, spine_offset=3, summary="ci", dist="raincloud",
              cmap="PuOr_r", panel_bg=None, grid=False, row_titles=False, fill_bars=False),
    "C": dict(name="C  contrast (monkey hues, Cell/Neuron-like)",
              model={"baseline": "#C9C9C9", "mean": "#56B4E9", "mean_cov": "#1F1F1F"},
              monkey_mode="hue", monkey_hue={"Tony": "#009E73", "Gin": "#CC79A7"}, marker={"Tony": "o", "Gin": "D"},
              neutral="#333333", letter=str.upper, spine_offset=0, summary="box", dist="box",
              cmap="coolwarm", panel_bg="#F5F5F2", grid=True, row_titles=True, fill_bars=True),
}


def mix(hex_colour, amount):
    c = np.array(mpl.colors.to_rgb(hex_colour)); return tuple(1 - amount * (1 - c))


def draw(style_key):
    st = STYLES[style_key]
    mpl.rcdefaults()
    mpl.rcParams.update({
        "font.family": "sans-serif", "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
        "font.size": 6, "axes.titlesize": 6, "axes.labelsize": 6, "xtick.labelsize": 5.5, "ytick.labelsize": 5.5,
        "legend.fontsize": 5.5, "axes.linewidth": 0.5, "xtick.major.width": 0.5, "ytick.major.width": 0.5,
        "xtick.major.size": 2, "ytick.major.size": 2, "xtick.major.pad": 1.5, "ytick.major.pad": 1.5,
        "axes.spines.top": False, "axes.spines.right": False, "axes.labelpad": 2, "lines.linewidth": 0.8,
        "legend.frameon": False, "legend.handlelength": 1.2, "legend.borderaxespad": 0.2,
        "pdf.fonttype": 42, "savefig.dpi": 600,
        "axes.facecolor": st["panel_bg"] or "white",
        "axes.grid": st["grid"], "axes.grid.axis": "y", "grid.color": "white" if st["panel_bg"] else "#E6E6E6",
        "grid.linewidth": 0.6, "axes.axisbelow": True,
    })
    if st["panel_bg"]:
        mpl.rcParams.update({"axes.spines.left": False, "axes.spines.bottom": False,
                             "xtick.major.size": 0, "ytick.major.size": 0})
    rng = np.random.default_rng(0)
    M = st["model"]

    def monkey_colour(base, monkey):
        if st["monkey_mode"] == "hue":
            return st["monkey_hue"][monkey]
        return mix(base, st["monkey_shade"][monkey])

    def dot(ax, x, y, base, monkey, n_units, z=2):
        c = monkey_colour(base, monkey); s = 4 + 0.35 * n_units
        if st["monkey_mode"] == "open" and monkey == "Gin":
            ax.scatter(x, y, s=s, marker=st["marker"][monkey], facecolor="white", edgecolor=c, lw=0.7, zorder=z)
        else:
            ax.scatter(x, y, s=s, marker=st["marker"][monkey], color=c, lw=0.3, edgecolor="white", zorder=z)

    def summary(ax, x, vals, colour="black", width=0.28):
        vals = np.asarray(vals)
        if st["summary"] == "bar":
            m = np.median(vals); ax.plot([x - width, x + width], [m, m], color=colour, lw=1.2, zorder=3, solid_capstyle="butt")
        elif st["summary"] == "ci":
            m = vals.mean(); h = t_dist.ppf(0.975, len(vals) - 1) * vals.std(ddof=1) / np.sqrt(len(vals))
            ax.errorbar(x + width + 0.06, m, yerr=h, fmt="o", ms=2.5, color=colour, lw=0.8, capsize=0, zorder=3)
        else:
            bp = ax.boxplot(vals, positions=[x], widths=width * 1.6, showfliers=False, patch_artist=True, zorder=1,
                            medianprops=dict(color="black", lw=1.0), whiskerprops=dict(lw=0.5), capprops=dict(lw=0),
                            boxprops=dict(lw=0.5))
            for b in bp["boxes"]:
                b.set_facecolor("white"); b.set_alpha(0.9)

    def letter(ax, l, dx=-0.18):
        ax.text(dx, 1.0, st["letter"](l), transform=ax.transAxes, fontsize=8, fontweight="bold", va="bottom", ha="right")

    def offset(ax):
        if st["spine_offset"]:
            for sp in ("left", "bottom"):
                ax.spines[sp].set_position(("outward", st["spine_offset"]))

    def monkey_handles():
        h = []
        for k in MONKEYS:
            c = monkey_colour(st["neutral"], k)
            if st["monkey_mode"] == "open" and k == "Gin":
                h.append(Line2D([], [], ls="", marker="o", mfc="white", mec=c, mew=0.7, ms=3.5, label=k))
            else:
                h.append(Line2D([], [], ls="", marker=st["marker"][k], color=c, ms=3.5, label=k))
        return h

    fig = plt.figure(figsize=(183 * MM, 150 * MM))
    gs = GridSpec(3, 3, figure=fig, left=0.065, right=0.955, top=0.93, bottom=0.065, hspace=0.58, wspace=0.42,
                  width_ratios=[1.25, 1, 1])
    fig.text(0.5, 0.985, f"Style {st['name']}", ha="center", va="top", fontsize=7, color="#B00020")
    ex = S[EXAMPLE]

    # a
    gain = ex["r2_unit_mean_cov"] - ex["r2_unit_mean"]
    by_gain = np.argsort(gain)[::-1]; show_units = by_gain[[0, len(by_gain) // 4, len(by_gain) // 2]]
    nt = ex["Y"].shape[0]
    gain_trial = np.nanmean(ex["r2_trial_mean_cov"][show_units][:, :nt] - ex["r2_trial_mean"][show_units][:, :nt], axis=0)
    trial = int(np.argsort(gain_trial)[len(gain_trial) // 2])
    sub = GridSpecFromSubplotSpec(3, 1, subplot_spec=gs[0, 0], hspace=0.25)
    rec_colour = "black" if style_key != "C" else "#D55E00"
    for i, u in enumerate(show_units):
        ax = fig.add_subplot(sub[i])
        if style_key == "B":
            ax.fill_between(BIN_TIMES, ex["Y"][trial, :, u] / BIN, color="#DDDDDD", lw=0, step=None, label="Recorded")
        else:
            ax.plot(BIN_TIMES, ex["Y"][trial, :, u] / BIN, color=rec_colour, lw=0.9, label="Recorded")
        ax.plot(BIN_TIMES, ex["Yh_mean"][trial, :, u] / BIN, color=M["mean"], lw=0.9, label="Task mean")
        ax.plot(BIN_TIMES, ex["Yh_cov"][trial, :, u] / BIN, color=M["mean_cov"], lw=0.9, label="Task mean + shared")
        ax.axvline(0, color="grey", lw=0.4, ls=(0, (2, 2)), zorder=0)
        ax.set_xlim(-2, 2); ax.locator_params(axis="y", nbins=3); offset(ax)
        ax.text(1.0, 0.98, f"unit {i + 1}", transform=ax.transAxes, ha="right", va="top", fontsize=5.5, color="grey")
        if i < 2:
            ax.set_xticklabels([])
        else:
            ax.set_xlabel("Time from press (s)")
        if i == 1:
            ax.set_ylabel("Firing rate (spikes s$^{-1}$)")
        if i == 0:
            letter(ax, "a", dx=-0.16)
            ax.legend(loc="lower left", bbox_to_anchor=(0, 1.0), ncol=3, columnspacing=0.8, handlelength=1.0)
            if st["row_titles"]:
                ax.set_title("Example session, one held-out trial", loc="left", pad=11, fontweight="bold")

    # b
    ax = fig.add_subplot(gs[0, 1])
    x, y, imp = ex["r2_unit_mean"], ex["r2_unit_mean_cov"], ex["improved"]["R²"]
    lo, hi = min(x.min(), y.min()) - 0.02, max(x.max(), y.max()) + 0.02
    ax.plot([lo, hi], [lo, hi], color="grey", lw=0.5, ls=(0, (2, 2)), zorder=1)
    ax.scatter(x[imp], y[imp], s=9, color=M["mean_cov"], lw=0, alpha=0.85, label="Improved (FDR < 0.05)", zorder=2)
    ax.scatter(x[~imp], y[~imp], s=9, facecolor="white", edgecolor=M["mean_cov"], lw=0.5, label="n.s.", zorder=2)
    ax.set_xlim(lo, hi); ax.set_ylim(lo, hi); ax.set_aspect("equal"); offset(ax)
    ax.set_xlabel("Held-out R², task mean"); ax.set_ylabel("Held-out R², task mean + shared")
    ax.legend(loc="upper left", handletextpad=0.2)
    ax.text(0.97, 0.04, f"{imp.sum()}/{len(imp)} units", transform=ax.transAxes, ha="right", fontsize=5.5)
    ax.set_title("Tony, 04 Mar 2016", loc="left", fontsize=5.5, color="grey")
    letter(ax, "b", dx=-0.24)

    # c
    ax = fig.add_subplot(gs[0, 2]); ax.grid(False)
    C = ex["corr"]; D = 1 - np.nan_to_num(C, nan=1.0); np.fill_diagonal(D, 0)
    idx = leaves_list(linkage(squareform(np.clip((D + D.T) / 2, 0, None), checks=False), "average"))
    lim = np.nanpercentile(np.abs(C), 99)
    im = ax.imshow(C[np.ix_(idx, idx)], cmap=st["cmap"], vmin=-lim, vmax=lim, interpolation="nearest")
    ax.set_xticks([]); ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_visible(style_key != "C"); sp.set_linewidth(0.4); sp.set_color("grey")
    ax.set_xlabel(f"Unit (n = {C.shape[0]}, clustered)"); ax.set_ylabel("Unit")
    cax = ax.inset_axes([1.04, 0.0, 0.045, 1.0]); cb = fig.colorbar(im, cax=cax, ticks=[-lim, 0, lim])
    cb.ax.set_yticklabels([f"{-lim:.2f}", "0", f"{lim:.2f}"]); cb.outline.set_linewidth(0.4); cb.ax.tick_params(size=1.5)
    cb.set_label("Learned shared correlation", labelpad=1)
    letter(ax, "c", dx=-0.1)

    # d
    ax = fig.add_subplot(gs[1, 0])
    models = ["baseline", "mean", "mean_cov"]
    labels = {"baseline": "PSTH", "mean": "Task mean", "mean_cov": "Task mean +\nshared"}
    per_model = {m: [np.nanmedian(S[s][f"r2_unit_{m}"]) for s in order] for m in models}
    for k, s in enumerate(order):
        jit = rng.uniform(-0.12, 0.12)
        vals = [per_model[m][k] for m in models]
        ax.plot(np.arange(3) + jit, vals, color="grey", lw=0.35, alpha=0.6, zorder=1)
        for j, m in enumerate(models):
            dot(ax, j + jit, vals[j], M[m] if st["monkey_mode"] != "hue" else None, S[s]["monkey"], S[s]["n_units"])
    for j, m in enumerate(models):
        summary(ax, j, per_model[m])
    ax.set_xticks(range(3), [labels[m] for m in models]); ax.set_xlim(-0.5, 2.6)
    ax.set_ylabel("Median held-out R² per session"); offset(ax)
    p = wilcoxon(per_model["mean"], per_model["mean_cov"])[1]; top = max(per_model["mean_cov"]) + 0.02
    ax.plot([1, 1, 2, 2], [top, top + 0.01, top + 0.01, top], color="black", lw=0.5)
    ax.text(1.5, top + 0.012, "P < 0.001" if p < 1e-3 else f"P = {p:.2g}", ha="center", va="bottom", fontsize=5.5)
    letter(ax, "d", dx=-0.13)
    if st["row_titles"]:
        ax.set_title(f"All sessions (Tony n = {n_tony}, Gin n = {n_gin})", loc="left", pad=6, fontweight="bold")
    h = monkey_handles() + [Line2D([], [], ls="", marker="o", color="lightgrey", ms=np.sqrt(4 + 0.35 * n), label=f"{n} units") for n in (20, 70)]
    ax.legend(handles=h, loc="upper left", ncol=2, columnspacing=0.6, handletextpad=0.1)

    # e
    ax = fig.add_subplot(gs[1, 1])
    for j, k in enumerate(["MSE", "r", "R²"]):
        vals = []
        for s in order:
            v = S[s]["improved"][k].mean() * 100; vals.append(v)
            off = (-0.13 if S[s]["monkey"] == "Tony" else 0.13) if st["monkey_mode"] == "hue" else 0
            dot(ax, j + off + rng.uniform(-0.08, 0.08), v, M["mean_cov"], S[s]["monkey"], S[s]["n_units"])
        pooled = np.concatenate([S[s]["improved"][k] for s in order]).mean() * 100
        if st["fill_bars"] and st["summary"] != "box":
            ax.bar(j, pooled, width=0.62, color=mix(M["mean_cov"], 0.18), zorder=0)
        elif st["summary"] == "box":
            summary(ax, j, vals, width=0.32)
        else:
            ax.plot([j - 0.3, j + 0.3], [pooled, pooled], color=M["mean_cov"], lw=1.2, zorder=3)
        ax.text(j, 103, f"{pooled:.0f}%", ha="center", va="bottom", fontsize=5.5)
    ax.set_xticks(range(3), ["MSE", "Correlation", "R²"]); ax.set_ylim(0, 112); ax.set_yticks([0, 50, 100]); ax.set_xlim(-0.5, 2.5)
    ax.set_ylabel("Units improved by shared\ncovariance (%, FDR < 0.05)"); offset(ax)
    if st["summary"] == "box":
        ax.set_title("box: sessions; %: all units pooled", loc="right", fontsize=5, color="grey")
    letter(ax, "e", dx=-0.2)

    # f
    ax = fig.add_subplot(gs[1, 2])
    allg = np.concatenate([S[s]["r2_unit_mean_cov"] - S[s]["r2_unit_mean"] for s in order])
    lo_, hi_ = np.percentile(allg, [1, 99]); ylo, yhi = lo_ - 0.05, hi_ + 0.12
    for i, k in enumerate(MONKEYS):
        g = np.concatenate([S[s]["r2_unit_mean_cov"] - S[s]["r2_unit_mean"] for s in order if S[s]["monkey"] == k])
        c = monkey_colour(M["mean_cov"], k) if st["monkey_mode"] != "open" else mix(M["mean_cov"], 1.0 if k == "Tony" else 0.55)
        if st["dist"] == "violin":
            vp = ax.violinplot(g, positions=[i], widths=0.7, showextrema=False, points=400, bw_method=0.15)
            for b in vp["bodies"]:
                b.set_facecolor(c); b.set_alpha(0.55); b.set_linewidth(0)
            q1, med, q3 = np.percentile(g, [25, 50, 75])
            ax.plot([i, i], [q1, q3], color="black", lw=1.6, solid_capstyle="butt"); ax.scatter(i, med, s=7, color="white", zorder=3, lw=0)
        elif st["dist"] == "raincloud":
            vp = ax.violinplot(g, positions=[i - 0.05], widths=0.6, showextrema=False, points=400, bw_method=0.15)
            for b in vp["bodies"]:
                verts = b.get_paths()[0].vertices; verts[:, 0] = np.clip(verts[:, 0], -np.inf, i - 0.05)
                b.set_facecolor(c); b.set_alpha(0.5); b.set_linewidth(0)
            gin = g[(g > ylo) & (g < yhi)]
            ax.scatter(i + 0.08 + rng.uniform(0, 0.18, len(gin)), gin, s=1.2, color=c, lw=0, alpha=0.7)
            q1, med, q3 = np.percentile(g, [25, 50, 75])
            ax.plot([i - 0.05, i - 0.05], [q1, q3], color="black", lw=1.2, solid_capstyle="butt")
            ax.scatter(i - 0.05, med, s=5, color="white", zorder=3, lw=0)
        else:
            gin = g[(g > ylo) & (g < yhi)]
            ax.scatter(i + rng.uniform(-0.18, 0.18, len(gin)), gin, s=1.5, color=c, lw=0, alpha=0.6, zorder=1)
            summary(ax, i, g, width=0.3)
        ax.text(i, 1.0, f"n = {len(g)} units", transform=ax.get_xaxis_transform(), ha="center", va="top", fontsize=5.5)
    ax.axhline(0, color="grey", lw=0.5, ls=(0, (2, 2)), zorder=0)
    ax.set_xticks([0, 1], list(MONKEYS)); ax.set_xlim(-0.6, 1.6); ax.set_ylim(ylo, yhi)
    ax.text(0.98, 0.02, f"{np.mean((allg < ylo) | (allg > yhi)) * 100:.1f}% of units outside the axis",
            transform=ax.transAxes, ha="right", fontsize=5, color="grey")
    ax.set_ylabel("ΔR² per unit\n(mean + shared − mean)"); offset(ax)
    letter(ax, "f", dx=-0.2)

    # g
    ax = fig.add_subplot(gs[2, 0])
    n_show = min(len(S[s]["spectrum"]) for s in order)
    for k in MONKEYS:
        curves = np.array([S[s]["spectrum"][:n_show] for s in order if S[s]["monkey"] == k])
        c = monkey_colour(st["neutral"], k)
        for cv in curves:
            ax.plot(np.arange(1, n_show + 1), cv, color=c, lw=0.35, alpha=0.35)
        ax.plot(np.arange(1, n_show + 1), curves.mean(0), color=c, lw=1.4, label=k,
                ls="-" if not (st["monkey_mode"] == "open" and k == "Gin") else (0, (3, 1.5)))
    ax.set_xscale("log"); ax.set_xlim(1, n_show); ax.set_ylim(0, 1.02); offset(ax)
    ax.set_xlabel("Number of components"); ax.set_ylabel("Cumulative fraction of\nshared variance")
    ax.legend(loc="lower right")
    letter(ax, "g", dx=-0.13)
    if st["row_titles"]:
        ax.set_title("Structure of the learned shared covariance", loc="left", pad=6, fontweight="bold")

    # h
    ax = fig.add_subplot(gs[2, 1])
    for i, s in enumerate(order):
        d = S[s]; c = monkey_colour(st["neutral"], d["monkey"])
        sz = 2 + 10 * d["loading_norm"] / d["loading_norm"].max()
        if st["monkey_mode"] == "open" and d["monkey"] == "Gin":
            ax.scatter(np.full(len(sz), i), d["length_scales_s"], s=sz, facecolor="white", edgecolor=c, lw=0.5)
        else:
            ax.scatter(np.full(len(sz), i), d["length_scales_s"], s=sz, lw=0, color=c, alpha=0.8)
    ax.set_yscale("log"); ax.set_xticks([]); ax.set_xlim(-1, len(order)); offset(ax)
    ax.axvline(n_tony - 0.5, color="lightgrey", lw=0.5)
    lab_y = -0.02 - 0.03 * bool(st["spine_offset"])
    ax.text((n_tony - 1) / 2, lab_y, "Tony", transform=ax.get_xaxis_transform(), ha="center", va="top")
    ax.text(n_tony + (n_gin - 1) / 2, lab_y, "Gin", transform=ax.get_xaxis_transform(), ha="center", va="top")
    ax.set_ylabel("Latent time-scale (s)"); ax.set_xlabel("Sessions", labelpad=9 + 4 * bool(st["spine_offset"]))
    letter(ax, "h", dx=-0.2)

    # i
    ax = fig.add_subplot(gs[2, 2])
    xs, ys = [], []
    for s in order:
        d = S[s]; xv = d["shared_fraction"] * 100; yv = np.nanmedian(d["r2_unit_mean_cov"] - d["r2_unit_mean"])
        xs.append(xv); ys.append(yv); dot(ax, xv, yv, st["neutral"], d["monkey"], d["n_units"])
    rho, p = spearmanr(xs, ys)
    ax.set_title(f"Spearman ρ = {rho:.2f}, P = {p:.2f}", loc="right", fontsize=5.5, color="grey")
    ax.set_xlabel("Shared variance (% of total, model)"); ax.set_ylabel("Median ΔR² per session"); offset(ax)
    letter(ax, "i", dx=-0.2)

    out = OUT_DIR / f"fig_shared_style_{style_key}"
    for ext in ("pdf", "png"):
        fig.savefig(out.with_suffix(f".{ext}"), dpi=600 if ext == "png" else None)
    plt.close(fig); print("saved", out, flush=True)


for key in STYLE_NAMES:
    draw(key)
