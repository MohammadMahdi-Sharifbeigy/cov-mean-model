"""THROWAWAY PROTOTYPE: the "shared variability" figure with the panel mix the user chose and palette C.
Uses the data pickle written by proto_styles.py. Usage: python proto_mixed.py <out_dir> <grey|white> <example|tony_all>"""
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

warnings.filterwarnings("ignore")
OUT_DIR = Path(sys.argv[1]); BACKGROUND = sys.argv[2] if len(sys.argv) > 2 else "white"
B_MODE = sys.argv[3] if len(sys.argv) > 3 else "example"
S = pickle.load(open(OUT_DIR / "proto_data.pkl", "rb"))
BIN = 0.2; BIN_TIMES = np.linspace(-2, 2, 21); EXAMPLE = "Tony_04Mar16_block1"; MM = 1 / 25.4
order = [s for s in sorted(S) if s.startswith("Tony")] + [s for s in sorted(S) if s.startswith("Gin")]
n_tony = sum(s.startswith("Tony") for s in order); n_gin = len(order) - n_tony
MONKEYS = ("Tony", "Gin")

# palette C
MODEL = {"baseline": "#C9C9C9", "mean": "#56B4E9", "mean_cov": "#1F1F1F"}
RECORDED = "#D55E00"
MONKEY = {"Tony": "#009E73", "Gin": "#CC79A7"}
MARKER = {"Tony": "o", "Gin": "D"}
PANEL_BG = "#F5F5F2"

mpl.rcParams.update({
    "font.family": "sans-serif", "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
    "font.size": 6, "axes.titlesize": 6, "axes.labelsize": 6, "xtick.labelsize": 5.5, "ytick.labelsize": 5.5,
    "legend.fontsize": 5.5, "axes.linewidth": 0.5, "xtick.major.width": 0.5, "ytick.major.width": 0.5,
    "xtick.major.size": 2, "ytick.major.size": 2, "xtick.major.pad": 1.5, "ytick.major.pad": 1.5,
    "axes.spines.top": False, "axes.spines.right": False, "axes.labelpad": 2, "lines.linewidth": 0.8,
    "legend.frameon": False, "legend.handlelength": 1.2, "legend.borderaxespad": 0.2, "pdf.fonttype": 42,
})
rng = np.random.default_rng(0)


def mix(c, amount):
    c = np.array(mpl.colors.to_rgb(c)); return tuple(1 - amount * (1 - c))


def style_c(ax):
    """Panel look of style C (grey background, white y grid, no axis lines); white version keeps plain axes."""
    if BACKGROUND != "grey":
        return
    ax.set_facecolor(PANEL_BG); ax.set_axisbelow(True)
    ax.yaxis.grid(True, color="white", lw=0.6)
    for sp in ("left", "bottom"):
        ax.spines[sp].set_visible(False)
    ax.tick_params(length=0)


def style_b(ax):
    for sp in ("left", "bottom"):
        ax.spines[sp].set_position(("outward", 3))


def letter(ax, l, dx=-0.18):
    ax.text(dx, 1.0, l, transform=ax.transAxes, fontsize=8, fontweight="bold", va="bottom", ha="right")


def size(n):
    return 4 + 0.35 * n


def dot(ax, x, y, monkey, n_units, z=2):
    ax.scatter(x, y, s=size(n_units), marker=MARKER[monkey], color=MONKEY[monkey], lw=0.3, edgecolor="white", zorder=z)


def monkey_handles(units=True):
    h = [Line2D([], [], ls="", marker=MARKER[k], color=MONKEY[k], ms=3.5, label=k) for k in MONKEYS]
    if units:
        h += [Line2D([], [], ls="", marker="o", color="lightgrey", ms=np.sqrt(size(n)), label=f"{n} units") for n in (20, 70)]
    return h


fig = plt.figure(figsize=(183 * MM, 150 * MM))
gs = GridSpec(3, 3, figure=fig, left=0.065, right=0.955, top=0.955, bottom=0.065, hspace=0.58, wspace=0.42,
              width_ratios=[1.25, 1, 1])
ex = S[EXAMPLE]

# a (style C): single-trial traces of three units
gain = ex["r2_unit_mean_cov"] - ex["r2_unit_mean"]
by_gain = np.argsort(gain)[::-1]; show_units = by_gain[[0, len(by_gain) // 4, len(by_gain) // 2]]
nt = ex["Y"].shape[0]
gain_trial = np.nanmean(ex["r2_trial_mean_cov"][show_units][:, :nt] - ex["r2_trial_mean"][show_units][:, :nt], axis=0)
trial = int(np.argsort(gain_trial)[len(gain_trial) // 2])
sub = GridSpecFromSubplotSpec(3, 1, subplot_spec=gs[0, 0], hspace=0.25)
for i, u in enumerate(show_units):
    ax = fig.add_subplot(sub[i]); style_c(ax)
    ax.plot(BIN_TIMES, ex["Y"][trial, :, u] / BIN, color=RECORDED, lw=0.9, label="Recorded")
    ax.plot(BIN_TIMES, ex["Yh_mean"][trial, :, u] / BIN, color=MODEL["mean"], lw=0.9, label="Task mean")
    ax.plot(BIN_TIMES, ex["Yh_cov"][trial, :, u] / BIN, color=MODEL["mean_cov"], lw=0.9, label="Task mean + shared")
    ax.axvline(0, color="grey", lw=0.4, ls=(0, (2, 2)), zorder=0)
    ax.set_xlim(-2, 2); ax.locator_params(axis="y", nbins=3)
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
        ax.set_title("Example session, one held-out trial", loc="left", pad=11, fontweight="bold")

# b (style A, monkey colour): per-unit R2, half-planes shaded by the better model, diagonal histogram of the gain
ax = fig.add_subplot(gs[0, 1])
colour = MONKEY["Tony"]
TR = pickle.load(open(OUT_DIR / "train_data.pkl", "rb"))
if B_MODE == "example":
    sessions, title, dot_size, fdr = [EXAMPLE], "Tony, 04 Mar 2016", 7, "Improved (FDR < 0.05)"
else:
    sessions = [s for s in order if S[s]["monkey"] == "Tony"]
    title, dot_size, fdr = f"Tony, all units of {len(sessions)} sessions (FDR within session)", 3, "Improved (FDR < 0.05)"
sets = {  # split -> (task mean R2, mean + shared R2, improved), units of all chosen sessions
    "train": tuple(np.concatenate([TR[s][k] for s in sessions]) for k in ("r2_unit_mean", "r2_unit_mean_cov", "improved")),
    "valid": tuple(np.concatenate([S[s][k] if k != "improved" else S[s]["improved"]["R²"] for s in sessions])
                   for k in ("r2_unit_mean", "r2_unit_mean_cov", "improved")),
}
SPLIT_COLOUR = {"train": "#9A5BC2", "valid": colour}           # train purple, validation green
SPLIT_NAME = {"train": "Train", "valid": "Validation"}
every = np.concatenate([np.r_[x, y] for x, y, _ in sets.values()])
lo = (np.percentile(every, 5) if B_MODE != "example" else every.min()) - 0.02
hi = every.max() + 0.02
inside = {k: (x >= lo) & (y >= lo) for k, (x, y, _) in sets.items()}
gains = {k: (y - x)[inside[k]] for k, (x, y, _) in sets.items()}       # histograms show exactly the units drawn
# diagonal frame: u = (y - x)/sqrt2 across the identity line, v = (x + y)/sqrt2 along it; histogram at the top-right end
r2 = np.sqrt(2)
to_xy = lambda u, v: ((v - u) / r2, (v + u) / r2)
g_all = np.concatenate(list(gains.values()))
g_lo, g_hi = min(g_all.min(), -0.02), g_all.max()
v_data = max(((x + y)[inside[k]]).max() for k, (x, y, _) in sets.items()) / r2
for _ in range(4):                                    # raise the upper limit until the histogram fits in the corner
    span = hi - lo
    k_scale = 0.28 * span / ((g_hi - g_lo) / r2)      # scale of the gain axis along the baseline
    bar_h = 0.10 * span * r2; v_base = v_data + 0.055 * span * r2
    hi = max(hi, (v_base + bar_h + k_scale * max(g_hi, -g_lo) / r2) / r2 + 0.02 * span)
span = hi - lo
ax.fill([lo, hi, lo], [lo, hi, hi], color=mix(MODEL["mean_cov"], 0.07), lw=0, zorder=0)
ax.fill([lo, hi, hi], [lo, hi, lo], color=mix(MODEL["mean"], 0.14), lw=0, zorder=0)
ax.plot([lo, hi], [lo, hi], color="grey", lw=0.5, ls=(0, (2, 2)), zorder=1)
for z, split in enumerate(("train", "valid")):
    x, y, imp = sets[split]; c = SPLIT_COLOUR[split]; ins = inside[split]
    ax.scatter(x[imp & ins], y[imp & ins], s=dot_size, color=c, lw=0, alpha=0.35 if split == "train" else 0.5, zorder=2 + z,
               label=f"{SPLIT_NAME[split]} ({imp.sum()})")
    if (~imp).any():
        ax.scatter(x[~imp & ins], y[~imp & ins], s=dot_size, facecolor="none", edgecolor=mpl.colors.to_rgba(c, 0.6), lw=0.5, zorder=2 + z,
                   label=f"{SPLIT_NAME[split]} n.s. ({(~imp).sum()})")
# histograms of the per-unit gain on the identity line; 0 lies on the line, bars point to the corner
width = next(w for w in (0.01, 0.02, 0.025, 0.05, 0.1, 0.2, 0.5, 1.0, 2.0) if (g_hi - g_lo) / w <= 22)
edges = np.arange(np.floor(g_lo / width) * width, g_hi + width, width)
counts = {k: np.histogram(g, edges)[0] for k, g in gains.items()}
top = max(c.max() for c in counts.values())
# push the histogram into the top-right corner: its farthest bar tip just meets the axes edge (v + |u| = sqrt2 * hi)
reach = max(bar_h * c / top + k_scale * max(abs(a), abs(b)) / r2
            for cs in counts.values() for a, b, c in zip(edges[:-1], edges[1:], cs) if c)
v_base = r2 * hi - reach - 0.012 * span * r2
for z, split in enumerate(("train", "valid")):
    h = bar_h * counts[split] / top
    if split == "train":
        for a, b, hh in zip(edges[:-1], edges[1:], h):
            if hh:
                px, py = to_xy(k_scale * np.array([a, b, b, a]) / r2, np.array([v_base, v_base, v_base + hh, v_base + hh]))
                ax.fill(px, py, color=SPLIT_COLOUR[split], alpha=0.35, lw=0.2, edgecolor="white", zorder=4)
    else:                                             # step outline of the validation histogram
        su = np.repeat(edges, 2)[1:-1]; sv = v_base + np.repeat(h, 2)
        su = np.r_[edges[0], su, edges[-1]]; sv = np.r_[v_base, sv, v_base]
        px, py = to_xy(k_scale * su / r2, sv)
        ax.plot(px, py, color=colour, lw=0.8, alpha=0.7, zorder=5, solid_joinstyle="miter")
    m = np.median(gains[split])
    mx, my = to_xy(np.array([k_scale * m] * 2) / r2, np.array([v_base, v_base + bar_h * 1.1]))
    ax.plot(mx, my, color=SPLIT_COLOUR[split] if split == "train" else "black", lw=0.6, ls=(0, (1.5, 1)), zorder=6)
bx, by = to_xy(k_scale * np.array([edges[0], edges[-1]]) / r2, np.array([v_base, v_base]))
ax.plot(bx, by, color="black", lw=0.5, zorder=6, solid_capstyle="butt")
step = next(w for w in (0.1, 0.2, 0.3, 0.5, 1.0) if (g_hi - g_lo) / w <= 3.5)
for t in np.arange(np.ceil(edges[0] / step) * step, edges[-1] + 1e-9, step):
    tx, ty = to_xy(np.array([k_scale * t] * 2) / r2, np.array([v_base, v_base - 0.015 * span * r2]))
    ax.plot(tx, ty, color="black", lw=0.5, zorder=6)
    lx, ly = to_xy(k_scale * t / r2, v_base - 0.045 * span * r2)
    ax.text(lx, ly, f"{t + 0:g}".replace("-", "−"), rotation=-45, ha="center", va="center", fontsize=4.2, zorder=6)
lx, ly = to_xy(k_scale * edges[0] / r2 - 0.07 * span, v_base - 0.02 * span * r2)   # at the lower-right end
ax.text(lx, ly, "ΔR²", rotation=-45, ha="center", va="center", fontsize=5, zorder=6)
nx, ny = to_xy(k_scale * edges[0] / r2 - 0.07 * span, v_base - 0.075 * span * r2)
ax.text(nx, ny, "dotted: median", rotation=-45, ha="center", va="center", fontsize=4.2, color="#555555", zorder=6)
# which model is better on each side of the identity line
ax.text(0.02, 0.975, "mean + shared better", transform=ax.transAxes, ha="left", va="top", fontsize=4.6, color="#555555")
ax.text(0.97, 0.03, "task mean better", transform=ax.transAxes, ha="right", va="bottom", fontsize=5, color="#2B7BB0")
ax.set_xlim(lo, hi); ax.set_ylim(lo, hi); ax.set_aspect("equal")
ax.set_xlabel("R², task mean"); ax.set_ylabel("R², task mean + shared")
handles, _ = ax.get_legend_handles_labels()
ax.legend(handles=handles, loc="upper left", bbox_to_anchor=(0.0, 0.93), handletextpad=0.3, title=fdr,
          title_fontsize=4.8, alignment="left", labelspacing=0.25, fontsize=4.8, handlelength=1.2)
n_all = sum(len(v[0]) for v in sets.values())
outside = sum((~v).sum() for v in inside.values()) / n_all * 100
ax.set_title(title + (f"\n{outside:.1f}% of points outside the axis" if outside > 0 else ""), loc="left", linespacing=1.1,
             fontsize=5.5, color="grey")
letter(ax, "b", dx=-0.24)

# c (style C): learned same-bin correlation, units clustered
ax = fig.add_subplot(gs[0, 2])
C = ex["corr"]; D = 1 - np.nan_to_num(C, nan=1.0); np.fill_diagonal(D, 0)
idx = leaves_list(linkage(squareform(np.clip((D + D.T) / 2, 0, None), checks=False), "average"))
lim = np.nanpercentile(np.abs(C), 99)
im = ax.imshow(C[np.ix_(idx, idx)], cmap="coolwarm", vmin=-lim, vmax=lim, interpolation="nearest")
ax.set_xticks([]); ax.set_yticks([])
for sp in ax.spines.values():
    sp.set_visible(False)
ax.set_xlabel(f"Unit (n = {C.shape[0]}, clustered)"); ax.set_ylabel("Unit")
cax = ax.inset_axes([1.04, 0.0, 0.045, 1.0]); cb = fig.colorbar(im, cax=cax, ticks=[-lim, 0, lim])
cb.ax.set_yticklabels([f"{-lim:.2f}", "0", f"{lim:.2f}"]); cb.outline.set_linewidth(0.4); cb.ax.tick_params(size=1.5)
cb.set_label("Learned shared correlation", labelpad=1)
letter(ax, "c", dx=-0.1)

# d (style A): median held-out R2 per session, paired across models, median bars
ax = fig.add_subplot(gs[1, 0])
models = ["baseline", "mean", "mean_cov"]
labels = {"baseline": "PSTH", "mean": "Task mean", "mean_cov": "Task mean +\nshared"}
per_model = {m: [np.nanmedian(S[s][f"r2_unit_{m}"]) for s in order] for m in models}
for k, s in enumerate(order):
    jit = rng.uniform(-0.12, 0.12); vals = [per_model[m][k] for m in models]
    ax.plot(np.arange(3) + jit, vals, color="grey", lw=0.35, alpha=0.6, zorder=1)
    for j in range(3):
        dot(ax, j + jit, vals[j], S[s]["monkey"], S[s]["n_units"])
for j, m in enumerate(models):
    med = np.median(per_model[m])
    ax.plot([j - 0.28, j + 0.28], [med, med], color="black", lw=1.2, zorder=3, solid_capstyle="butt")
ax.set_xticks(range(3), [labels[m] for m in models]); ax.set_xlim(-0.5, 2.5)
ax.set_ylabel("Median held-out R² per session")
p = wilcoxon(per_model["mean"], per_model["mean_cov"])[1]; top = max(per_model["mean_cov"]) + 0.02
ax.plot([1, 1, 2, 2], [top, top + 0.01, top + 0.01, top], color="black", lw=0.5)
ax.text(1.5, top + 0.012, "P < 0.001" if p < 1e-3 else f"P = {p:.2g}", ha="center", va="bottom", fontsize=5.5)
letter(ax, "d", dx=-0.13)
ax.set_title(f"All sessions (Tony n = {n_tony}, Gin n = {n_gin})", loc="left", pad=6, fontweight="bold")
ax.legend(handles=monkey_handles(), loc="upper left", ncol=2, columnspacing=0.6, handletextpad=0.1)

# e (style B): fraction of units improved, pooled line
ax = fig.add_subplot(gs[1, 1]); style_b(ax)
for j, k in enumerate(["MSE", "r", "R²"]):
    for s in order:
        dot(ax, j + rng.uniform(-0.12, 0.12), S[s]["improved"][k].mean() * 100, S[s]["monkey"], S[s]["n_units"])
    pooled = np.concatenate([S[s]["improved"][k] for s in order]).mean() * 100
    ax.plot([j - 0.3, j + 0.3], [pooled, pooled], color=MODEL["mean_cov"], lw=1.2, zorder=3)
    ax.text(j, 103, f"{pooled:.0f}%", ha="center", va="bottom", fontsize=5.5)
ax.set_xticks(range(3), ["MSE", "Correlation", "R²"]); ax.set_ylim(0, 112); ax.set_yticks([0, 50, 100]); ax.set_xlim(-0.5, 2.5)
ax.set_ylabel("Units improved by shared\ncovariance (%, FDR < 0.05)")
ax.set_title("line: all units pooled", loc="right", fontsize=5, color="grey")
letter(ax, "e", dx=-0.2)

# f (style B): raincloud of the per-unit gain
ax = fig.add_subplot(gs[1, 2]); style_b(ax)
allg = np.concatenate([S[s]["r2_unit_mean_cov"] - S[s]["r2_unit_mean"] for s in order])
lo_, hi_ = np.percentile(allg, [1, 99]); ylo, yhi = lo_ - 0.05, hi_ + 0.12
for i, k in enumerate(MONKEYS):
    g = np.concatenate([S[s]["r2_unit_mean_cov"] - S[s]["r2_unit_mean"] for s in order if S[s]["monkey"] == k])
    vp = ax.violinplot(g, positions=[i - 0.05], widths=0.6, showextrema=False, points=400, bw_method=0.15)
    for b in vp["bodies"]:
        verts = b.get_paths()[0].vertices; verts[:, 0] = np.clip(verts[:, 0], -np.inf, i - 0.05)
        b.set_facecolor(MONKEY[k]); b.set_alpha(0.45); b.set_linewidth(0)
    gin = g[(g > ylo) & (g < yhi)]
    ax.scatter(i + 0.08 + rng.uniform(0, 0.18, len(gin)), gin, s=1.2, color=MONKEY[k], lw=0, alpha=0.7)
    q1, med, q3 = np.percentile(g, [25, 50, 75])
    ax.plot([i - 0.05, i - 0.05], [q1, q3], color="black", lw=1.2, solid_capstyle="butt")
    ax.scatter(i - 0.05, med, s=5, color="white", zorder=3, lw=0)
    ax.text(i, 1.0, f"n = {len(g)} units", transform=ax.get_xaxis_transform(), ha="center", va="top", fontsize=5.5)
ax.axhline(0, color="grey", lw=0.5, ls=(0, (2, 2)), zorder=0)
ax.set_xticks([0, 1], list(MONKEYS)); ax.set_xlim(-0.6, 1.6); ax.set_ylim(ylo, yhi)
ax.set_title(f"{np.mean((allg < ylo) | (allg > yhi)) * 100:.1f}% of units outside the axis", loc="right", fontsize=5, color="grey", pad=8)
ax.set_ylabel("ΔR² per unit\n(mean + shared − mean)")
letter(ax, "f", dx=-0.2)

# g (style C, shaded): spectrum, mean and 95% CI across sessions per monkey
ax = fig.add_subplot(gs[2, 0]); style_c(ax)
n_show = min(len(S[s]["spectrum"]) for s in order); xc = np.arange(1, n_show + 1)
for k in MONKEYS:
    curves = np.array([S[s]["spectrum"][:n_show] for s in order if S[s]["monkey"] == k])
    m = curves.mean(0); h = t_dist.ppf(0.975, len(curves) - 1) * curves.std(0, ddof=1) / np.sqrt(len(curves))
    ax.fill_between(xc, m - h, np.minimum(m + h, 1), color=MONKEY[k], alpha=0.25, lw=0)
    ax.plot(xc, m, color=MONKEY[k], lw=1.2, label=f"{k} (n = {len(curves)})")
ax.set_xscale("log"); ax.set_xlim(1, n_show); ax.set_ylim(0, 1.02)
ax.set_xlabel("Number of components"); ax.set_ylabel("Cumulative fraction of\nshared variance")
ax.legend(loc="lower right", title="mean ± 95% CI", title_fontsize=5)
letter(ax, "g", dx=-0.13)
ax.set_title("Structure of the learned shared covariance", loc="left", pad=6, fontweight="bold")

# h (style B): latent time-scales per session
ax = fig.add_subplot(gs[2, 1]); style_b(ax)
for i, s in enumerate(order):
    d = S[s]; sz = 2 + 10 * d["loading_norm"] / d["loading_norm"].max()
    ax.scatter(np.full(len(sz), i), d["length_scales_s"], s=sz, lw=0, color=MONKEY[d["monkey"]], alpha=0.8)
ax.set_yscale("log"); ax.set_xticks([]); ax.set_xlim(-1, len(order))
ax.axvline(n_tony - 0.5, color="lightgrey", lw=0.5)
ax.text((n_tony - 1) / 2, -0.05, "Tony", transform=ax.get_xaxis_transform(), ha="center", va="top", color=MONKEY["Tony"])
ax.text(n_tony + (n_gin - 1) / 2, -0.05, "Gin", transform=ax.get_xaxis_transform(), ha="center", va="top", color=MONKEY["Gin"])
ax.set_ylabel("Latent time-scale (s)"); ax.set_xlabel("Sessions", labelpad=13)
letter(ax, "h", dx=-0.2)

# i (style B): shared variance vs the session's gain
ax = fig.add_subplot(gs[2, 2]); style_b(ax)
xs, ys = [], []
for s in order:
    d = S[s]; xv = d["shared_fraction"] * 100; yv = np.nanmedian(d["r2_unit_mean_cov"] - d["r2_unit_mean"])
    xs.append(xv); ys.append(yv); dot(ax, xv, yv, d["monkey"], d["n_units"])
rho, p = spearmanr(xs, ys)
ax.set_title(f"Spearman ρ = {rho:.2f}, P = {p:.2f}", loc="right", fontsize=5.5, color="grey")
ax.set_xlabel("Shared variance (% of total, model)"); ax.set_ylabel("Median ΔR² per session")
letter(ax, "i", dx=-0.2)

out = OUT_DIR / f"fig_shared_mixed_{BACKGROUND}_b-{B_MODE}"
for ext in ("pdf", "png"):
    fig.savefig(out.with_suffix(f".{ext}"), dpi=600 if ext == "png" else None)
print("saved", out)
