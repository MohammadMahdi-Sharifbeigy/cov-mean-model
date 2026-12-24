"""Real-data loader for the paper figures. Reads cache/real-analysis (read only), writes a derived cache."""
import os
import pickle
import warnings
from datetime import datetime
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import expit
from scipy.stats import spearmanr, wilcoxon
from statsmodels.stats.multitest import multipletests

CACHE_ROOT = Path("cache/real-analysis")
DERIVED_ROOT = Path("cache/paper-figures")
EXCLUDED_SESSIONS = () #("Tony_07Dec15_block1",)
VARIABLES = ("x", "y", "d", "motion", "tunp", "tslp", "rew_ratio", "rew", "choice", "last_choice")
TASK_VARIABLES = VARIABLES[-6:]
CLASSES = {
    "movement": ("x", "y", "d", "motion"),
    "reward_prediction": ("tslp", "last_choice", "rew_ratio"),
    "reward_outcome": ("rew",),
    "action_planning": ("tunp", "choice"),
}
BIN_TIMES = np.linspace(-2, 2, 21)
BIN_WIDTH = 0.2
DERIVED_VERSION = 3  # bump when any derived computation or schema changes
METRICS = ("correlation", "r2", "mse")
MODELS = ("baseline", "mean", "mean_cov")
SPLITS = ("train", "valid")
EXAMPLE = {"Tony": "Tony_04Mar16_block1", "Gin": "Gin_30Sep15_block1", "all": "Tony_04Mar16_block1"}

_TRACE_FILES = {"Y": "Y_valid_mean", "baseline": "Y_valid_baseline_hat",
                "mean": "Y_valid_mean_hat", "mean_cov": "Y_valid_mean_cov_hat"}
_METRIC_FILES = ([f"{m}_{kind}_{s}_{model}.pkl" for m in METRICS for kind in ("unit", "trial") for s in SPLITS
                  for model in MODELS] + [f"{n}.pkl" for n in _TRACE_FILES.values()])
_SELECTIVITY_FILES = {"shap_z": "shap/shap_values_standardized_null.pkl",
                      "effect": "selectivity/variable_selectivity_standardized_null.pkl",
                      "q": "selectivity/variable_selectivity_q.pkl",
                      "significant": "selectivity/variable_selectivity_significant.pkl",
                      "classes": "selectivity/class_selectivity_significant.pkl",
                      "thresholds": "selectivity/thresholds.pkl"}


def session_sort_key(name):
    """Tony before Gin, then recording date, then block number ('Tony_02Dec15_block3'); undated names last, by name."""
    monkey, *rest = name.split("_")
    try:
        date = datetime.strptime(rest[0], "%d%b%y")
        block = int(rest[1].removeprefix("block"))
    except (IndexError, ValueError):
        return ({"Tony": 0, "Gin": 1}.get(monkey, 2), 1, datetime.min, 0, name)
    return ({"Tony": 0, "Gin": 1}.get(monkey, 2), 0, date, block, name)


def list_sessions(group, need="metrics", root=CACHE_ROOT):
    """Sessions of the group ("Tony", "Gin" or "all") in session_sort_key order: Tony, then Gin, each by date and
    block. A session is listed only when every file load_session reads for the metric figures is present, and for
    need="selectivity" also every SHAP and selectivity file; a half-written session is skipped."""
    required = _METRIC_FILES + (list(_SELECTIVITY_FILES.values()) if need == "selectivity" else [])
    names = [p.name for p in Path(root).iterdir()
             if p.is_dir() and p.name not in EXCLUDED_SESSIONS and all((p / r).exists() for r in required)]
    return sorted((n for n in names if group in ("all", n.split("_")[0])), key=session_sort_key)


def improved_units(trial_base, trial_model, lower_is_better):
    """Paired Wilcoxon per unit, BH-FDR over units, significant and better on average."""
    p, better = [], []
    for b, m in zip(trial_base, trial_model):
        b = np.asarray(b, float)
        m = np.asarray(m, float)
        if not lower_is_better:
            b, m = np.nan_to_num(b), np.nan_to_num(m)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)  # degenerate unit: zero differences, all-NaN
            try:
                p.append(wilcoxon(b, m)[1])
            except ValueError:
                p.append(1.0)
            mb, mm = np.nanmean(b), np.nanmean(m)
        better.append(mm < mb if lower_is_better else mm > mb)
    return multipletests(np.nan_to_num(p, nan=1.0), alpha=0.05, method="fdr_bh")[0] & np.array(better, bool)


def cov_state(state):
    """Shared-covariance parameters of a model state dict, float64: lambda (T, U, L), length-scales softplus(.) (L,)
    in bins and noise variances sigmoid(.) (T, U)."""
    def get(name):
        return np.asarray(state[f"full_model.cov_model.{name}"].cpu().numpy(), float)
    return get("lambda_matrix"), np.logaddexp(0, get("length_scales")), expit(get("noise"))   # stable softplus


def shared_block(lam, ls):
    """Shared block of the learned covariance, (T, U, T, U): sum over latents k of
    lam[t, u, k] exp(-(t - s)^2 / (2 ls_k^2)) lam[s, v, k] (CovModel.build_component_covariance)."""
    T = lam.shape[0]
    d = np.arange(T)[:, None] - np.arange(T)[None, :]
    kt = np.exp(-0.5 * (d[None] / ls[:, None, None]) ** 2)
    return np.einsum("tuk,kts,svk->tusv", lam, kt, lam)


def shared_variance_fraction(lam, noise):
    """trace(shared) / (trace(shared) + sum(1 + noise)); the kernel is 1 on its diagonal, so trace(shared) is the sum
    of the squared loadings."""
    shared = (lam ** 2).sum()
    return float(shared / (shared + (1.0 + noise).sum()))


def shared_summary(state):
    """Shared-covariance summary of one model state (port of proto_styles.shared_covariance and its summary lines)."""
    lam, ls, noise = cov_state(state)
    T, U, _ = lam.shape
    block = shared_block(lam, ls)
    shared = block.reshape(T * U, T * U)
    independent = 1.0 + noise.reshape(-1)
    loading = np.sqrt((lam ** 2).sum(axis=(0, 1)))
    ev = np.clip(np.linalg.eigvalsh(shared)[::-1], 0, None)
    keep = loading > 0.05 * loading.max()
    same_bin = np.mean([block[t, :, t, :] for t in range(T)], axis=0)
    var = np.mean([np.diag(block[t, :, t, :]) + independent.reshape(T, U)[t] for t in range(T)], axis=0)
    corr = same_bin / np.sqrt(var[:, None] * var[None, :])
    np.fill_diagonal(corr, np.nan)
    return {"fraction": shared_variance_fraction(lam, noise),
            "spectrum": np.cumsum(ev) / ev.sum(),
            "length_scales_s": ls[keep] * BIN_WIDTH, "loading_norm": loading[keep], "corr": corr}


def time_course(shap_z):
    """Mean over units of |shap_z|: (10, 21, U) -> (10, 21)."""
    return np.abs(shap_z).mean(axis=2)


def peak_times(curves, bin_times=BIN_TIMES):
    """Time of the maximum of each curve over the whole window."""
    return bin_times[np.argmax(curves, axis=1)]


def selectivity_table(sessions):
    """% of units selective per session x variable, and whether a session has at least one selective unit."""
    sig = [np.asarray(s["selectivity"]["significant"], bool) for s in sessions]
    pct = np.array([100.0 * x.mean(axis=1) for x in sig])
    return pct, np.array([x.any(axis=1) for x in sig])


def class_overlap(classes):
    """Counts of units per combination of the three task classes (movement excluded), plus "none"."""
    names = list(CLASSES)[1:]
    task = np.asarray(classes, bool)[1:]
    out = {}
    for r in (1, 2, 3):
        for combo in combinations(range(3), r):
            out["+".join(names[i] for i in combo)] = int(sum(
                all(task[i, u] if i in combo else not task[i, u] for i in range(3)) for u in range(task.shape[1])))
    out["none"] = int((~task.any(axis=0)).sum())
    return out


def mixed_fraction(classes):
    """Share of units with at least two task classes."""
    return float((np.asarray(classes, bool)[1:].sum(axis=0) >= 2).mean())


def _source_files(folder):
    files = [folder / f for f in _METRIC_FILES]
    optional = [folder / "mean_cov_lit_model_state.pkl", folder / "shap" / "shap_values_standardized_null.pkl"]
    optional += sorted((folder / "selectivity").glob("*.pkl"))
    return files + [p for p in optional if p.exists()]


def _selectivity(folder):
    """SHAP and selectivity arrays, or None unless every file is present (results still being written).
    min_effect is the standardized-effect threshold the selectivity analysis used (thresholds.pkl): a number, or "knee" with
    the threshold of every variable in min_effect_by_variable."""
    path = {k: folder / f for k, f in _SELECTIVITY_FILES.items()}
    if not all(p.exists() for p in path.values()):
        return None
    min_effect = _load(path["thresholds"])["min_effect"]
    threshold = {"min_effect": float(min_effect)} if min_effect != "knee" else {
        "min_effect": "knee", "min_effect_by_variable": np.asarray(_load(folder / "selectivity" / "min_effect_by_variable.pkl"), float)}
    return {"shap_z": np.asarray(_load(path["shap_z"]), float).mean(axis=0),
            "effect": np.asarray(_load(path["effect"]), float),
            "q": np.asarray(_load(path["q"]), float),
            "significant": np.asarray(_load(path["significant"]), bool),
            "classes": np.asarray(_load(path["classes"]), bool),
            **threshold}


def _load(path):
    with open(path, "rb") as f:
        return pickle.load(f)


def _build(session, folder, source_mtime):
    metric = {s: {m: {mod: np.asarray(_load(folder / f"{m}_unit_{s}_{mod}.pkl"), float) for mod in MODELS}
                  for m in METRICS} for s in SPLITS}
    trial = {s: {m: {mod: _load(folder / f"{m}_trial_{s}_{mod}.pkl") for mod in MODELS}
                 for m in METRICS} for s in SPLITS}

    def improved(a, b):
        return {s: {m: improved_units(trial[s][m][a], trial[s][m][b], m == "mse") for m in METRICS}
                for s in SPLITS}

    state = folder / "mean_cov_lit_model_state.pkl"
    return {
        "name": session,
        "monkey": session.split("_")[0],
        "n_units": len(metric["valid"]["r2"]["mean_cov"]),
        "n_trials_valid": len(trial["valid"]["correlation"]["mean_cov"][0]),
        "metric": metric,
        "improved": improved("mean", "mean_cov"),
        "improved_mean": improved("baseline", "mean"),
        "traces": {k: np.asarray(_load(folder / f"{v}.pkl")[0]) for k, v in _TRACE_FILES.items()},
        "shared": shared_summary(_load(state)[0]) if state.exists() else None,
        "selectivity": _selectivity(folder),
        "source_mtime": source_mtime,
        "derived_version": DERIVED_VERSION,
    }


def load_session(session, root=CACHE_ROOT, derived_root=DERIVED_ROOT):
    folder = Path(root) / session
    source_mtime = max(p.stat().st_mtime for p in _source_files(folder))
    derived = Path(derived_root) / f"{session}.pkl"
    if derived.exists():
        try:
            cached = _load(derived)
            if cached.get("derived_version") == DERIVED_VERSION and cached["source_mtime"] >= source_mtime:
                return cached
        except (EOFError, pickle.UnpicklingError, KeyError, AttributeError, ImportError):
            pass  # truncated or unreadable derived pickle: rebuild
    data = _build(session, folder, source_mtime)
    derived.parent.mkdir(parents=True, exist_ok=True)
    tmp = derived.with_name(derived.name + ".tmp")
    with open(tmp, "wb") as f:
        pickle.dump(data, f)
    os.replace(tmp, derived)
    return data


def set_selectivity_threshold(data, min_effect, root=CACHE_ROOT):
    """Select the units of the loaded sessions ({name: load_session(name)}) with this threshold instead of the one the analysis
    was saved with: a number, or "knee" for the pooled knee of the session's monkey. Changes `data` only, not the cache."""
    from src.helper_functions import selectivity_thresholds
    selectivity = {name: d["selectivity"] for name, d in data.items() if d["selectivity"] is not None}
    thresholds = selectivity_thresholds({name: s["effect"] for name, s in selectivity.items()}, min_effect)
    for name, s in selectivity.items():
        alpha = _load(Path(root) / name / _SELECTIVITY_FILES["thresholds"])["alpha"]
        s["min_effect"], s["min_effect_by_variable"] = min_effect, thresholds[name]
        s["significant"] = (s["q"] < alpha) & (s["effect"] >= thresholds[name][:, None])
        s["classes"] = np.array([s["significant"][[VARIABLES.index(v) for v in members]].any(axis=0) for members in CLASSES.values()])


def load_trials(session, root=CACHE_ROOT):
    """Cleaned trials written by export_trials, or None when trials.pkl is missing."""
    path = Path(root) / session / "trials.pkl"
    if not path.exists():
        return None
    return _load(path)


def export_trials(sessions, task_var_names, position_var_names, bin_times, root=CACHE_ROOT):
    """Write root/<name>/trials.pkl for every session dict; returns the written paths. Inputs are not changed."""
    paths = []
    for session in sessions.values():
        trials = {"spikes": session["spikes"], "task_vars": session["task_vars"], "task_var_names": task_var_names,
                  "position_vars": session["position_vars"], "position_var_names": position_var_names,
                  "unit_names": session["unit_names"], "trial_indices": session["trial_indices"],
                  "bin_times": bin_times}
        path = Path(root) / session["name"] / "trials.pkl"
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_name(path.name + ".tmp")
        with open(tmp, "wb") as f:
            pickle.dump(trials, f)
        os.replace(tmp, path)
        paths.append(path)
    return paths


ACCURACY_MEASURES = ("ratio", "relative", "difference", "effect_size", "z_score")


def unit_accuracy_and_shap(root=CACHE_ROOT, min_effect=None):
    """One row per unit of every session with metrics and selectivity results, read from the cache.

    How much better the mean model predicts the unit than the baseline (held-out correlation r, all folds):
    ratio = r_mean / r_baseline, relative = (r_mean - r_baseline) / |r_baseline|, difference = r_mean - r_baseline,
    effect_size = mean / SD over trials of the trial-wise difference, z_score = effect_size * sqrt(trials), which therefore
    grows with the number of trials by itself. shap_sum = null-standardized SHAP effect size summed over the 10 variables.
    none = selective for no reward-prediction, reward-outcome or action-planning variable (movement does not count): with the
    saved classes of the selectivity analysis, or, with min_effect given, for that standardized-effect threshold (a number, or "knee": the
    pooled knee of the unit's monkey)."""
    from src.helper_functions import selectivity_thresholds
    task = [VARIABLES.index(v) for c, members in CLASSES.items() if c != "movement" for v in members]
    tables = []
    sessions = list_sessions("all", need="selectivity", root=root)
    if min_effect is not None:
        thresholds = selectivity_thresholds(
            {s: np.asarray(_load(Path(root) / s / _SELECTIVITY_FILES["effect"]), float) for s in sessions}, min_effect)
    for session in sessions:
        folder = Path(root) / session
        r_base, r_mean = (np.asarray(_load(folder / f"correlation_unit_valid_{m}.pkl"), float) for m in ("baseline", "mean"))
        t_base, t_mean = (np.asarray(_load(folder / f"correlation_trial_valid_{m}.pkl"), float) for m in ("baseline", "mean"))
        effect = np.asarray(_load(folder / _SELECTIVITY_FILES["effect"]), float)
        if min_effect is None:
            selective = np.asarray(_load(folder / _SELECTIVITY_FILES["classes"]), bool)[1:]
        else:
            q, alpha = _load(folder / _SELECTIVITY_FILES["q"]), _load(folder / _SELECTIVITY_FILES["thresholds"])["alpha"]
            selective = ((np.asarray(q) < alpha) & (effect >= thresholds[session][:, None]))[task]
        gain = t_mean - t_base
        effect_size = np.nanmean(gain, axis=1) / np.nanstd(gain, axis=1, ddof=1)
        tables.append(pd.DataFrame({
            "session": session, "monkey": session.split("_")[0], "unit": np.arange(len(r_base)), "n_trials": gain.shape[1],
            "r_baseline": r_base, "r_mean": r_mean, "ratio": r_mean / r_base,
            "relative": (r_mean - r_base) / np.abs(r_base), "difference": r_mean - r_base, "effect_size": effect_size,
            "z_score": effect_size * np.sqrt(gain.shape[1]), "shap_sum": np.nansum(effect, axis=0),
            "none": ~selective.any(axis=0)}))
    return pd.concat(tables, ignore_index=True)


def accuracy_shap_stats(units, measure, min_units=8):
    """Spearman correlation of an accuracy measure with shap_sum: over all units, and inside each session (sessions with
    at least min_units units), where the number of trials is constant and cannot produce the relation."""
    within = [spearmanr(g[measure], g.shap_sum)[0] for _, g in units.groupby("session") if len(g) >= min_units]
    return {"rho": float(spearmanr(units[measure], units.shap_sum)[0]),
            "within_rho": float(np.median(within)) if within else np.nan,
            "n_positive": int(np.sum(np.array(within) > 0)), "n_sessions": len(within)}
