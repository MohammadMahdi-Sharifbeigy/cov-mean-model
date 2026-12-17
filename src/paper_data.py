"""Real-data loader for the paper figures. Reads cache/real-analysis (read only), writes a derived cache."""
import os
import pickle
import warnings
from itertools import combinations
from pathlib import Path

import numpy as np
from scipy.stats import wilcoxon
from statsmodels.stats.multitest import multipletests

CACHE_ROOT = Path("cache/real-analysis")
DERIVED_ROOT = Path("cache/paper-figures")
EXCLUDED_SESSIONS = ("Tony_07Dec15_block1",)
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
DERIVED_VERSION = 2  # bump when the session dict schema changes
METRICS = ("correlation", "r2", "mse")
MODELS = ("baseline", "mean", "mean_cov")
SPLITS = ("train", "valid")
EXAMPLE = {"Tony": "Tony_04Mar16_block1", "Gin": "Gin_30Sep15_block1", "all": "Tony_04Mar16_block1"}

_TRACE_FILES = {"Y": "Y_valid_mean", "baseline": "Y_valid_baseline_hat",
                "mean": "Y_valid_mean_hat", "mean_cov": "Y_valid_mean_cov_hat"}


def list_sessions(group, need="metrics", root=CACHE_ROOT):
    """Tony sessions sorted, then Gin sessions sorted, filtered by group ("Tony", "Gin" or "all")."""
    required = ["r2_unit_valid_mean_cov.pkl"]
    if need == "selectivity":
        required.append("selectivity/variable_selectivity_significant.pkl")
    names = [p.name for p in Path(root).iterdir()
             if p.is_dir() and p.name not in EXCLUDED_SESSIONS and all((p / r).exists() for r in required)]
    out = []
    for monkey in ("Tony", "Gin"):
        if group in ("all", monkey):
            out += sorted(n for n in names if n.split("_")[0] == monkey)
    return out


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


def shared_summary(state):
    """Shared-covariance summary of one model state (port of proto_styles.shared_covariance and its summary lines)."""
    lam = np.asarray(state["full_model.cov_model.lambda_matrix"].cpu().numpy(), float)
    ls = np.logaddexp(0, state["full_model.cov_model.length_scales"].cpu().numpy())  # stable softplus
    noise = 1 / (1 + np.exp(-state["full_model.cov_model.noise"].cpu().numpy()))
    T, U, _ = lam.shape
    d = np.arange(T)[:, None] - np.arange(T)[None, :]
    kt = np.exp(-0.5 * (d[None] / ls[:, None, None]) ** 2)
    block = np.einsum("tuk,kts,svk->tusv", lam, kt, lam)
    shared = block.reshape(T * U, T * U)
    independent = 1.0 + noise.reshape(-1)
    loading = np.sqrt((lam ** 2).sum(axis=(0, 1)))
    ev = np.clip(np.linalg.eigvalsh(shared)[::-1], 0, None)
    keep = loading > 0.05 * loading.max()
    same_bin = np.mean([block[t, :, t, :] for t in range(T)], axis=0)
    var = np.mean([np.diag(block[t, :, t, :]) + independent.reshape(T, U)[t] for t in range(T)], axis=0)
    corr = same_bin / np.sqrt(var[:, None] * var[None, :])
    np.fill_diagonal(corr, np.nan)
    return {"fraction": float(np.trace(shared) / (np.trace(shared) + independent.sum())),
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
    files = [folder / f"{m}_{kind}_{s}_{model}.pkl"
             for m in METRICS for kind in ("unit", "trial") for s in SPLITS for model in MODELS]
    files += [folder / f"{n}.pkl" for n in _TRACE_FILES.values()]
    optional = [folder / "mean_cov_lit_model_state.pkl", folder / "shap" / "shap_values_standardized_null.pkl"]
    optional += sorted((folder / "selectivity").glob("*.pkl"))
    return files + [p for p in optional if p.exists()]


def _selectivity(folder):
    sel = folder / "selectivity"
    if not (sel / "variable_selectivity_significant.pkl").exists():
        return None
    return {"shap_z": np.asarray(_load(folder / "shap" / "shap_values_standardized_null.pkl"), float).mean(axis=0),
            "effect": np.asarray(_load(sel / "variable_selectivity_standardized_null.pkl"), float),
            "q": np.asarray(_load(sel / "variable_selectivity_q.pkl"), float),
            "significant": np.asarray(_load(sel / "variable_selectivity_significant.pkl"), bool),
            "classes": np.asarray(_load(sel / "class_selectivity_significant.pkl"), bool)}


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
