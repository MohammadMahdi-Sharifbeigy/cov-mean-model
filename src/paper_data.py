"""Real-data loader for the paper figures. Reads cache/real-analysis (read only), writes a derived cache."""
import os
import pickle
import warnings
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


def _source_files(folder):
    files = [folder / f"{m}_{kind}_{s}_{model}.pkl"
             for m in METRICS for kind in ("unit", "trial") for s in SPLITS for model in MODELS]
    files += [folder / f"{n}.pkl" for n in _TRACE_FILES.values()]
    return files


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

    return {
        "name": session,
        "monkey": session.split("_")[0],
        "n_units": len(metric["valid"]["r2"]["mean_cov"]),
        "n_trials_valid": len(trial["valid"]["correlation"]["mean_cov"][0]),
        "metric": metric,
        "improved": improved("mean", "mean_cov"),
        "improved_mean": improved("baseline", "mean"),
        "traces": {k: np.asarray(_load(folder / f"{v}.pkl")[0]) for k, v in _TRACE_FILES.items()},
        "shared": None,
        "selectivity": None,
        "source_mtime": source_mtime,
    }


def load_session(session, root=CACHE_ROOT, derived_root=DERIVED_ROOT):
    folder = Path(root) / session
    source_mtime = max(p.stat().st_mtime for p in _source_files(folder))
    derived = Path(derived_root) / f"{session}.pkl"
    if derived.exists():
        try:
            cached = _load(derived)
            if cached["source_mtime"] >= source_mtime:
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
