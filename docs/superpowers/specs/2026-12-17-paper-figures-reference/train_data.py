"""Builds proto/train_data.pkl: train R2 per unit and FDR-improved flags for every cached session. cwd = project."""
import sys, pickle, warnings
from pathlib import Path
import numpy as np
from scipy.stats import wilcoxon
from statsmodels.stats.multitest import multipletests
warnings.filterwarnings("ignore")
CACHE = Path("cache/real-analysis"); OUT = Path(sys.argv[1]) / "train_data.pkl"
load = lambda s, n: pickle.load(open(CACHE / s / f"{n}.pkl", "rb"))

def improved_units(trial_base, trial_model):
    """Same test as proto_styles.py (the notebook's): paired Wilcoxon per unit, BH-FDR over units, and better on average."""
    p, better = [], []
    for b, m in zip(trial_base, trial_model):
        b, m = np.nan_to_num(np.asarray(b, float)), np.nan_to_num(np.asarray(m, float))
        try:
            p.append(wilcoxon(b, m)[1])
        except ValueError:
            p.append(1.0)
        better.append(np.nanmean(m) > np.nanmean(b))
    return multipletests(np.nan_to_num(p, nan=1.0), alpha=0.05, method="fdr_bh")[0] & np.array(better)

T = {}
for s in sorted(p.name for p in CACHE.iterdir() if (p / "r2_unit_train_mean_cov.pkl").exists()):
    T[s] = {"r2_unit_mean": np.asarray(load(s, "r2_unit_train_mean")), "r2_unit_mean_cov": np.asarray(load(s, "r2_unit_train_mean_cov")),
            "improved": improved_units(load(s, "r2_trial_train_mean"), load(s, "r2_trial_train_mean_cov"))}
    print(s, len(T[s]["r2_unit_mean"]), T[s]["improved"].sum(), flush=True)
pickle.dump(T, open(OUT, "wb"))
