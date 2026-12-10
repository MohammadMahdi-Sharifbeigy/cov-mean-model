"""Export the data behind the synthetic-validation figures to CSV, for the R scripts in this folder.

Run from the project root with the project environment:
    env/Scripts/python.exe R/export_data.py

Nothing is retrained. The synthetic datasets are regenerated exactly as in mean-cov-model.ipynb
(same seed and cached GLM fits), and the fitted models are read from ./checkpoints. Output: R/data/*.csv.
Figure 2 needs no export: it reads metrics_csv/synthetic/ directly.
"""
import glob
import json
import math
import os
import sys
import tempfile
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import numpy as np
import pandas as pd
import scipy.io as sio
import torch
from scipy.stats import poisson

ROOT = Path(__file__).resolve().parents[1]
os.chdir(ROOT)
sys.path.insert(0, str(ROOT))

from src.classes import DotDict, SharedCovModel
from src.helper_functions import load_cache, seed_everything
from src.plot_functions import (_psth, bin_averaged_unit_covariance, get_covariance_matrix, plot_spike_summary,
                                task_tuning_map)
from src.synthethic import (
    generate_step1, generate_step2_poisson_binwise, generate_step3_glm_poisson,
    generate_step4_random_latent_bias, generate_step5_data, generate_step6_kronecker_poisson,
    predict_glm_means,
)

SEED = 1
OUT = ROOT / "R" / "data"
OUT.mkdir(parents=True, exist_ok=True)
seed_everything(SEED)
device = torch.device("cpu")


def save(df, name):
    df.to_csv(OUT / f"{name}.csv", index=False)
    print(f"  wrote R/data/{name}.csv ({len(df)} rows)")


# ---------------------------------------------------------------- data, as in notebook cells 4, 6 and 7
Conf = DotDict({
    "seed": SEED, "device": device, "data": {"start_time": -2, "end_time": 2},
    "training": {"batch_size": 32},
    "model_type": {"name": "mean",
                   "mean": {"n_hidden": 16, "n_heads": 2, "n_layers": 1, "nonlinearity": "gelu", "dropout": 0},
                   "cov": {"n_latent": 16}},
    "optimization": {"Adam": {"lr": 0.01, "weight_decay": 0},
                     "Reduce": {"factor": 0.5, "patience": 5, "min_lr": 1e-10}},
})
data = sio.loadmat("data.mat", squeeze_me=True, struct_as_record=False)
sess = 15
spikes = np.transpose(data["spikes"][sess], (1, 0, 2)) * 0.2
position_vars = np.transpose(data["position_vars"][sess], (1, 0, 2))
task_vars = np.transpose(data["task_vars"][sess], (1, 0))
task_var_names = list(data["task_var_names"])
unit_names = data["unit_names"][sess]
bin_times = data["bin_times"]
s0 = np.searchsorted(bin_times, -2, side="left")
s1 = np.searchsorted(bin_times, 2, side="right")
spikes, position_vars, bin_times = spikes[:, :, s0:s1], position_vars[:, :, s0:s1], bin_times[s0:s1]

keep_units = ~np.isin(unit_names, [14, 15, 82])
unit_names, spikes = unit_names[keep_units], spikes[:, keep_units]
finite = np.isfinite(spikes).all(axis=(1, 2)) & np.isfinite(position_vars).all(axis=(1, 2)) & np.isfinite(task_vars).all(axis=1)
pos_zero = (position_vars == 0).all(axis=(1, 2))
out_of_range = np.zeros(len(task_vars), dtype=bool)
for v in ["tunp", "tslp"]:
    x = task_vars[:, task_var_names.index(v)]
    out_of_range |= ~np.isfinite(x) | (x <= 2) | (x >= 60)
keep = finite & ~pos_zero & ~out_of_range
spikes, position_vars, task_vars = spikes[keep], position_vars[keep], task_vars[keep]

with tempfile.TemporaryDirectory() as tmp:   # the notebook's outlier filter; its plot goes to a temp folder
    bad_trials, bad_units = plot_spike_summary(
        spikes=spikes, file_name="spike-summary", file_path=tmp, metric="outlier_rate", k=5.0,
        unit_threshold=0.02, trial_threshold=0.02, unit_names=unit_names, trial_names=np.arange(spikes.shape[0]))
    matplotlib.pyplot.close("all")
tmask = np.ones(spikes.shape[0], dtype=bool); tmask[bad_trials] = False
umask = np.ones(spikes.shape[1], dtype=bool); umask[bad_units] = False
unit_names = unit_names[umask]
spikes = spikes[tmask][:, umask]
task_vars = task_vars[tmask]
position_vars = position_vars[tmask]          # cell 7 removes the outlier trials here too
for v in ["tunp", "tslp"]:
    task_vars[:, task_var_names.index(v)] = np.log(task_vars[:, task_var_names.index(v)])

T, N, K = spikes.shape
Conf.data.update({"n_bins": K, "n_units": N, "n_trials": T, "n_position_vars": position_vars.shape[1],
                  "n_dense_vars": 0, "n_sparse_vars": 0, "n_vars": position_vars.shape[1]})
print(f"data: {T} trials, {N} units, {K} bins")

# ---------------------------------------------------------------- synthetic datasets, as in notebook cells 91-100
spike_scale = 0.2
prep = {"counts": spikes / spike_scale, "spike_scale": spike_scale}
cols3 = [task_var_names.index(v) for v in ["tslp", "rew"]]
cols4 = [task_var_names.index(v) for v in ["tslp", "rew", "tunp"]]
X3, X4, X0 = task_vars[:, cols3], task_vars[:, cols4], np.zeros((T, 0))
betas3, betas4 = load_cache("betas_step3"), load_cache("betas_step4")
lam3, lam4 = predict_glm_means(betas3, X3, X0), predict_glm_means(betas4, X4, X0)
empirical_covs, residuals_real = load_cache("empirical_covs"), load_cache("residuals_real")

C = np.eye(N)
C[0:11, 11:22] = C[11:22, 0:11] = -0.90
C[0:11, 0:11] = C[11:22, 11:22] = 0.10
C[16:36, 16:36] = 0.12
C[30:50, 30:50] = 0.85
C[31:41, 6:16] = C[6:16, 31:41] = 0.85
np.fill_diagonal(C, 1.0)
w, V = np.linalg.eigh(C)
per_neuron_cov = V @ np.diag(np.clip(w, 1e-6, None)) @ V.T
per_bin_cov = np.exp(-np.abs(np.arange(K)[:, None] - np.arange(K)[None, :]) / 2.0)

Y5, z5 = generate_step5_data(prep, empirical_covs, residuals_real, lam3, seed=SEED, return_noise=True)
Y6, z6 = generate_step6_kronecker_poisson(lambda_hat=lam3, per_neuron_cov=per_neuron_cov, per_bin_cov=per_bin_cov,
                                          ridge=1e-6, seed=SEED, spike_scale=spike_scale, return_noise=True)
datasets = {
    "real": spikes,
    "step1": generate_step1(prep, seed=SEED),
    "step2": generate_step2_poisson_binwise(prep, seed=SEED),
    "step3": generate_step3_glm_poisson(prep, betas3, seed=SEED, X_dense=X3, X_sparse=X0),
    "step4": generate_step4_random_latent_bias(prep, lam4, seed=SEED),
    "step5": Y5,
    "step6": Y6,
}
pd.DataFrame({"unit": np.arange(N) + 1, "unit_name": unit_names}).to_csv(OUT / "unit_names.csv", index=False)


def matrix_rows(M, **cols):
    i, j = np.meshgrid(np.arange(M.shape[0]), np.arange(M.shape[1]), indexing="ij")
    return pd.DataFrame({**cols, "i": i.ravel() + 1, "j": j.ravel() + 1, "r": M.ravel()})


# ---------------------------------------------------------------- Figure 1: what each dataset contains
print("Figure 1 data")
# a: population raster as plot_population_raster (cell 157): the same n_trials_show=40 trials, drawn with
#    np.random.default_rng(1).choice and sorted, raw activity, colour limit = max over datasets of the 99th percentile
#    of the selected trials. (The notebook shows only units 1-63 because prep has no "n_units"; all 76 are exported.)
rng_raster = np.random.default_rng(1)
sel = np.sort(rng_raster.choice(T, min(40, T), replace=False))
raster_vmax = max(max(np.percentile(np.asarray(Y)[sel], 99) for Y in datasets.values()), 1e-9)
rows_raster = []
for name, Y in datasets.items():
    Ysel = np.asarray(Y, dtype=float)[sel]                                    # (40, N, K)
    tt, uu, bb = np.meshgrid(np.arange(len(sel)), np.arange(N), np.arange(K), indexing="ij")
    rows_raster.append(pd.DataFrame({"dataset": name, "trial_rank": tt.ravel() + 1, "unit": uu.ravel() + 1,
                                     "bin": bb.ravel() + 1, "value": Ysel.ravel()}))
raster = pd.concat(rows_raster)
raster["time"] = bin_times[raster["bin"].to_numpy() - 1]
raster["vmax"] = raster_vmax
save(raster, "fig1_raster")

# a (figure style): single trials, each unit z-scored over all trials and bins of its dataset (display normalisation of
#    the raw activity above; no statistic), for a few example trials
rows_z = []
for name, Y in datasets.items():
    Y = np.asarray(Y, dtype=float)
    Z = (Y - Y.mean(axis=(0, 2), keepdims=True)) / (Y.std(axis=(0, 2), keepdims=True) + 1e-12)
    for t in [0, 1, 2, 3, 4]:
        rows_z.append(matrix_rows(Z[t], dataset=name, trial=t).rename(columns={"i": "unit", "j": "bin", "r": "z"}))
raster_z = pd.concat(rows_z)
raster_z["time"] = bin_times[raster_z["bin"].to_numpy() - 1]
save(raster_z, "fig1_raster_z")

# b: trial-averaged activity, _psth (mean and s.e.m. over trials)
rows_psth = []
for name, Y in datasets.items():
    m, sem = _psth(np.asarray(Y, dtype=float))
    for u in range(N):
        rows_psth.append(pd.DataFrame({"dataset": name, "unit": u + 1, "time": bin_times, "rate": m[u], "sem": sem[u]}))
save(pd.concat(rows_psth), "fig1_psth")

# c: tuning maps as plot_task_tuning_maps with all datasets as conditions (reference = recorded data): task_tuning_map
#    per condition, units ordered by np.argsort(nan_to_num(nanmean(ref, axis=1))) (most negative at the bottom),
#    colour limit = 99th percentile of |r| over all maps (at least 1e-3), map similarity r to the reference.
rows_tune, rows_meta = [], []
for v in ["tslp", "rew"]:
    x = task_vars[:, task_var_names.index(v)]
    maps = {name: task_tuning_map(Y, x) for name, Y in datasets.items()}
    ref = maps["real"]
    order = np.argsort(np.nan_to_num(np.nanmean(ref, axis=1)))
    pooled_abs = np.concatenate([np.abs(m[np.isfinite(m)]).ravel() for m in maps.values()])
    vlim = max(float(np.percentile(pooled_abs, 99)) if pooled_abs.size else 1.0, 1e-3)
    for name, m in maps.items():
        sim = np.nan
        if name != "real":
            ok = np.isfinite(ref) & np.isfinite(m)
            if ok.sum() > 2 and np.std(ref[ok]) > 0 and np.std(m[ok]) > 0:
                sim = np.corrcoef(ref[ok], m[ok])[0, 1]
        rows_meta.append({"variable": v, "dataset": name, "vmax": vlim, "similarity": sim})
        mo = m[order]                                                          # row 0 = bottom of the image
        rr, bb = np.meshgrid(np.arange(N), np.arange(K), indexing="ij")
        rows_tune.append(pd.DataFrame({"variable": v, "dataset": name, "row": rr.ravel() + 1,
                                       "unit": order[rr.ravel()] + 1, "bin": bb.ravel() + 1, "r": mo.ravel()}))
tune = pd.concat(rows_tune)
tune["time"] = bin_times[tune["bin"].to_numpy() - 1]
save(tune, "fig1_tuning")
save(pd.DataFrame(rows_meta), "fig1_tuning_meta")

# ---------------------------------------------------------------- Figure 4: covariance recovery
# As the notebook's covariance diagnostics (cell 109), for both shared models (SHARED_COV_MODELS) of steps 4-6:
#   ground truth = np.cov of the injected noise z_noise in (bin, unit) order (step 4: Gaussian log-gain, step 5:
#   generate_step5_data noise, step 6: generate_step6_kronecker_poisson noise);
#   learned = get_covariance_matrix of the model of the last fold (results[step][label][-1]: fold 9, best-*.ckpt as
#   restored by cell 100, else last.ckpt);
#   both collapsed with bin_averaged_unit_covariance and coloured as plot_covariance_matrix_by_unit (aggregate="mean"):
#   linear scale, limit = largest |off-diagonal| value of each matrix.
print("Figure 4 data")
_, z4 = generate_step4_random_latent_bias(prep, lam4, seed=SEED, return_noise=True)
gt_noise = {"step4": z4, "step5": z5, "step6": z6}


def learned_covariance(step, label):
    ckdir = f"checkpoints/synthetic/{step}/{label.replace(' ', '_').replace('/', '-')}/fold_9/checkpoints"
    best = glob.glob(f"{ckdir}/best-*.ckpt")
    path = best[0] if best else f"{ckdir}/last.ckpt"
    model = SharedCovModel(Conf)
    state = torch.load(path, map_location="cpu", weights_only=False)["state_dict"]
    model.load_state_dict({k.split("cov_model.", 1)[1]: v for k, v in state.items() if ".cov_model." in k})
    with torch.no_grad():
        return get_covariance_matrix(model).numpy()


rows_cov = []
for step, z in gt_noise.items():
    z = np.asarray(z)
    true_cov = np.cov(z.transpose(0, 2, 1).reshape(z.shape[0], K * N), rowvar=False)
    mats = {"Ground truth": bin_averaged_unit_covariance(true_cov, K, N)}
    for label in ["Baseline / Shared", "Conditional / Shared"]:
        mats[label] = bin_averaged_unit_covariance(learned_covariance(step, label), K, N)
    for source, M in mats.items():
        off = M[~np.eye(N, dtype=bool)]
        vmax = np.nanmax(np.abs(off))
        if not np.isfinite(vmax) or vmax <= 0:
            vmax = np.nanmax(np.abs(M))
        if not np.isfinite(vmax) or vmax <= 0:
            vmax = 1.0
        d = matrix_rows(M, dataset=step, source=source).rename(columns={"r": "cov"})
        d["vmax"] = vmax
        rows_cov.append(d)
save(pd.concat(rows_cov), "fig4_covariance")

# ---------------------------------------------------------------- Figure 3: attribution recovery (step 3)
# Cell 141 of the notebook is executed verbatim (exact Shapley values of the generator, per_cell_corr and
# shap_recovery_table); the ensemble table is shap_recovery_table(np.nanmean(shap_values_permutations, 0)), as cell 153.
print("Figure 3 data")
nb_cells = json.load(open("mean-cov-model.ipynb", encoding="utf-8"))["cells"]
ns141 = {
    "np": np, "pd": pd, "task_vars": task_vars, "_task_var_names_list": task_var_names,
    "Conf": DotDict({"data": DotDict({"n_trials": T})}), "Conf_step3": DotDict({"seed": SEED}),
    "explain": load_cache("explain_step3"), "shap_values": load_cache("shap_values_step3"),
    "lambda_hat_step3": lam3, "spike_scale": spike_scale, "betas_step3": betas3,
}
exec(compile("".join(nb_cells[141]["source"]), "notebook_cell_141", "exec"), ns141)
shap_true = ns141["shap_true"]                                                # (T_valid, [tslp, rew], K, N)
shap_single = ns141["shap_values"]                                            # single run, (T_valid, 6, K, N)
shap_ens = np.nanmean(load_cache("shap_values_permutations_step3"), axis=0)   # mean over the refits (cell 153)
tables = {"single run": ns141["df_shap_recovery"], "ensemble": ns141["shap_recovery_table"](shap_ens)}

rows_sum = []
for label, tab in tables.items():
    for var in tab.columns:
        for stat, value in tab[var].items():
            rows_sum.append({"model": label, "variable": var, "statistic": stat, "value": float(value)})

rows_cells, rows_pool = [], []
for i, (var, vi) in enumerate([("tslp", 4), ("rew", 5)]):
    s_true, s_mod = shap_true[:, i], shap_ens[:, vi]
    kk, nn = np.meshgrid(np.arange(K), np.arange(N), indexing="ij")
    # mean |SHAP| maps, as "ground-truth-effect" and "predicted-mean-abs-shap" in cell 153
    rows_cells.append(pd.DataFrame({
        "variable": var, "bin": kk.ravel() + 1, "time": bin_times[kk.ravel()], "unit": nn.ravel() + 1,
        "true_mean_abs": np.abs(s_true).mean(axis=0).ravel(), "model_mean_abs": np.abs(s_mod).mean(axis=0).ravel()}))
    rows_pool.append(pd.DataFrame({"variable": var, "true": s_true.ravel(), "model": s_mod.ravel()}))
save(pd.concat(rows_cells), "fig3_cells")
save(pd.concat(rows_pool), "fig3_pooled")
save(pd.DataFrame(rows_sum), "fig3_summary")

# ---------------------------------------------------------------- Supplementary figures
print("Supplementary data")
import copy
from torch.utils.data import DataLoader
from src.classes import LitModel
from src.helper_functions import _build_datasets_from_indices, predict_loader

STEPS = ["step1", "step2", "step3", "step4", "step5", "step6"]
FIVE_MODELS = [("zero", "identity", "Zero / Identity"), ("baseline", "identity", "Baseline / Identity"),
               ("baseline", "shared", "Baseline / Shared"), ("conditional", "identity", "Conditional / Identity"),
               ("conditional", "shared", "Conditional / Shared")]
model_dir = lambda label: label.replace(" ", "_").replace("/", "-")

# S1: training curves, from the History callback of the checkpoint the notebook restores (best-*.ckpt, else last.ckpt)
rows = []
for step in STEPS:
    for _, _, label in FIVE_MODELS:
        for fold in range(10):
            ckdir = f"checkpoints/synthetic/{step}/{model_dir(label)}/fold_{fold}/checkpoints"
            best = glob.glob(f"{ckdir}/best-*.ckpt")
            path = best[0] if best else f"{ckdir}/last.ckpt"
            if not os.path.exists(path):
                continue
            cbs = torch.load(path, map_location="cpu", weights_only=False).get("callbacks", {})
            key = next((k for k in cbs if "History" in k), None)
            if key is None:
                continue
            h = cbs[key]["history"]
            n = len(h.get("epoch", []))
            rows.append(pd.DataFrame({"step": step, "model": label, "fold": fold, "epoch": h["epoch"],
                                      "train": h.get("train_loss_epoch", [np.nan] * n),
                                      "valid": h.get("valid_loss_epoch", [np.nan] * n)}))
save(pd.concat(rows), "supp_training")

# S3: learned covariance parameters of Conditional / Shared, last fold (results[step][label][-1] in the notebook):
#   length-scales = get_cov_length_scales (softplus), as plot_cov_length_scales;
#   loadings = get_cov_loading_matrices, transposed to (latent, bin x unit) as plot_cov_loading_matrix;
#   noise variance = sigmoid(noise), as plot_cov_noise.
from src.plot_functions import get_cov_length_scales, get_cov_loading_matrices
rows_ls, rows_load, rows_noise = [], [], []
for step in STEPS:
    ckdir = f"checkpoints/synthetic/{step}/Conditional_-_Shared/fold_9/checkpoints"
    best = glob.glob(f"{ckdir}/best-*.ckpt")
    path = best[0] if best else f"{ckdir}/last.ckpt"
    cov_model = SharedCovModel(Conf)
    state = torch.load(path, map_location="cpu", weights_only=False)["state_dict"]
    cov_model.load_state_dict({k.split("cov_model.", 1)[1]: v for k, v in state.items() if ".cov_model." in k})
    with torch.no_grad():
        ls = np.concatenate([x.detach().cpu().numpy() for x in get_cov_length_scales(cov_model).values()])
        load = np.concatenate([lm.detach().cpu().numpy().transpose(2, 0, 1).reshape(lm.size(-1), -1)
                               for lm in get_cov_loading_matrices(cov_model).values()], axis=0)   # (latent, K*N)
        noise = torch.sigmoid(cov_model.noise).detach().cpu().numpy()                             # (K, N)
    rows_ls.append(pd.DataFrame({"step": step, "latent": np.arange(len(ls)) + 1, "length_scale": ls}))
    ll, ff = np.meshgrid(np.arange(load.shape[0]), np.arange(load.shape[1]), indexing="ij")
    rows_load.append(pd.DataFrame({"step": step, "latent": ll.ravel() + 1, "feature": ff.ravel() + 1,
                                   "bin": ff.ravel() // N + 1, "unit": ff.ravel() % N + 1, "loading": load.ravel()}))
    rows_noise.append(matrix_rows(noise, step=step).rename(columns={"i": "bin", "j": "unit", "r": "noise"}))
save(pd.concat(rows_ls), "supp_cov_latents")
save(pd.concat(rows_load), "supp_cov_loadings")
noise = pd.concat(rows_noise)
noise["time"] = bin_times[noise["bin"].to_numpy() - 1]
save(noise, "supp_cov_noise")

# S2: single-trial predictions on the last fold's validation trials, as in the notebook's prediction plots
PRED_TRIALS = [11, 47]
blocks = ns141["fold_blocks"]                 # k-fold split of prepare_kfold_datasets, as computed in cell 141
valid_idx9, train_idx9 = blocks[9], np.concatenate(blocks[:9])
dense_idx, sparse_idx = [0, 1, 2], [3, 4, 5]
rows = []
for step in STEPS:
    if step in ("step1", "step2"):
        d_cols, s_cols = dense_idx, sparse_idx
    else:
        d_cols = [c for c in dense_idx if c in cols3]
        s_cols = [c for c in sparse_idx if c in cols3]
    X_d = task_vars[:, d_cols] if d_cols else np.zeros((T, 0))
    X_s = task_vars[:, s_cols] if s_cols else np.zeros((T, 0))
    conf = copy.deepcopy(Conf)
    conf.data.update({"n_dense_vars": len(d_cols), "n_sparse_vars": len(s_cols),
                      "n_vars": position_vars.shape[1] + len(d_cols) + len(s_cols)})
    _, valid_ds, y_mean = _build_datasets_from_indices(conf, position_vars, X_d, X_s, np.asarray(datasets[step]),
                                                       train_idx9, valid_idx9)
    loader = DataLoader(valid_ds, batch_size=32, shuffle=False, num_workers=0)
    for mean_m, cov_m, label in FIVE_MODELS:
        ckdir = f"checkpoints/synthetic/{step}/{model_dir(label)}/fold_9/checkpoints"
        best = glob.glob(f"{ckdir}/best-*.ckpt")
        lit = LitModel(conf, mean_m, cov_m)
        lit.load_state_dict(torch.load(best[0] if best else f"{ckdir}/last.ckpt", map_location="cpu",
                                       weights_only=False)["state_dict"], strict=False)
        Y_v, Y_hat = predict_loader(conf, lit, loader, y_mean, "others" if cov_m == "shared" else "mean")
        for t in PRED_TRIALS:
            if label == FIVE_MODELS[0][2]:
                rows.append(matrix_rows(Y_v[t], step=step, model="data", trial=t))
            rows.append(matrix_rows(Y_hat[t], step=step, model=label, trial=t))
    print(f"  {step}: predictions done")
pred = pd.concat(rows).rename(columns={"i": "bin", "j": "unit", "r": "value"})
pred["time"] = bin_times[pred["bin"].to_numpy() - 1]
save(pred, "supp_predictions")
print("done")
