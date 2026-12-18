"""Data behind the synthetic-validation figures (Figs 1 and 2 of the paper).

Port of the computing parts of ``R/export_data.py`` (the CSV writing is not ported). Nothing is retrained: the six
synthetic datasets are regenerated as in ``mean-cov-model.ipynb`` (seed 1, cached GLM fits), and the fitted models are
read from ``checkpoints/synthetic/{step}/{label}/fold_{k}/``. Paths are anchored at the project root, so the module does
not depend on the working directory.

Axis orders: counts, injected noise and tuning maps are (trials, units, bins) / (units, bins), as the generators return
them; SHAP arrays are (trials, bins, units) / (bins, units), as the model and notebook cell 141 hold them.

Expensive work (``prepare``, the datasets ``covariance_pair`` needs, checkpoint states, ``attribution_recovery``) is
cached in-process; nothing is written to disk.
"""
import functools
import glob
import pickle
import warnings
from pathlib import Path

import numpy as np
import scipy.io as sio
import torch
from scipy.stats import poisson

from src.paper_data import improved_units
from src.plot_functions import bin_averaged_unit_covariance, plot_spike_summary, task_tuning_map
from src.synthethic import (generate_step1, generate_step2_poisson_binwise, generate_step3_glm_poisson,
                            generate_step4_random_latent_bias, generate_step5_data, generate_step6_kronecker_poisson,
                            predict_glm_means)

ROOT = Path(__file__).resolve().parents[1]
SEED = 1
SPIKE_SCALE = 0.2
N_FOLDS = 10
STEPS = ("step1", "step2", "step3", "step4", "step5", "step6")
MODEL_LABELS = ("Zero / Identity", "Baseline / Identity", "Baseline / Shared", "Conditional / Identity",
                "Conditional / Shared")
_METRIC_KEYS = {"correlation": "corr", "r2": "r2", "mse": "mse"}
_SHAP_VARIABLES = (("tslp", 4), ("rew", 5))   # variable, index on the SHAP variable axis (cell 141)


def _cache(name):
    with open(ROOT / "cache" / f"{name}.pkl", "rb") as f:
        return pickle.load(f)


@functools.lru_cache(maxsize=None)
def prepare():
    """Recorded session 15 cleaned as in notebook cells 4, 6 and 7 (``export_data.py:52-103``).

    Returns spikes (T, N, K) in model units (counts x 0.2), position_vars, task_vars (tunp, tslp log-transformed),
    task_var_names, unit_names, bin_times and ``prep`` = {"counts", "spike_scale"} for the generators.
    The outlier filter is ``plot_spike_summary(..., plot=False)``: the same trials and units, without the plot.
    """
    data = sio.loadmat(ROOT / "data.mat", squeeze_me=True, struct_as_record=False)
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
    finite = (np.isfinite(spikes).all(axis=(1, 2)) & np.isfinite(position_vars).all(axis=(1, 2))
              & np.isfinite(task_vars).all(axis=1))
    pos_zero = (position_vars == 0).all(axis=(1, 2))
    out_of_range = np.zeros(len(task_vars), dtype=bool)
    for v in ["tunp", "tslp"]:
        x = task_vars[:, task_var_names.index(v)]
        out_of_range |= ~np.isfinite(x) | (x <= 2) | (x >= 60)
    keep = finite & ~pos_zero & ~out_of_range
    spikes, position_vars, task_vars = spikes[keep], position_vars[keep], task_vars[keep]

    bad_trials, bad_units = plot_spike_summary(
        spikes=spikes, file_name="spike-summary", file_path=None, metric="outlier_rate", k=5.0,
        unit_threshold=0.02, trial_threshold=0.02, unit_names=unit_names, trial_names=np.arange(spikes.shape[0]),
        plot=False)
    tmask = np.ones(spikes.shape[0], dtype=bool)
    tmask[bad_trials] = False
    umask = np.ones(spikes.shape[1], dtype=bool)
    umask[bad_units] = False
    unit_names = unit_names[umask]
    spikes = spikes[tmask][:, umask]
    task_vars = task_vars[tmask]
    position_vars = position_vars[tmask]
    for v in ["tunp", "tslp"]:
        task_vars[:, task_var_names.index(v)] = np.log(task_vars[:, task_var_names.index(v)])

    return {"spikes": spikes, "position_vars": position_vars, "task_vars": task_vars,
            "task_var_names": task_var_names, "unit_names": unit_names, "bin_times": bin_times,
            "prep": {"counts": spikes / SPIKE_SCALE, "spike_scale": SPIKE_SCALE}}


def _glm_inputs(prep, variables):
    """Task-variable design (T, V) and its cached GLM fit's rates (T, N, K) (``export_data.py:107-111``)."""
    tv, names = prep["task_vars"], prep["task_var_names"]
    X = tv[:, [names.index(v) for v in variables]]
    betas = _cache("betas_step3" if len(variables) == 2 else "betas_step4")
    return X, betas, predict_glm_means(betas, X, np.zeros((len(tv), 0)))


def generate_all(prep, seed=SEED):
    """The six synthetic datasets (``export_data.py:104-136``, notebook cells 91-100).

    Returns {step: {"counts": (T, N, K)}}; steps 4-6 also hold "noise" (T, N, K), the injected shared noise used as
    ground truth (``export_data.py:220-221``). Step 4 is drawn once with ``return_noise=True``; its counts are identical
    to the ``return_noise=False`` call (generator docstring).
    """
    p = prep["prep"]
    T, N, K = prep["spikes"].shape
    X3, betas3, lam3 = _glm_inputs(prep, ["tslp", "rew"])
    _, _, lam4 = _glm_inputs(prep, ["tslp", "rew", "tunp"])
    X0 = np.zeros((T, 0))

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

    Y4, z4 = generate_step4_random_latent_bias(p, lam4, seed=seed, return_noise=True)
    Y5, z5 = generate_step5_data(p, _cache("empirical_covs"), _cache("residuals_real"), lam3, seed=seed,
                                 return_noise=True)
    Y6, z6 = generate_step6_kronecker_poisson(lambda_hat=lam3, per_neuron_cov=per_neuron_cov,
                                              per_bin_cov=per_bin_cov, ridge=1e-6, seed=seed,
                                              spike_scale=SPIKE_SCALE, return_noise=True)
    return {
        "step1": {"counts": generate_step1(p, seed=seed)},
        "step2": {"counts": generate_step2_poisson_binwise(p, seed=seed)},
        "step3": {"counts": generate_step3_glm_poisson(p, betas3, seed=seed, X_dense=X3, X_sparse=X0)},
        "step4": {"counts": Y4, "noise": z4},
        "step5": {"counts": Y5, "noise": z5},
        "step6": {"counts": Y6, "noise": z6},
    }


@functools.lru_cache(maxsize=None)
def _default_datasets():
    return generate_all(prepare())


def load_results():
    """``cache/synth_results.pkl``: {step: {label: [{"fold", "corr", "r2", "mse"}, ...10 folds]}}.

    Each metric is the validation within-trial metric of one fold, a list over units of lists over that fold's
    validation trials (76 trials in folds 0-4, 75 in folds 5-9); variant "others" (notebook cells 100-101).
    """
    return _cache("synth_results")


def fold_metric(results, step, label, metric="correlation"):
    """Per fold, the median over units of each unit's mean over trials of the within-trial metric (spec §8a.5).

    Undefined values stay NaN and are skipped (nanmean, nanmedian): the Zero / Identity model's prediction is
    constant within a trial for most units, so its correlation is NaN for every trial of those units.
    """
    out = []
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)  # all-NaN units (Zero / Identity correlation)
        for fold in results[step][label]:
            out.append(np.nanmedian(np.nanmean(np.asarray(fold[_METRIC_KEYS[metric]], float), axis=1)))
    return np.array(out)


def fold_trial_indices(n_trials, seed=SEED):
    """Validation trials of each of the ``N_FOLDS`` folds, as ``prepare_kfold_datasets`` splits them: a seeded
    permutation cut into folds whose sizes differ by at most one (the first ``n_trials % N_FOLDS`` are one larger)."""
    fold_sizes = np.full(N_FOLDS, n_trials // N_FOLDS)
    fold_sizes[: n_trials % N_FOLDS] += 1
    return np.split(np.random.default_rng(seed).permutation(n_trials), np.cumsum(fold_sizes)[:-1])


def improved_fraction(results, step, label_base, label_model, metric):
    """Fraction of units improved by label_model over label_base, as the notebook's
    ``plot_model_metric_improvement``: per unit, the validation trials of all folds pooled, then
    ``paper_data.improved_units`` (paired Wilcoxon over the pooled trials, BH-FDR over units, significant and better).
    """
    key = _METRIC_KEYS[metric]
    base, model = (np.concatenate([np.asarray(f[key], float) for f in results[step][label]], axis=1)
                   for label in (label_base, label_model))
    return float(improved_units(base, model, metric == "mse").mean())


def example_trial(datasets, trial):
    """One trial of every dataset, (units, bins), each unit z-scored over all trials and bins of its dataset
    (``export_data.py:164-171``)."""
    out = {}
    for step, d in datasets.items():
        Y = np.asarray(d["counts"], dtype=float)
        Z = (Y - Y.mean(axis=(0, 2), keepdims=True)) / (Y.std(axis=(0, 2), keepdims=True) + 1e-12)
        out[step] = Z[trial]
    return out


def tuning_maps(prep, datasets):
    """Tuning maps as ``plot_task_tuning_maps`` with the recorded data as reference (``export_data.py:184-209``).

    Returns {variable: {"maps": {"real", step...: (N, K) r}, "order": unit order (most negative mean tuning of the
    recorded map first), "vmax": 99th percentile of |r| over all maps (at least 1e-3), "similarity": {name: r of the
    map with the recorded map; NaN for "real"}}} for tslp and rew.
    """
    conditions = {"real": prep["spikes"], **{step: d["counts"] for step, d in datasets.items()}}
    out = {}
    for v in ["tslp", "rew"]:
        x = prep["task_vars"][:, prep["task_var_names"].index(v)]
        maps = {name: task_tuning_map(Y, x) for name, Y in conditions.items()}
        ref = maps["real"]
        order = np.argsort(np.nan_to_num(np.nanmean(ref, axis=1)))
        pooled_abs = np.concatenate([np.abs(m[np.isfinite(m)]).ravel() for m in maps.values()])
        vlim = max(float(np.percentile(pooled_abs, 99)) if pooled_abs.size else 1.0, 1e-3)
        similarity = {}
        for name, m in maps.items():
            sim = np.nan
            if name != "real":
                ok = np.isfinite(ref) & np.isfinite(m)
                if ok.sum() > 2 and np.std(ref[ok]) > 0 and np.std(m[ok]) > 0:
                    sim = np.corrcoef(ref[ok], m[ok])[0, 1]
            similarity[name] = sim
        out[v] = {"maps": maps, "order": order, "vmax": vlim, "similarity": similarity}
    return out


@functools.lru_cache(maxsize=None)
def _cov_state(step, label, fold):
    """Shared-covariance parameters of one fitted model: the checkpoint the notebook restores (cell 100):
    the first ``best-*.ckpt`` in name order, else ``last.ckpt`` (``export_data.py:224-232``).

    Returns lambda (K, N, L), length-scales softplus(.) (L,) and noise variances sigmoid(.) (K, N), as float64.
    """
    ckdir = (ROOT / "checkpoints" / "synthetic" / step / label.replace(" ", "_").replace("/", "-")
             / f"fold_{fold}" / "checkpoints")
    best = sorted(glob.glob(str(ckdir / "best-*.ckpt")))
    state = torch.load(best[0] if best else ckdir / "last.ckpt", map_location="cpu", weights_only=False)["state_dict"]
    lam = state["full_model.cov_model.lambda_matrix"].double()
    ls = torch.nn.functional.softplus(state["full_model.cov_model.length_scales"].double())
    noise = torch.sigmoid(state["full_model.cov_model.noise"].double())
    return lam.numpy(), ls.numpy(), noise.numpy()


def _shared_covariance(step, label, fold):
    """Shared block of the learned covariance, (K*N, K*N) in (bin, unit) order
    (``CovModel.build_component_covariance``)."""
    lam, ls, _ = _cov_state(step, label, fold)
    K, N, _ = lam.shape
    d = np.arange(K)[None, :] - np.arange(K)[:, None]
    kernel = np.exp(-0.5 * (d[None] / ls[:, None, None]) ** 2)
    return np.einsum("tuk,kts,svk->tusv", lam, kernel, lam).reshape(K * N, K * N)


def _learned_covariance(step, label, fold):
    """Learned covariance as ``get_covariance_matrix`` of the restored ``SharedCovModel``: the shared block plus the
    identity and the noise variances on the diagonal. Only the diagonal differs from the shared block."""
    cov = _shared_covariance(step, label, fold)
    cov[np.diag_indices(len(cov))] += 1.0 + _cov_state(step, label, fold)[2].ravel()
    return cov


@functools.lru_cache(maxsize=None)
def _true_covariance(step):
    """np.cov over trials of the injected noise in (bin, unit) order, (K*N, K*N) (``export_data.py:236-238``)."""
    z = np.asarray(_default_datasets()[step]["noise"])
    T, N, K = z.shape
    return np.cov(z.transpose(0, 2, 1).reshape(T, K * N), rowvar=False)


def covariance_pair(step, label="Conditional / Shared"):
    """(truth, learned) same-bin unit x unit covariance averaged over bins, (N, N), for steps 4-6
    (``export_data.py:211-252``): truth from the injected noise, learned from the last fold (fold 9). The learned
    diagonal includes the model's identity and noise terms, which the injected-noise truth has no counterpart for, so
    take colour limits from the off-diagonal values (as ``export_data.py:243-248``)."""
    truth = _true_covariance(step)
    learned = _learned_covariance(step, label, N_FOLDS - 1)
    K = len(prepare()["bin_times"])
    N = truth.shape[0] // K
    return bin_averaged_unit_covariance(truth, K, N), bin_averaged_unit_covariance(learned, K, N)


def bin_covariance_pair(step, label):
    """(truth, learned) same-unit bin x bin covariance averaged over units, (K, K), last fold, steps 4-6.

    The learned matrix is the shared block only (no identity or noise variances), so its time structure is not hidden
    under the identity term on the diagonal and it compares like with like with the injected noise.
    """
    K = len(prepare()["bin_times"])
    out = []
    for cov in (_true_covariance(step), _shared_covariance(step, label, N_FOLDS - 1)):
        N = cov.shape[0] // K
        out.append(np.einsum("aibi->ab", cov.reshape(K, N, K, N)) / N)
    return tuple(out)


def shared_fraction(step, label):
    """Learned shared variance as a fraction of the total, per fold (n_folds,).

    Same definition as ``paper_data.shared_summary``: trace(shared) / (trace(shared) + sum(1 + noise)); the kernel is 1
    on its diagonal, so trace(shared) = sum of the squared loadings.
    """
    out = []
    for fold in range(N_FOLDS):
        lam, _, noise = _cov_state(step, label, fold)
        shared = (lam ** 2).sum()
        out.append(shared / (shared + (1.0 + noise).sum()))
    return np.array(out)


def cov_parameters(step, label):
    """Learned covariance parameters of the last fold (``export_data.py:324-352``): "length_scales" (L,) in bins,
    "loadings" (L, K*N) in (bin, unit) order, "loading_norm" (L,) and "noise" variances (K, N)."""
    lam, ls, noise = _cov_state(step, label, N_FOLDS - 1)
    loadings = lam.transpose(2, 0, 1).reshape(lam.shape[-1], -1)
    return {"length_scales": ls, "loadings": loadings, "loading_norm": np.linalg.norm(loadings, axis=1),
            "noise": noise}


def attribution_recovery(ensemble=True):
    """Model SHAP vs the generator's exact Shapley values, dataset 3, fold-0 validation trials
    (``export_data.py:254-288``; notebook cell 141 ported, cell 153 for the ensemble).

    The model SHAP is the single run (``shap_values_step3``) or, with ``ensemble``, the mean over the refits
    (``shap_values_permutations_step3``). Returns {"tslp", "rew"}: {"exact", "model": (T_valid, K, N),
    "exact_map", "model_map": mean |SHAP| over trials (K, N), "r2" (pooled), "slope" (model on exact, through the
    origin), "pattern_r" (r of the mean |SHAP| maps)}. Cached per value of ``ensemble``.
    """
    return _attribution_recovery(bool(ensemble))


@functools.lru_cache(maxsize=None)
def _exact_shap():
    """Exact two-player Shapley values (tslp, rew) of the dataset-3 generator, (T_valid, 2, K, N) (cell 141)."""
    prep = prepare()
    T = len(prep["task_vars"])
    x_raw, betas3, lam3 = _glm_inputs(prep, ["tslp", "rew"])
    explain = _cache("explain_step3")

    # Fold-0 train/valid trials, split exactly as in prepare_kfold_datasets
    fold_blocks = fold_trial_indices(T)
    valid_idx, train_idx = fold_blocks[0], np.concatenate(fold_blocks[1:])
    x_bg, x_ex = x_raw[train_idx], x_raw[valid_idx]
    assert np.allclose(explain[1][:, 0], (x_ex[:, 0] - x_bg[:, 0].mean()) / (x_bg[:, 0].std() + 1e-8), atol=1e-4), \
        "`explain` is not the fold-0 validation set of Step 3"

    # E[2 sqrt(spike_scale * C + 3/8)] for C ~ Poisson(lambda), tabulated on a log-lambda grid
    lambda_grid = np.exp(np.linspace(np.log(1e-8), np.log(4 * lam3.max() + 10), 4000))
    counts_grid = np.arange(int(lambda_grid[-1] + 12 * np.sqrt(lambda_grid[-1]) + 30))
    anscombe_grid = 2 * np.sqrt(SPIKE_SCALE * counts_grid + 3 / 8)
    expected_anscombe = np.array([poisson.pmf(counts_grid, lam) @ anscombe_grid for lam in lambda_grid])

    def generator_mean(tslp, rew):
        """Raw tslp, rew (n,) -> expected model target (n, K, N)."""
        eta = (betas3[None, ..., 0] + tslp[:, None, None] * betas3[None, ..., 1]
               + rew[:, None, None] * betas3[None, ..., 2])
        lam = np.exp(np.clip(eta, -30, 30))
        return np.interp(np.log(lam), np.log(lambda_grid), expected_anscombe).transpose(0, 2, 1)

    # Exact two-player Shapley values (tslp, rew) with the training trials as background
    v_empty = generator_mean(x_bg[:, 0], x_bg[:, 1]).mean(axis=0)
    shap_true = np.zeros((len(x_ex), 2) + v_empty.shape)
    for t in range(len(x_ex)):
        v_tslp = generator_mean(np.full(len(x_bg), x_ex[t, 0]), x_bg[:, 1]).mean(axis=0)
        v_rew = generator_mean(x_bg[:, 0], np.full(len(x_bg), x_ex[t, 1])).mean(axis=0)
        v_both = generator_mean(x_ex[[t], 0], x_ex[[t], 1])[0]
        shap_true[t, 0] = 0.5 * ((v_tslp - v_empty) + (v_both - v_rew))
        shap_true[t, 1] = 0.5 * ((v_rew - v_empty) + (v_both - v_tslp))

    return shap_true


@functools.lru_cache(maxsize=None)
def _attribution_recovery(ensemble):
    shap_true = _exact_shap()
    if ensemble:
        shap_model = np.nanmean(_cache("shap_values_permutations_step3"), axis=0)
    else:
        shap_model = np.asarray(_cache("shap_values_step3"))

    out = {}
    for i, (var, idx) in enumerate(_SHAP_VARIABLES):
        s_model, s_true = shap_model[:, idx], shap_true[:, i]
        exact_map, model_map = np.abs(s_true).mean(axis=0), np.abs(s_model).mean(axis=0)
        out[var] = {
            "exact": s_true, "model": s_model, "exact_map": exact_map, "model_map": model_map,
            "r2": float(1 - ((s_model - s_true) ** 2).sum() / ((s_true - s_true.mean()) ** 2).sum()),
            "slope": float((s_model * s_true).sum() / (s_true ** 2).sum()),
            "pattern_r": float(np.corrcoef(model_map.ravel(), exact_map.ravel())[0, 1]),
        }
    return out
