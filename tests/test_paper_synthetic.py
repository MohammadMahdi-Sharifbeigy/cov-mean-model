import glob
import pickle
import warnings

import numpy as np
import pytest
import torch

from src.classes import DotDict, SharedCovModel
from src.paper_data import improved_units, shared_summary
from src.paper_synthetic import (MODEL_LABELS, STEPS, attribution_recovery, bin_covariance_pair, cov_parameters,
                                 covariance_pair, example_trial, fold_metric, generate_all, improved_fraction,
                                 load_results, prepare, shared_fraction, tuning_maps)


@pytest.fixture(scope="module")
def results():
    return load_results()


@pytest.fixture(scope="module")
def prep():
    return prepare()


@pytest.fixture(scope="module")
def datasets(prep):
    return generate_all(prep)


def test_model_labels_are_cache_keys(results):
    assert STEPS == tuple(f"step{i}" for i in range(1, 7))
    assert list(results) == list(STEPS)
    assert MODEL_LABELS == tuple(results["step3"])
    assert MODEL_LABELS[3] == "Conditional / Identity"


def test_fold_metric_shape(results):
    assert fold_metric(results, "step3", MODEL_LABELS[3]).shape == (10,)


def test_fold_metric_is_median_over_units_of_trial_means(results):
    fold = results["step4"]["Conditional / Shared"][7]
    expected = np.median(np.mean(np.asarray(fold["r2"], float), axis=1))
    assert fold_metric(results, "step4", "Conditional / Shared", "r2")[7] == pytest.approx(expected)


def test_fold_metric_zero_model_correlation_is_silent(results):
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        values = fold_metric(results, "step3", "Zero / Identity")
    assert values.shape == (10,)


def test_improved_fraction_pools_trials_over_folds(results):
    pooled = [np.concatenate([np.asarray(f["r2"], float) for f in results["step3"][m]], axis=1)
              for m in ("Baseline / Identity", "Conditional / Identity")]
    value = improved_fraction(results, "step3", "Baseline / Identity", "Conditional / Identity", "r2")
    assert value == pytest.approx(improved_units(pooled[0], pooled[1], False).mean())
    assert 0 <= value <= 1


def test_improved_fraction_pooled_definition_on_fake_results():
    """4 folds x 3 trials: within one fold no unit can be significant (smallest exact two-sided P = 1/4), pooled over
    the 12 trials units 0 and 1 are; unit 2 has no effect and unit 3 is worse, so the pooled fraction is 2 / 4."""
    rng = np.random.default_rng(0)
    base = rng.normal(0, 1, (4, 12))
    model = base + np.array([[1.0], [1.0], [0.0], [-1.0]]) + rng.normal(0, 0.05, (4, 12))
    model[2] = base[2] + rng.normal(0, 1, 12)
    folds = [slice(k, k + 3) for k in range(0, 12, 3)]
    fake = {"s": {"base": [{"r2": base[:, f]} for f in folds], "model": [{"r2": model[:, f]} for f in folds]}}
    assert improved_fraction(fake, "s", "base", "model", "r2") == pytest.approx(0.5)
    per_fold = [improved_units(base[:, f], model[:, f], False).mean() for f in folds]
    assert per_fold == [0.0] * 4                                   # the per-fold definition would report 0


def test_fold_trial_indices_partition():
    from src.paper_synthetic import fold_trial_indices
    blocks = fold_trial_indices(755)
    assert len(blocks) == 10 and [len(b) for b in blocks] == [76] * 5 + [75] * 5
    assert np.array_equal(np.sort(np.concatenate(blocks)), np.arange(755))


def test_generate_all_counts_and_noise(prep, datasets):
    T, N, K = prep["spikes"].shape
    assert list(datasets) == list(STEPS)
    for step, d in datasets.items():
        assert np.asarray(d["counts"]).shape == (T, N, K)
        assert ("noise" in d) == (step in ("step4", "step5", "step6"))
    for step in ("step4", "step5", "step6"):
        assert np.asarray(datasets[step]["noise"]).shape == (T, N, K)


def test_example_trial_is_zscored_per_unit(datasets):
    ex = example_trial(datasets, 3)
    assert list(ex) == list(STEPS)
    Y = np.asarray(datasets["step3"]["counts"], float)
    u = 5
    z = (Y[3, u] - Y[:, u].mean()) / (Y[:, u].std() + 1e-12)
    np.testing.assert_allclose(ex["step3"][u], z)
    assert ex["step3"].shape == Y.shape[1:]


def test_tuning_maps(prep, datasets):
    tm = tuning_maps(prep, datasets)
    N, K = prep["spikes"].shape[1:]
    assert set(tm) == {"tslp", "rew"}
    for v in tm.values():
        assert list(v["maps"]) == ["real", *STEPS]
        assert all(m.shape == (N, K) for m in v["maps"].values())
        assert sorted(v["order"]) == list(range(N))
        assert np.isnan(v["similarity"]["real"]) and np.isfinite(v["similarity"]["step3"])
        assert v["vmax"] >= 1e-3


def test_no_hallucinated_covariance():   # spec claim, datasets 1-3
    assert np.all(shared_fraction("step3", "Conditional / Shared") < 1e-3)
    for step in ("step1", "step2"):
        assert np.all(shared_fraction(step, "Conditional / Shared") < 1e-3)


def test_shared_fraction_matches_real_data_definition():
    path = sorted(glob.glob("checkpoints/synthetic/step5/Conditional_-_Shared/fold_2/checkpoints/best-*.ckpt"))[0]
    state = torch.load(path, map_location="cpu", weights_only=False)["state_dict"]
    fractions = shared_fraction("step5", "Conditional / Shared")
    assert fractions.shape == (10,)
    assert fractions[2] == pytest.approx(shared_summary(state)["fraction"], rel=1e-5)


def test_dataset6_has_anticorrelated_block():
    truth, learned = covariance_pair("step6"); assert truth[:11, 11:22].mean() < 0 and learned[:11, 11:22].mean() < 0


def test_learned_covariance_is_the_model_covariance(prep):
    """covariance_pair's learned matrix equals get_covariance_matrix of the restored SharedCovModel, bin-averaged."""
    from src.plot_functions import bin_averaged_unit_covariance, get_covariance_matrix
    T, N, K = prep["spikes"].shape
    conf = DotDict({"device": torch.device("cpu"), "model_type": DotDict({"cov": DotDict({"n_latent": 16})}),
                    "data": DotDict({"n_position_vars": 0, "n_dense_vars": 0, "n_sparse_vars": 0, "n_vars": 0,
                                     "n_bins": K, "n_units": N})})
    path = sorted(glob.glob("checkpoints/synthetic/step5/Baseline_-_Shared/fold_9/checkpoints/best-*.ckpt"))[0]
    state = torch.load(path, map_location="cpu", weights_only=False)["state_dict"]
    model = SharedCovModel(conf)
    model.load_state_dict({k.split("cov_model.", 1)[1]: v for k, v in state.items() if ".cov_model." in k})
    with torch.no_grad():
        expected = bin_averaged_unit_covariance(get_covariance_matrix(model).numpy(), K, N)
    _, learned = covariance_pair("step5", "Baseline / Shared")
    np.testing.assert_allclose(learned, expected, rtol=1e-4, atol=1e-7)


def test_bin_covariance_pair_shapes(prep):
    K = prep["spikes"].shape[2]
    truth, learned = bin_covariance_pair("step6", "Conditional / Shared")
    assert truth.shape == learned.shape == (K, K)
    assert np.allclose(truth, truth.T) and np.allclose(learned, learned.T, atol=1e-6)
    loadings = cov_parameters("step6", "Conditional / Shared")["loadings"]   # (L, K*N)
    n_units = loadings.shape[1] // K
    assert np.trace(learned) == pytest.approx((loadings ** 2).sum() / n_units)   # shared block only, no identity


def test_cov_parameters(prep):
    T, N, K = prep["spikes"].shape
    p = cov_parameters("step4", "Conditional / Shared")
    assert p["length_scales"].shape == (16,) and np.all(p["length_scales"] > 0)
    assert p["loadings"].shape == (16, K * N)
    np.testing.assert_allclose(p["loading_norm"], np.linalg.norm(p["loadings"], axis=1), rtol=1e-5)
    assert p["noise"].shape == (K, N) and np.all((p["noise"] > 0) & (p["noise"] < 1))


def test_attribution_recovery_single_run_matches_recorded_numbers():
    a = attribution_recovery(ensemble=False)
    assert a["rew"]["r2"] == pytest.approx(0.87, abs=0.01) and a["tslp"]["r2"] == pytest.approx(0.73, abs=0.01)


def test_attribution_recovery_matches_recorded_numbers():
    a = attribution_recovery(ensemble=True)
    assert attribution_recovery() is a and attribution_recovery(True) is a   # one cache entry, however it is called
    assert a["rew"]["r2"] == pytest.approx(0.90, abs=0.01) and a["tslp"]["r2"] == pytest.approx(0.77, abs=0.01)
    for v in ("tslp", "rew"):
        assert a[v]["exact"].shape == a[v]["model"].shape
        assert a[v]["exact_map"].shape == a[v]["model_map"].shape == a[v]["exact"].shape[1:]
        assert np.isfinite(a[v]["slope"]) and -1 <= a[v]["pattern_r"] <= 1
