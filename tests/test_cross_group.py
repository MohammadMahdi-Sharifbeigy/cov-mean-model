import numpy as np
import pytest

from src.helper_functions import condition_on_groups, group_influence_from_trial_metrics


def _spd(n, rng):
    a = rng.normal(size=(n, n))
    return a @ a.T + n * np.eye(n)


def _brute_force(cov, Y, mean, groups, group_names, baseline):
    """Per-trial reference: the conditional mean computed with one solve per trial, as predict_loader_group_conditionings."""
    T, B, U = Y.shape
    idx = {g: np.where(groups == g)[0] for g in group_names}
    base = {g: mean[:, :, idx[g]].copy() for g in group_names}
    model = {(t, s): mean[:, :, idx[t]].copy() for t in group_names for s in group_names}

    def cond(trial, b, i, S):
        S = S[S != i]
        if S.size == 0:
            return mean[trial, b, i]
        fi, fS = b * U + i, b * U + S
        w = np.linalg.solve(cov[np.ix_(fS, fS)], cov[fS, fi])
        return mean[trial, b, i] + (Y[trial, b, S] - mean[trial, b, S]) @ w

    for trial in range(T):
        for b in range(B):
            for t in group_names:
                for k, i in enumerate(idx[t]):
                    if baseline == "within":
                        base[t][trial, b, k] = cond(trial, b, i, idx[t])
                    for s in group_names:
                        S = np.unique(np.r_[idx[t], idx[s]]) if baseline == "within" else idx[s]
                        model[t, s][trial, b, k] = cond(trial, b, i, S)
    return base, model


@pytest.mark.parametrize("baseline", ["mean", "within"])
def test_condition_on_groups_matches_per_trial_solves(baseline):
    rng = np.random.default_rng(0)
    T, B, U = 4, 3, 7
    names = np.array(["a_only", "b_only", "both", "neither"], dtype=object)
    groups = np.array(["a_only", "a_only", "b_only", "both", "neither", "neither", "neither"], dtype=object)
    cov = _spd(B * U, rng)
    Y, mean = rng.normal(size=(T, B, U)), rng.normal(size=(T, B, U))
    base, model = condition_on_groups(cov, Y, mean, groups, names, baseline)
    ref_base, ref_model = _brute_force(cov, Y, mean, groups, names, baseline)
    for g in names:
        np.testing.assert_allclose(base[g], ref_base[g], rtol=1e-9, atol=1e-9)
    for key in ref_model:
        np.testing.assert_allclose(model[key], ref_model[key], rtol=1e-9, atol=1e-9)


def test_condition_on_groups_handles_empty_and_single_unit_groups():
    rng = np.random.default_rng(1)
    T, B, U = 3, 2, 4
    names = np.array(["a_only", "b_only", "both", "neither"], dtype=object)
    groups = np.array(["a_only", "neither", "neither", "neither"], dtype=object)      # b_only and both are empty
    cov = _spd(B * U, rng)
    Y, mean = rng.normal(size=(T, B, U)), rng.normal(size=(T, B, U))
    base, model = condition_on_groups(cov, Y, mean, groups, names, "within")
    assert base["b_only"].shape == (T, B, 0)
    np.testing.assert_allclose(base["a_only"], mean[:, :, [0]])                       # single unit: nothing to condition on
    np.testing.assert_allclose(model["a_only", "b_only"], mean[:, :, [0]])


def test_group_trial_metrics_keeps_empty_groups_two_dimensional():
    from src.helper_functions import group_trial_metrics
    rng = np.random.default_rng(3)
    names = np.array(["a_only", "b_only"], dtype=object)
    Y = {"a_only": rng.random((5, 21, 2)), "b_only": np.zeros((5, 21, 0))}
    base, model = group_trial_metrics(Y, Y, {(t, s): Y[t] for t in names for s in names}, names)
    assert all(m.shape == (2, 5) for m in base["a_only"])
    assert all(m.shape == (0, 5) for m in base["b_only"])
    assert np.concatenate([base["b_only"][0], base["b_only"][0]], axis=1).shape == (0, 10)


def test_group_influence_flags_and_fractions():
    rng = np.random.default_rng(2)
    names = np.array(["a_only", "b_only", "both", "neither"], dtype=object)
    n_trials = 60
    noise = lambda n: rng.normal(0, 0.01, (n, n_trials))
    baseline = {g: (np.zeros((n, n_trials)) + noise(n), np.zeros((n, n_trials)) + noise(n), np.ones((n, n_trials)) + noise(n))
                for g, n in zip(names, (3, 2, 0, 4))}
    model = {}
    for t in names:
        for s in names:
            c, r2, mse = (a.copy() for a in baseline[t])
            if t == "a_only" and s == "b_only":                     # b_only improves every a_only unit on every metric
                c, r2, mse = c + 0.5, r2 + 0.5, mse - 0.5
            model[t, s] = (c, r2, mse)
    flags, matrices = group_influence_from_trial_metrics(baseline, model, names)
    a, b = 0, 1
    assert flags["correlation"]["a_only", "b_only"].tolist() == [True, True, True]
    assert matrices["correlation"][a, b] == 1.0 and matrices["mse"][a, b] == 1.0
    assert matrices["r2"][a, a] == 0.0
    assert np.isnan(matrices["correlation"][2]).all()                                    # empty target group
    assert matrices["correlation"].shape == (4, 4)
