import matplotlib

matplotlib.use("Agg")

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pytest


@pytest.fixture(autouse=True)
def _isolated_matplotlib():
    """Keep rcParams changes (set_paper_style) and open figures from leaking between tests."""
    with mpl.rc_context():
        yield
    plt.close("all")


@pytest.fixture
def fake_session():
    """Factory for a session dict with the schema of paper_data.load_session (completed in Task 2)."""

    def make(monkey="Tony", n_units=20, n_trials=40, seed=0, with_selectivity=True):
        rng = np.random.default_rng(seed)
        models = ("baseline", "mean", "mean_cov")
        shift = dict(zip(models, (0.0, 0.3, 0.6)))
        metric = {s: {m: {mod: rng.normal(shift[mod], 0.3, n_units) for mod in models}
                      for m in ("correlation", "r2", "mse")} for s in ("train", "valid")}
        improved = {s: {m: rng.random(n_units) < 0.5 for m in ("correlation", "r2", "mse")}
                    for s in ("train", "valid")}
        improved_mean = {s: {m: rng.random(n_units) < 0.5 for m in ("correlation", "r2", "mse")}
                         for s in ("train", "valid")}
        traces = {k: rng.random((n_trials, 21, n_units)) for k in ("Y", "baseline", "mean", "mean_cov")}
        k = 3
        shared = {"fraction": float(rng.uniform(0.1, 0.9)),
                  "spectrum": np.cumsum([.7, .2, .1]),
                  "length_scales_s": rng.uniform(0.2, 1.5, k), "loading_norm": rng.uniform(0.5, 2.0, k),
                  "corr": rng.uniform(-0.5, 0.8, (n_units, n_units))}
        shared["spectrum"][-1] = 1.0
        np.fill_diagonal(shared["corr"], np.nan)
        selectivity = {"shap_z": rng.normal(0, 1, (10, 21, n_units)), "effect": rng.uniform(0, 10, (10, n_units)),
                       "q": rng.uniform(0, 1, (10, n_units)), "significant": rng.random((10, n_units)) < 0.3,
                       "classes": rng.random((4, n_units)) < 0.3, "min_effect": 5.0} if with_selectivity else None
        return {"name": f"{monkey}_fake", "monkey": monkey, "n_units": n_units, "n_trials_valid": n_trials,
                "metric": metric, "improved": improved, "improved_mean": improved_mean, "traces": traces,
                "shared": shared, "selectivity": selectivity, "source_mtime": 0.0}

    return make


@pytest.fixture
def fake_sessions(fake_session):
    """Three Tony and two Gin fake sessions keyed by name, with different unit counts."""
    spec = {"Tony_0": 18, "Tony_1": 24, "Tony_2": 30, "Gin_0": 20, "Gin_1": 27}
    out = {}
    for seed, (name, n_units) in enumerate(spec.items()):
        d = fake_session(monkey=name.split("_")[0], n_units=n_units, seed=seed)
        d["name"] = name
        out[name] = d
    return out
