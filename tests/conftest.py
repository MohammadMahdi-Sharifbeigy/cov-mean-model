import matplotlib

matplotlib.use("Agg")

import numpy as np
import pytest


@pytest.fixture
def fake_session():
    """Factory for a session dict with the schema of paper_data.load_session (completed in Task 2)."""

    def make(monkey="Tony", n_units=20, n_trials=40, seed=0):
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
        return {"name": f"{monkey}_fake", "monkey": monkey, "n_units": n_units, "n_trials_valid": n_trials,
                "metric": metric, "improved": improved, "improved_mean": improved_mean, "traces": traces,
                "shared": None, "selectivity": None, "source_mtime": 0.0}

    return make
