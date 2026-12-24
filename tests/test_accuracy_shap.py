import numpy as np
import pandas as pd
import pytest

from src.paper_data import ACCURACY_MEASURES, accuracy_shap_stats, unit_accuracy_and_shap
from tests.test_paper_data import U, _dump, make_session


def test_unit_accuracy_and_shap_values(tmp_path):
    folder = tmp_path / "Tony_02Dec15_block1"
    make_session(tmp_path, folder.name, selectivity=True)
    base = np.tile([0.1, 0.2, 0.3, 0.2], (U, 1))
    gain = np.tile([0.1, 0.3, 0.1, 0.3], (U, 1))
    gain[0, 0] = np.nan                                                  # a trial without a defined correlation
    _dump(folder / "correlation_trial_valid_baseline.pkl", base)
    _dump(folder / "correlation_trial_valid_mean.pkl", base + gain)
    _dump(folder / "correlation_unit_valid_baseline.pkl", np.full(U, 0.2))
    _dump(folder / "correlation_unit_valid_mean.pkl", np.full(U, 0.4))
    effect = np.arange(10 * U, dtype=float).reshape(10, U)
    _dump(folder / "selectivity" / "variable_selectivity_standardized_null.pkl", effect)
    classes = np.zeros((4, U), bool)
    classes[0] = True                                                    # movement alone is still "none"
    classes[2, 1] = True
    _dump(folder / "selectivity" / "class_selectivity_significant.pkl", classes)

    units = unit_accuracy_and_shap(root=tmp_path)
    assert len(units) == U and set(units.monkey) == {"Tony"} and set(units.n_trials) == {4}
    assert units.ratio[1] == pytest.approx(2.0)
    assert units.relative[1] == pytest.approx(1.0)
    assert units.difference[1] == pytest.approx(0.2)
    d = np.mean([.1, .3, .1, .3]) / np.std([.1, .3, .1, .3], ddof=1)
    assert units.effect_size[1] == pytest.approx(d)
    assert units.z_score[1] == pytest.approx(d * np.sqrt(4))
    assert units.effect_size[0] == pytest.approx(np.mean([.3, .1, .3]) / np.std([.3, .1, .3], ddof=1))
    np.testing.assert_allclose(units.shap_sum, effect.sum(axis=0))
    assert units.none.tolist() == [True, False] + [True] * (U - 2)


def test_unit_accuracy_and_shap_skips_sessions_without_selectivity(tmp_path):
    make_session(tmp_path, "Tony_02Dec15_block1", selectivity=True)
    make_session(tmp_path, "Gin_01Sep15_block1", selectivity=False)
    assert set(unit_accuracy_and_shap(root=tmp_path).session) == {"Tony_02Dec15_block1"}


def fake_units():
    """Two Tony sessions and one Gin session; the measures rise with shap_sum inside every session."""
    rng = np.random.default_rng(0)
    parts = []
    for session, n_trials, n in (("Tony_a", 150, 12), ("Tony_b", 800, 15), ("Gin_a", 250, 10)):
        shap_sum = np.linspace(5, 40, n) + n_trials / 40
        part = {"session": session, "monkey": session.split("_")[0], "n_trials": n_trials, "shap_sum": shap_sum,
                "none": shap_sum < 20}
        part.update({m: shap_sum / 100 + rng.normal(0, 1e-4, n) for m in ACCURACY_MEASURES})
        parts.append(pd.DataFrame(part))
    return pd.concat(parts, ignore_index=True)


def test_stats_separate_within_session_from_pooled():
    units = fake_units()
    s = accuracy_shap_stats(units, "difference")
    assert s["rho"] > 0.99 and s["within_rho"] > 0.99 and (s["n_positive"], s["n_sessions"]) == (3, 3)
    # rising between sessions only: pooled correlation stays high, the within-session one is negative
    flipped = units.copy()
    flipped["difference"] = flipped.n_trials - 0.01 * flipped.shap_sum
    s = accuracy_shap_stats(flipped, "difference")
    assert s["rho"] > 0.2 and s["within_rho"] < -0.99 and s["n_positive"] == 0


def test_plots_draw_every_unit_and_write_files(tmp_path):
    from src.plot_functions import plot_accuracy_measures_vs_shap, plot_accuracy_vs_shap, plot_none_vs_trials
    import matplotlib.pyplot as plt
    units = fake_units()
    drawn = {}
    original = plt.close
    try:                                                                 # keep the figures open to look into them
        plt.close = lambda *a, **k: None
        plot_accuracy_vs_shap(units, "effect_size", "All sessions", "scatter", tmp_path)
        fig = plt.gcf()
        dots = [c for c in fig.axes[0].collections if c.get_offsets().size]
        drawn["n"] = sum(len(c.get_offsets()) for c in dots)
        drawn["sizes"] = np.concatenate([np.broadcast_to(c.get_sizes(), len(c.get_offsets())) for c in dots])
    finally:
        plt.close = original
    assert drawn["n"] == len(units)
    sizes = np.unique(np.round(drawn["sizes"], 6))
    assert len(sizes) == 3 and sizes[-1] / sizes[0] == pytest.approx(800 / 150)      # area proportional to trials
    plot_accuracy_measures_vs_shap(units, "All sessions", "measures", tmp_path)
    plot_none_vs_trials(units, "All sessions", "none", tmp_path)
    assert {p.stem for p in tmp_path.glob("*.png")} == {"scatter", "measures", "none"}


def test_scatter_of_a_single_session(tmp_path):
    from src.plot_functions import plot_accuracy_vs_shap
    units = fake_units()
    plot_accuracy_vs_shap(units[units.session == "Gin_a"], "effect_size", "Gin_a", "one", tmp_path)
    assert (tmp_path / "one.png").exists()
