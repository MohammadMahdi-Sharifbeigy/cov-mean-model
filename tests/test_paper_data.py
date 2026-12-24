import os
import pickle

import numpy as np
import pytest
import torch

from src.paper_data import (class_overlap, export_trials, improved_units, list_sessions, load_session, load_trials,
                            mixed_fraction, peak_times, selectivity_table, shared_summary, time_course)

rng = np.random.default_rng(0)
U, N = 6, 30


def _dump(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "wb") as f:
        pickle.dump(obj, f)


def make_metrics(folder, seed=0):
    r = np.random.default_rng(seed)
    for metric in ("correlation", "r2", "mse"):
        for split in ("train", "valid"):
            for model, shift in (("baseline", 0.0), ("mean", 0.5), ("mean_cov", 1.0)):
                _dump(folder / f"{metric}_unit_{split}_{model}.pkl", r.normal(shift, 1, U))
                _dump(folder / f"{metric}_trial_{split}_{model}.pkl", r.normal(shift, 1, (U, N)))
    for name in ("Y_valid_mean", "Y_valid_baseline_hat", "Y_valid_mean_hat", "Y_valid_mean_cov_hat"):
        _dump(folder / f"{name}.pkl", [r.random((5, 21, U)) for _ in range(10)])


def make_selectivity(folder, min_effect=5, seed=1):
    """Every SHAP and selectivity file load_session reads, for U units."""
    r = np.random.default_rng(seed)
    _dump(folder / "shap" / "shap_values_standardized_null.pkl", r.normal(size=(7, 10, 21, U)))
    sel = folder / "selectivity"
    _dump(sel / "variable_selectivity_standardized_null.pkl", r.random((10, U)))
    _dump(sel / "variable_selectivity_q.pkl", r.random((10, U)))
    _dump(sel / "variable_selectivity_significant.pkl", r.random((10, U)) < .5)
    _dump(sel / "class_selectivity_significant.pkl", r.random((4, U)) < .5)
    _dump(sel / "thresholds.pkl", {"alpha": 0.05, "min_effect": min_effect})


def make_session(root, name, selectivity=False):
    make_metrics(root / name)
    if selectivity:
        make_selectivity(root / name)


def test_improved_units_detects_better_model():
    base = [np.zeros(30), np.zeros(30)]
    model = [np.full(30, 1.0) + rng.normal(0, .1, 30), rng.normal(0, .1, 30)]
    assert improved_units(base, model, lower_is_better=False).tolist() == [True, False]


def test_improved_units_degenerate():
    base = [np.ones(30), np.full(30, np.nan)]
    model = [np.ones(30), np.full(30, np.nan)]
    assert improved_units(base, model, lower_is_better=False).tolist() == [False, False]


def test_improved_units_mse_lower_is_better():
    noise = rng.normal(0, .1, 30)
    assert improved_units([np.full(30, 2.0) + noise], [np.full(30, 1.0) + noise], lower_is_better=True).tolist() == [True]


def test_list_sessions_needs(tmp_path, monkeypatch):
    monkeypatch.setattr("src.paper_data.EXCLUDED_SESSIONS", ("Tony_07Dec15_block1",))
    make_session(tmp_path, "Tony_A", selectivity=True)
    make_session(tmp_path, "Tony_B")
    make_session(tmp_path, "Gin_A", selectivity=True)
    make_session(tmp_path, "Tony_07Dec15_block1")
    (tmp_path / "Gin_empty").mkdir()
    assert list_sessions("all", "metrics", root=tmp_path) == ["Tony_A", "Tony_B", "Gin_A"]
    assert list_sessions("Tony", "selectivity", root=tmp_path) == ["Tony_A"]
    assert list_sessions("Gin", "metrics", root=tmp_path) == ["Gin_A"]


def test_load_session_schema(tmp_path):
    make_session(tmp_path / "src", "Tony_A")
    d = load_session("Tony_A", root=tmp_path / "src", derived_root=tmp_path / "derived")
    assert d["monkey"] == "Tony" and d["name"] == "Tony_A"
    assert d["n_units"] == U and d["n_trials_valid"] == N
    assert d["metric"]["valid"]["correlation"]["mean_cov"].shape == (d["n_units"],)
    assert d["improved"]["train"]["mse"].dtype == bool
    assert d["improved_mean"]["valid"]["r2"].shape == (U,)
    assert set(d["traces"]) == {"Y", "baseline", "mean", "mean_cov"}
    assert d["traces"]["Y"].shape == (5, 21, U)
    assert d["shared"] is None and d["selectivity"] is None
    assert isinstance(d["source_mtime"], float)


def test_load_session_rebuilds_when_source_newer(tmp_path):
    src, der = tmp_path / "src", tmp_path / "derived"
    make_session(src, "Tony_A")
    first = load_session("Tony_A", root=src, derived_root=der)
    again = load_session("Tony_A", root=src, derived_root=der)
    assert np.array_equal(again["metric"]["valid"]["r2"]["mean_cov"], first["metric"]["valid"]["r2"]["mean_cov"])
    f = src / "Tony_A" / "r2_unit_valid_mean_cov.pkl"
    _dump(f, np.full(U, 123.0))
    later = f.stat().st_mtime + 10
    os.utime(f, (later, later))
    second = load_session("Tony_A", root=src, derived_root=der)
    assert not np.array_equal(second["metric"]["valid"]["r2"]["mean_cov"], first["metric"]["valid"]["r2"]["mean_cov"])


def test_load_session_rebuilds_truncated_derived(tmp_path):
    src, der = tmp_path / "src", tmp_path / "derived"
    make_session(src, "Tony_A")
    first = load_session("Tony_A", root=src, derived_root=der)
    pkl = der / "Tony_A.pkl"
    pkl.write_bytes(pkl.read_bytes()[:20])
    again = load_session("Tony_A", root=src, derived_root=der)
    assert np.array_equal(again["metric"]["valid"]["r2"]["mean_cov"], first["metric"]["valid"]["r2"]["mean_cov"])
    assert pickle.loads(pkl.read_bytes())["name"] == "Tony_A" and not list(der.glob("*.tmp"))


def test_fake_session_schema(fake_session):
    d = fake_session(n_units=7)
    assert d["shared"]["corr"].shape == (7, 7) and np.isnan(np.diag(d["shared"]["corr"])).all()
    assert d["shared"]["spectrum"][-1] == 1.0 and 0 < d["shared"]["fraction"] < 1
    assert d["selectivity"]["shap_z"].shape == (10, 21, 7) and d["selectivity"]["classes"].shape == (4, 7)
    assert d["selectivity"]["significant"].dtype == bool
    assert fake_session(with_selectivity=False)["selectivity"] is None


def fake_state(T=21, U=5, K=2, active=(0,), seed=0, length_scale=1000.0):
    r = np.random.default_rng(seed)
    lam = np.zeros((T, U, K))
    for k in active:
        lam[:, :, k] = r.normal(1, .2, (T, U))
    return {"full_model.cov_model.lambda_matrix": torch.tensor(lam),
            "full_model.cov_model.length_scales": torch.full((K,), length_scale, dtype=torch.float64),
            "full_model.cov_model.noise": torch.full((T, U), -4.0, dtype=torch.float64)}


def test_shared_summary_rank_one():
    s = shared_summary(fake_state(T=21, U=5, K=2))
    assert s["spectrum"][0] > 0.99 and len(s["length_scales_s"]) == 1 and s["corr"].shape == (5, 5)
    assert np.isnan(np.diag(s["corr"])).all() and 0 < s["fraction"] < 1
    assert s["length_scales_s"][0] == pytest.approx(1000.0 * 0.2)


def test_peak_times_uses_full_window():
    curves = np.zeros((10, 21))
    curves[0, 2] = 1.0
    assert peak_times(curves)[0] == pytest.approx(-1.6)


def test_time_course_abs_mean_over_units():
    z = np.zeros((10, 21, 2))
    z[0, 3] = [-2.0, 4.0]
    assert time_course(z)[0, 3] == 3.0 and time_course(z).shape == (10, 21)


def _sel_session(sig_row7):
    sig = np.zeros((10, 4), bool)
    sig[7] = sig_row7
    return {"selectivity": {"significant": sig}}


def test_selectivity_table_and_grey_cells():
    pct, any_sel = selectivity_table([_sel_session([True, False, False, False])])
    assert pct[0, 7] == 25.0 and any_sel[0, 7] and not any_sel[0, 0]


def test_class_overlap_counts():
    classes = np.array([[1, 0, 0], [1, 1, 0], [0, 1, 0], [0, 0, 0]], bool)
    assert class_overlap(classes) == {"reward_prediction": 1, "reward_outcome": 0, "action_planning": 0,
        "reward_prediction+reward_outcome": 1, "reward_prediction+action_planning": 0,
        "reward_outcome+action_planning": 0, "reward_prediction+reward_outcome+action_planning": 0, "none": 1}
    assert mixed_fraction(classes) == pytest.approx(1 / 3)


def test_load_session_fills_shared_and_selectivity(tmp_path):
    src = tmp_path / "src"
    make_session(src, "Tony_A")
    f = src / "Tony_A"
    _dump(f / "mean_cov_lit_model_state.pkl", [fake_state(U=U)] * 10)
    make_selectivity(f, min_effect=4)
    d = load_session("Tony_A", root=src, derived_root=tmp_path / "derived")
    assert d["shared"]["corr"].shape == (U, U)
    s = d["selectivity"]
    assert s["shap_z"].shape == (10, 21, U) and s["effect"].shape == (10, U) and s["q"].shape == (10, U)
    assert s["significant"].dtype == bool and s["classes"].shape == (4, U) and s["classes"].dtype == bool
    assert s["min_effect"] == 4                                  # read from selectivity/thresholds.pkl


def test_load_session_with_the_knee_threshold(tmp_path):
    src = tmp_path / "src"
    make_session(src, "Tony_A")
    make_selectivity(src / "Tony_A", min_effect="knee")
    _dump(src / "Tony_A" / "selectivity" / "min_effect_by_variable.pkl", np.arange(10.0))
    s = load_session("Tony_A", root=src, derived_root=tmp_path / "derived")["selectivity"]
    assert s["min_effect"] == "knee" and s["min_effect_by_variable"].tolist() == list(range(10))


def test_set_selectivity_threshold_replaces_the_saved_classes(tmp_path):
    from src.helper_functions import selectivity_thresholds
    from src.paper_data import set_selectivity_threshold
    src, data, rng = tmp_path / "src", {}, np.random.default_rng(3)
    names = ("Tony_A", "Tony_B", "Gin_A")
    for name in names:
        make_session(src, name, selectivity=True)                             # saved with threshold 5
        sel = src / name / "selectivity"
        _dump(sel / "variable_selectivity_standardized_null.pkl", rng.exponential(3, (10, U)))
        _dump(sel / "variable_selectivity_q.pkl", rng.choice([0.01, 0.2], (10, U), p=[.8, .2]))
        data[name] = load_session(name, root=src, derived_root=tmp_path / "derived")
    effects = {n: data[n]["selectivity"]["effect"] for n in names}
    for threshold in (3, "knee"):
        set_selectivity_threshold(data, threshold, root=src)
        for n in names:
            s, t = data[n]["selectivity"], selectivity_thresholds(effects, threshold)[n]
            significant = (s["q"] < .05) & (s["effect"] >= t[:, None])
            assert s["min_effect"] == threshold and s["min_effect_by_variable"].tolist() == t.tolist()
            assert np.array_equal(s["significant"], significant)
            assert np.array_equal(s["classes"], [significant[:4].any(0), significant[[5, 9, 6]].any(0), significant[7], significant[[4, 8]].any(0)])
    data["Gin_A"]["selectivity"] = None                                        # a session without selectivity results stays as it is
    set_selectivity_threshold(data, 4, root=src)
    assert data["Gin_A"]["selectivity"] is None and data["Tony_A"]["selectivity"]["min_effect"] == 4


def test_list_sessions_orders_by_monkey_date_block(tmp_path):
    names = ["Tony_04Mar16_block1", "Tony_02Dec15_block3", "Gin_30Sep15_block1", "Tony_04Dec15_block10",
             "Tony_02Feb16_block1", "Tony_02Dec15_block1", "Gin_01Sep15_block1", "Tony_04Dec15_block2"]
    for n in names:
        make_session(tmp_path, n)
    assert list_sessions("all", root=tmp_path) == [
        "Tony_02Dec15_block1", "Tony_02Dec15_block3", "Tony_04Dec15_block2", "Tony_04Dec15_block10",
        "Tony_02Feb16_block1", "Tony_04Mar16_block1", "Gin_01Sep15_block1", "Gin_30Sep15_block1"]


def test_list_sessions_skips_half_written(tmp_path):
    make_session(tmp_path, "Tony_A", selectivity=True)
    make_session(tmp_path, "Tony_B", selectivity=True)
    (tmp_path / "Tony_B" / "Y_valid_mean_cov_hat.pkl").unlink()            # metrics half written
    make_session(tmp_path, "Gin_A", selectivity=True)
    (tmp_path / "Gin_A" / "selectivity" / "variable_selectivity_q.pkl").unlink()   # selectivity half written
    make_session(tmp_path, "Gin_B", selectivity=True)
    (tmp_path / "Gin_B" / "selectivity" / "thresholds.pkl").unlink()
    assert list_sessions("all", "metrics", root=tmp_path) == ["Tony_A", "Gin_A", "Gin_B"]
    assert list_sessions("all", "selectivity", root=tmp_path) == ["Tony_A"]
    for name in ("Gin_A", "Gin_B"):                               # loads for the metric figures, no selectivity
        assert load_session(name, root=tmp_path, derived_root=tmp_path / "derived")["selectivity"] is None


def test_load_session_rebuilds_when_version_missing(tmp_path):
    src, der = tmp_path / "src", tmp_path / "derived"
    make_session(src, "Tony_A")
    _dump(src / "Tony_A" / "mean_cov_lit_model_state.pkl", [fake_state(U=U)] * 10)
    stale = load_session("Tony_A", root=src, derived_root=der)
    stale["shared"] = None
    del stale["derived_version"]
    _dump(der / "Tony_A.pkl", stale)  # old-schema pickle, source_mtime still current
    assert load_session("Tony_A", root=src, derived_root=der)["shared"] is not None


def test_load_trials_missing_returns_none(tmp_path):
    assert load_trials("Tony_x", root=tmp_path) is None


def test_load_trials_reads_dict(tmp_path):
    _dump(tmp_path / "Tony_x" / "trials.pkl", {"spikes": np.ones((2, 3, 21))})
    assert load_trials("Tony_x", root=tmp_path)["spikes"].shape == (2, 3, 21)


def test_export_trials_roundtrip(tmp_path):
    r = np.random.default_rng(1)
    sessions = {i: {"name": f"Tony_s{i}", "spikes": r.random((4, 3, 21)), "task_vars": r.random((4, 6)),
                    "position_vars": r.random((4, 4, 21)), "unit_names": ["a", "b", "c"],
                    "trial_indices": np.arange(4), "extra": 1} for i in (1, 2)}
    before = {i: {k: np.copy(v) for k, v in s.items()} for i, s in sessions.items()}
    tvn, pvn, bt = ["t"] * 6, ["p"] * 4, np.linspace(-2, 2, 21)
    paths = export_trials(sessions, tvn, pvn, bt, root=tmp_path)
    assert paths == [tmp_path / "Tony_s1" / "trials.pkl", tmp_path / "Tony_s2" / "trials.pkl"]
    assert not list(tmp_path.rglob("*.tmp"))
    for i, s in sessions.items():
        t = load_trials(s["name"], root=tmp_path)
        assert set(t) == {"spikes", "task_vars", "task_var_names", "position_vars", "position_var_names",
                          "unit_names", "trial_indices", "bin_times"}
        for k in ("spikes", "task_vars", "position_vars", "trial_indices"):
            np.testing.assert_array_equal(t[k], s[k])
        assert t["unit_names"] == s["unit_names"] and t["task_var_names"] == tvn
        np.testing.assert_array_equal(t["bin_times"], bt)
        for k, v in before[i].items():
            np.testing.assert_array_equal(s[k], v)
