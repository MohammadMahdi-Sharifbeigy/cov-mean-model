import os
import pickle

import numpy as np

from src.paper_data import improved_units, list_sessions, load_session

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


def make_session(root, name, selectivity=False):
    make_metrics(root / name)
    if selectivity:
        _dump(root / name / "selectivity" / "variable_selectivity_significant.pkl", {})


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


def test_list_sessions_needs(tmp_path):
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
