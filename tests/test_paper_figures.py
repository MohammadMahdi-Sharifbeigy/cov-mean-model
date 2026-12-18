import re

import numpy as np

from src.plot_functions import figure_4, figure_5


def letters_of(fig):
    """Panel letters (8 pt bold single characters) in the order of the figure's axes."""
    return [t.get_text() for a in fig.axes for t in a.texts
            if t.get_fontweight() == "bold" and len(t.get_text()) == 1]


def all_text(fig):
    out = []
    for a in fig.axes:
        out += [t.get_text() for t in a.texts]
        out += [a.get_title(loc=k) for k in ("left", "center", "right")]
        leg = a.get_legend()
        if leg is not None:
            out += [t.get_text() for t in leg.get_texts()]
    return out


def test_figure_5_layout(fake_sessions):
    fig = figure_5(fake_sessions, "all", example="Tony_0")
    assert abs(fig.get_figwidth() * 25.4 - 183) < .5
    assert abs(fig.get_figheight() * 25.4 - 150) < .5
    assert letters_of(fig) == list("abcdefghi")
    assert any("correlation" in a.get_ylabel().lower() for a in fig.axes)
    assert any("Δr" in t for t in all_text(fig))
    assert any("Spearman ρ" in t for t in all_text(fig))


def test_figure_5_group_filters(fake_sessions):
    fig = figure_5(fake_sessions, "Gin", example="Gin_0")
    texts = all_text(fig)
    assert any("n = 2" in t for t in texts)
    assert not any("Tony" in t for t in texts)


def test_figure_5_pooled_b_and_missing_shared(fake_sessions):
    fake_sessions["Tony_2"]["shared"] = None
    fake_sessions["Tony_0"]["metric"]["valid"]["correlation"]["mean"][0] = np.nan   # constant unit: NaN correlation
    fig = figure_5(fake_sessions, "Tony", example="Tony_0", pooled_b=True)
    texts = all_text(fig)
    assert any("all units of 3 sessions" in t for t in texts)
    assert any("Tony (n = 2)" in t for t in texts)          # spectrum legend counts only sessions with a shared model
    assert letters_of(fig) == list("abcdefghi")


def test_figure_4_layout(fake_sessions):
    fig = figure_4(fake_sessions, "all", example="Tony_0")
    assert abs(fig.get_figwidth() * 25.4 - 183) < .5
    assert letters_of(fig) == list("abcde")
    assert any("PSTH better" in t for t in all_text(fig))
    assert any("correlation" in a.get_ylabel().lower() for a in fig.axes)


def test_figure_6_layout(fake_sessions):
    from src.plot_functions import figure_6
    fig = figure_6(fake_sessions, "all", example="Tony_0")
    assert abs(fig.get_figwidth() * 25.4 - 183) < .5
    assert fig.get_figheight() * 25.4 <= 247
    assert letters_of(fig) == list("abcd")
    small = [a for a in fig.axes if a.get_label() == "fig6b"]
    assert len(small) == 6
    assert all(any(p.get_alpha() == 0.06 for p in a.patches) for a in small)      # -1 to +2 s window shaded
    assert any("Tony n = 3, Gin n = 2" in t for t in all_text(fig))


def test_figure_7_layout(fake_sessions):
    from src.plot_functions import figure_7
    fig = figure_7(fake_sessions, "all", example="Tony_0")
    assert abs(fig.get_figwidth() * 25.4 - 183) < .5
    assert fig.get_figheight() * 25.4 <= 247
    assert letters_of(fig) == list("abcde")
    counts = [t.get_text() for a in fig.axes for t in a.texts if re.fullmatch(r"\d+/\d+", t.get_text())]
    assert len(counts) == 7                           # "n/N sessions" per variable column
    assert any(len(l.get_ydata()) and np.all(np.asarray(l.get_ydata(), float) == 5)
               for a in fig.axes for l in a.lines)


def test_figures_6_7_use_only_sessions_with_selectivity(fake_sessions):
    from src.plot_functions import figure_6, figure_7
    fake_sessions["Tony_2"]["selectivity"] = None
    for f in (figure_6, figure_7):
        texts = all_text(f(fake_sessions, "Tony", example="Tony_0"))
        assert any("Tony sessions (n = 2)" in t for t in texts)
        assert not any("Gin" in t for t in texts)


def test_figures_6_7_example_without_selectivity(fake_sessions):
    import pytest
    from src.plot_functions import figure_6, figure_7
    fake_sessions["Tony_0"]["selectivity"] = None
    for f in (figure_6, figure_7):
        with pytest.raises(ValueError, match="Tony_0"):
            f(fake_sessions, "all", example="Tony_0")


def fake_trials(d, seed=0):
    """Cleaned-trials dict (shapes of paper_data.load_trials) for a fake session."""
    rng = np.random.default_rng(seed)
    n, u = d["n_trials_valid"], d["n_units"]
    task_vars = rng.random((n, 6))
    task_vars[:, 3] = rng.integers(0, 2, n)           # rew
    task_vars[:, 4] = rng.integers(0, 2, n)           # choice: 1 = switched box after the press
    return {"spikes": rng.poisson(2.0, (n, u, 21)), "task_vars": task_vars,
            "task_var_names": ("tunp", "tslp", "rew_ratio", "rew", "choice", "last_choice"),
            "position_vars": rng.random((n, 4, 21)), "position_var_names": ("x", "y", "d", "motion"),
            "unit_names": [f"u{i}" for i in range(u)], "trial_indices": np.arange(n),
            "bin_times": np.linspace(-2, 2, 21)}


def test_figure_3_without_trials_uses_placeholder(fake_sessions):
    from src.plot_functions import figure_3
    fig = figure_3(fake_sessions, {n: None for n in fake_sessions}, "all", example="Tony_0")
    assert abs(fig.get_figwidth() * 25.4 - 183) < .5
    assert fig.get_figheight() * 25.4 <= 247
    assert letters_of(fig) == list("abcde")
    texts = all_text(fig)
    assert any("arena and task schematic" in t for t in texts)
    assert sum("cleaned trials not exported" in t for t in texts) == 3        # panels b, c and e
    assert any("Tony: 72 units, 120 trials" in t for t in texts)               # d: per-monkey totals
    assert any("Gin: 47 units, 80 trials" in t for t in texts)
    assert "Trials per session" in [a.get_ylabel() for a in fig.axes]          # d: every trial appears once in CV


def test_figure_3_with_trials(fake_sessions):
    from src.plot_functions import figure_3
    trials = {n: fake_trials(d, i) for i, (n, d) in enumerate(fake_sessions.items())}
    fig = figure_3(fake_sessions, trials, "all", example="Tony_0")
    assert letters_of(fig) == list("abcde")
    assert not any("cleaned trials not exported" in t for t in all_text(fig))
    assert any(a.get_label() == "fig3b" and a.images and a.images[0].get_array().shape == (18, 21) for a in fig.axes)
    # the example's own trials missing: b and c are placeholders; e still draws the sessions that have trials
    trials = {n: (t if n == "Gin_0" else None) for n, t in trials.items()}
    texts = all_text(figure_3(fake_sessions, trials, "all", example="Tony_0"))
    assert sum("cleaned trials not exported" in t for t in texts) == 2


def test_session_gallery_with_selectivity(fake_sessions):
    from src.plot_functions import session_gallery
    d = fake_sessions["Tony_0"]
    fig = session_gallery(d, None)
    assert abs(fig.get_figwidth() * 25.4 - 183) < .5
    assert fig.get_figheight() * 25.4 <= 247
    assert any("18 units" in t.get_text() for t in fig.texts)


def test_session_gallery_without_selectivity(fake_sessions):
    from src.plot_functions import session_gallery
    d = fake_sessions["Tony_0"]
    full = session_gallery(d, None)
    d["selectivity"] = None
    fewer = session_gallery(d, None)
    assert len(fewer.axes) < len(full.axes)
    d["shared"] = None
    assert session_gallery(d, None) is not None


SYNTH_STEPS = tuple(f"step{i}" for i in range(1, 7))
SYNTH_MODELS = ("Zero / Identity", "Baseline / Identity", "Baseline / Shared", "Conditional / Identity",
                "Conditional / Shared")
SYNTH_SHARED = ("Baseline / Shared", "Conditional / Shared")


def fake_synth(n_units=12, n_bins=21, n_trials=6, n_latents=4, seed=0):
    """Small `synth` dict with the schema of plot_functions.synthetic_figure_data, random values."""
    rng = np.random.default_rng(seed)
    N, K, M = n_units, n_bins, len(SYNTH_MODELS)
    improved = {}
    for metric in ("correlation", "r2", "mse"):
        improved[metric] = {}
        for s in SYNTH_STEPS:
            P = rng.random((M, M))
            np.fill_diagonal(P, np.nan)
            improved[metric][s] = P
    fold_means = {k: {s: {m: rng.uniform(0, 0.5, 10) for m in SYNTH_MODELS} for s in SYNTH_STEPS}
                  for k in ("pearson", "pearson_pooled", "r2", "mse")}
    pairwise_tests = {k: {s: {"advantage": rng.normal(size=(M, M)), "nd": rng.random((M, M)) < 0.3,
                              "p_adj": rng.random((M, M)) * 0.1} for s in SYNTH_STEPS} for k in fold_means}
    tuning = {v: {"maps": {k: rng.uniform(-0.3, 0.3, (N, K)) for k in ("real",) + SYNTH_STEPS},
                  "order": rng.permutation(N), "vmax": 0.3,
                  "similarity": {"real": np.nan, **{s: float(rng.random()) for s in SYNTH_STEPS}}}
              for v in ("tslp", "rew")}
    attribution = {}
    for v in ("tslp", "rew"):
        exact = rng.normal(size=(n_trials, K, N))
        model = 0.8 * exact + 0.2 * rng.normal(size=exact.shape)
        attribution[v] = {"exact": exact, "model": model, "exact_map": np.abs(exact).mean(0),
                          "model_map": np.abs(model).mean(0), "r2": 0.77, "slope": 0.8, "pattern_r": 0.9}
    cov = {}
    for s in ("step4", "step5", "step6"):
        A = rng.normal(size=(N, N))
        cov[s] = (A @ A.T / N, 0.1 * A @ A.T / N + np.eye(N))
    params = {s: {m: {"length_scales": rng.uniform(0.5, 10, n_latents), "loadings": rng.normal(size=(n_latents, K * N)),
                      "loading_norm": np.r_[0.0, rng.uniform(0.5, 3, n_latents - 1)],
                      "noise": rng.uniform(0, 1, (K, N))} for m in SYNTH_SHARED} for s in SYNTH_STEPS}
    return {
        "steps": SYNTH_STEPS, "models": SYNTH_MODELS, "bin_times": np.linspace(-2, 2, K),
        "example": {"fold": 9, "trial": 3, "z": {s: rng.normal(size=(N, K)) for s in SYNTH_STEPS}},
        "tuning": tuning,
        "fold_correlation": {s: {m: rng.uniform(0, 0.5, 10) for m in SYNTH_MODELS} for s in SYNTH_STEPS},
        "improved": improved, "notebook_fold_means": fold_means, "pairwise_tests": pairwise_tests,
        "attribution": attribution,
        "shared_fraction": {s: {"Baseline / Shared": rng.uniform(0.01, 0.5, 10),
                                "Conditional / Shared": np.full(10, 4e-15) if s in SYNTH_STEPS[:3]
                                else rng.uniform(0.01, 0.5, 10)} for s in SYNTH_STEPS},
        "covariance": cov,
        "bin_covariance": (np.eye(K) + 0.5, 0.05 * np.eye(K) + 0.01),
        "cov_parameters": params,
        "training": {s: {m: {"train": np.linspace(2, 1, 15), "valid": np.linspace(2.1, 1.2, 15)}
                         for m in SYNTH_MODELS} for s in SYNTH_STEPS},
    }


def test_figure_1_layout():
    from src.plot_functions import figure_1
    fig = figure_1(fake_synth())
    assert abs(fig.get_figwidth() * 25.4 - 183) < .5
    assert fig.get_figheight() * 25.4 <= 247
    assert letters_of(fig) == list("abcdef")
    texts = all_text(fig)
    assert any("model schematic" in t for t in texts)
    for caption in ("Constant rate", "PSTH", "Task tuning", "Hidden variable", "Recorded residual covariance",
                    "Designed block covariance"):
        assert any(caption in a.get_title().replace("\n", " ") for a in fig.axes), caption   # long ones wrap
    assert any("correlation" in a.get_ylabel().lower() for a in fig.axes)         # d: headline metric
    assert any("R² = 0.77" in t for t in texts)                                     # f: printed recovery


def test_figure_2_layout():
    from src.plot_functions import figure_2
    fig = figure_2(fake_synth())
    assert abs(fig.get_figwidth() * 25.4 - 183) < .5
    assert fig.get_figheight() * 25.4 <= 247
    assert letters_of(fig) == list("abcde")
    b = [a for a in fig.axes if a.get_label() == "fig2b"]
    assert len(b) == 6 and all(len(a.images) == 1 for a in b)
    for row in (b[0:2], b[2:4], b[4:6]):                                            # one symmetric scale per row
        lims = [a.images[0].get_clim() for a in row]
        assert all(np.isclose(lo, -hi) for lo, hi in lims)


def test_supplementary_synthetic():
    from src.plot_functions import supplementary_synthetic
    figs = supplementary_synthetic(fake_synth())
    assert len(figs) >= 3
    for fig in figs:
        assert abs(fig.get_figwidth() * 25.4 - 183) < .5
        assert fig.get_figheight() * 25.4 <= 247


def test_fold_pairwise_tests_threshold_and_direction():
    from src.plot_functions import _fold_pairwise_tests
    rng = np.random.default_rng(0)
    a = 0.5 + rng.normal(0, 0.01, 10)
    values = {"A": a, "B": a + 0.005, "C": a - 0.1}
    res = _fold_pairwise_tests(values, ("A", "B", "C"), "mse")
    assert res["nd"][1, 0] and res["nd"][0, 1]                    # below the 0.01 threshold: not tested
    assert res["advantage"][2, 0] > 0                              # lower MSE: the row model is better
    assert res["p_adj"][2, 0] == res["p_adj"][0, 2] < 0.05
