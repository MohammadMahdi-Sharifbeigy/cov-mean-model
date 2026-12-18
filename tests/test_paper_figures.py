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
