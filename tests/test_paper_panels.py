import warnings

import matplotlib.pyplot as plt
import numpy as np
import pytest

from src.paper_data import BIN_TIMES
from src.plot_functions import (MODEL, MONKEY, panel_fraction_improved, panel_matrix, panel_placeholder,
                                panel_raincloud, panel_session_paired, panel_time_course,
                                panel_unit_scatter, set_paper_style)

rng = np.random.default_rng(0)


def _scatter_kwargs(**kw):
    base = dict(label_x="R², task mean", label_y="R², task mean + shared", colour_x=MODEL["mean"],
                colour_y=MODEL["mean_cov"], title="Tony", clip_percentile=None, delta_label="ΔR²")
    base.update(kw)
    return base


def test_unit_scatter_clips_and_notes():
    set_paper_style()
    _, ax = plt.subplots()
    x = np.r_[rng.normal(0, .1, 95), np.full(5, -87.0)]
    y = x + .05
    ok = rng.random(100) < 0.5
    out = panel_unit_scatter(ax, (x, y, ok), (x, y, ok), **_scatter_kwargs(clip_percentile=5, delta_label="Δr"))
    assert out["outside"] > 0 and "outside the axis" in ax.get_title(loc="left")
    # independent expectation: points with x and y at or above the limit (5th percentile of all values, minus 0.02)
    lo = np.percentile(np.r_[x, y, x, y], 5) - 0.02
    n_in = int(((x >= lo) & (y >= lo)).sum())
    assert 0 < n_in < 100
    assert out["outside"] == pytest.approx(1 - 2 * n_in / 200)
    assert out["n_plotted"] == 2 * n_in
    drawn = sum(len(c.get_offsets()) for c in ax.collections)     # scatter dots actually on the axes
    assert drawn == 2 * n_in
    assert out["hist_counts"]["train"].sum() == n_in and out["hist_counts"]["valid"].sum() == n_in
    assert ax.get_xlim()[0] > -10


def test_unit_scatter_huge_gain_range_renders():
    _, ax = plt.subplots()
    x = rng.uniform(-50, 50, 60)
    y = x + rng.uniform(-50, 50, 60)
    ok = rng.random(60) < 0.5
    out = panel_unit_scatter(ax, (x, y, ok), (x, y, ok), **_scatter_kwargs())
    assert out["outside"] == 0 and out["hist_counts"]["train"].sum() == 60


def test_unit_scatter_no_clip_has_no_note():
    _, ax = plt.subplots()
    x = rng.normal(0, .1, 30)
    ok = rng.random(30) < 0.5
    out = panel_unit_scatter(ax, (x, x + .1, ok), (x, x + .1, ok), **_scatter_kwargs())
    assert out["outside"] == 0.0 and out["n_plotted"] == 60
    assert "outside" not in ax.get_title(loc="left")


def test_time_course_single_session():
    _, ax = plt.subplots()
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        panel_time_course(ax, {"Tony": rng.normal(size=(3, 21)), "Gin": rng.normal(size=(1, 21))}, BIN_TIMES, "z",
                          shade_window=(0, 2))
    assert len(ax.collections) == 1  # one CI band (Tony), none for Gin
    assert [t.get_text() for t in ax.get_legend().get_texts()] == ["Tony (n = 3)", "Gin (n = 1)"]


def test_session_paired_returns_p():
    _, ax = plt.subplots()
    v = rng.normal(size=12)
    p = panel_session_paired(ax, {"a": v, "b": v + 1}, {"a": "A", "b": "B"}, ["Tony"] * 8 + ["Gin"] * 4,
                             [20] * 12, "y")
    assert 0 <= p < 0.05


def test_fraction_improved_and_raincloud_and_placeholder():
    _, axes = plt.subplots(1, 3)
    per = {"MSE": rng.uniform(0, 100, 6), "R²": rng.uniform(0, 100, 6)}
    panel_fraction_improved(axes[0], per, {"MSE": 50.0, "R²": 60.0}, ["Tony"] * 4 + ["Gin"] * 2, [20] * 6, "%")
    panel_raincloud(axes[1], {"Tony": rng.normal(0.1, 0.2, 200), "Gin": rng.normal(0.1, 0.2, 100)}, "Δ")
    panel_placeholder(axes[2], "schematic")
    assert axes[1].get_ylim()[0] < axes[1].get_ylim()[1]


def test_matrix_grey_mask():
    _, ax = plt.subplots()
    M = rng.normal(size=(8, 8))
    panel_matrix(ax, M, grey_mask=M < 0)
    assert len(ax.images) >= 1


def test_matrix_cluster_colorbar():
    fig, ax = plt.subplots()
    C = np.corrcoef(rng.normal(size=(10, 30)))
    np.fill_diagonal(C, np.nan)
    panel_matrix(ax, C, cluster=True, colorbar_label="corr")
    assert len(ax.child_axes) == 1


def test_outside_note_small_fraction_is_not_zero():
    from src.plot_functions import outside_note
    assert outside_note(0.0) == ""
    assert outside_note(0.0004) == "<0.1% of points outside the axis"
    assert outside_note(0.0123) == "1.2% of points outside the axis"


def test_raincloud_outside_note_counts():
    _, axes = plt.subplots(1, 2)
    g = np.r_[np.linspace(0, 1, 3000), 50.0]                     # one unit of 3001 outside
    panel_raincloud(axes[0], {"Tony": g}, "Δ")
    assert axes[0].get_title(loc="right") == "<0.1% of units outside the axis"
    panel_raincloud(axes[1], {"Tony": np.linspace(0, 1, 50)}, "Δ", clip_percentile=(0, 100))
    assert axes[1].get_title(loc="right") == ""
