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
