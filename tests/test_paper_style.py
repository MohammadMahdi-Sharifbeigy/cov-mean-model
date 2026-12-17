import matplotlib as mpl

from src.plot_functions import new_figure, outside_note, save_paper_figure, set_paper_style


def test_style_sets_fonts_and_pdf_type():
    set_paper_style()
    assert mpl.rcParams["pdf.fonttype"] == 42
    assert mpl.rcParams["font.size"] == 6
    assert mpl.rcParams["font.sans-serif"][0] == "Arial"


def test_save_paper_figure_writes_pdf_and_png(tmp_path):
    fig = new_figure(183, 50)
    assert abs(fig.get_figwidth() - 183 / 25.4) < 1e-9
    paths = save_paper_figure(fig, "x", out_dir=tmp_path)
    assert sorted(p.suffix for p in paths) == [".pdf", ".png"] and all(p.exists() for p in paths)


def test_outside_note():
    assert outside_note(0.0) == ""
    assert outside_note(0.081) == "8.1% of points outside the axis"
