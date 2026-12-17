# Paper Figures Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build every main and Extended Data figure of the paper from the analysis caches with one notebook run. Each real-data figure renders for any group (`"Tony"`, `"Gin"`, `"all"`) or any example session.

**Architecture:**
- `src/paper_data.py` turns the real-data caches into one derived dict per session, cached in `cache/paper-figures/`.
- `src/paper_synthetic.py` does the same for the six synthetic datasets, porting the Python in `R/export_data.py`.
- All drawing goes in a new "paper figures" section at the end of `src/plot_functions.py`: style, panel functions, and one `figure_N` assembly function per figure.
- `paper-figures.ipynb` calls one assembly function per cell and writes `plot/paper/`.

**Tech Stack:** Python 3.13 (`env/`), numpy, scipy, statsmodels, matplotlib, torch (only to read model states), pytest (added in Task 1).

**Spec:** `docs/superpowers/specs/2026-12-17-paper-figures-design.md`. The visual reference is `docs/superpowers/specs/2026-12-17-paper-figures-reference/`. It holds `proto_mixed.py`, the approved Fig. 5 prototype, plus its data builders and two approved renders.

## Global Constraints

**Commands and conventions**
- All commands run from `F:\NeuroElectrophysiology\ground-truth\mean-cov-model-real-data` with `env/Scripts/python.exe`. Tests run as `env/Scripts/python.exe -m pytest tests -q`.
- Commits: stage only the files the task lists. `mean-cov-model-real-analysis.ipynb` and many `plot/` files have uncommitted edits of the user's. Never stage them, and never `git add -A`. Commit messages carry no `Co-Authored-By` trailer; the user removed one from this branch's history.
- Existing functions in `src/plot_functions.py` and `src/helper_functions.py` are not changed. New code is appended.

**Analysis rules (copied from the spec)**
- Variant `others` everywhere. In `cache/real-analysis/<session>/` the plain `mean_cov` files are the `others` variant.
- Selectivity interval −1 to +2 s. SHAP display window −2 to +2 s.
- A unit is selective for a variable if BH-FDR q < 0.05 and standardized effect ≥ 5. Read this from the cached `selectivity/variable_selectivity_significant`; do not recompute it.
- Per-unit improvement: paired Wilcoxon across trials, BH-FDR (`statsmodels multipletests`, `fdr_bh`, alpha 0.05) across the units of one session. "Improved" = significant and better on average. For correlation and R², NaN → 0 before testing; for MSE, NaN is kept and lower is better. This is exactly `improved_units` in `reference/proto_styles.py`, which reproduces `plot_model_metric_improvement`.
- Across sessions: Wilcoxon signed-rank on session medians. CIs: t-based 95% across sessions. Correlations: Spearman. Pooled % is over all units of the group.
- Headline metric (spec §9.2): within-trial correlation (`correlation`) on the y-axes of session panels, unit scatters and gain rainclouds. R² and MSE appear in the %-improved panels and the Extended Data scatters.
- `EXCLUDED_SESSIONS = ("Tony_07Dec15_block1",)` (spec §9.1).
- Example sessions: `"Tony_04Mar16_block1"` for Tony and `"all"`; `"Gin_30Sep15_block1"` for Gin.

**Constants (cache axis orders)**
- Variable order on the 10-variable axis: `("x", "y", "d", "motion", "tunp", "tslp", "rew_ratio", "rew", "choice", "last_choice")`.
- Class order on the 4-class axis: `("movement", "reward_prediction", "reward_outcome", "action_planning")`, with members movement = x, y, d, motion; reward_prediction = tslp, last_choice, rew_ratio; reward_outcome = rew; action_planning = tunp, choice.
- `BIN_TIMES = np.linspace(-2, 2, 21)`, bin 0.2 s. Predictions are counts per bin; divide by 0.2 for spikes s⁻¹.

**Format**
- Widths: 183 mm double column, 89 mm single column. Maximum height 247 mm.
- Arial; labels 6 pt, ticks 5.5 pt; panel letters 8 pt bold lowercase.
- Output: PDF with `pdf.fonttype 42`, plus PNG at 600 dpi.

**Palette**

| Constant | Value |
|---|---|
| `MONKEY` | Tony `#009E73` (marker `o`), Gin `#CC79A7` (marker `D`) |
| `RECORDED` | `#D55E00` |
| `MODEL` | baseline `#C9C9C9`, mean `#56B4E9`, mean_cov `#1F1F1F` |
| `SPLIT` | train `#9A5BC2`, valid `#009E73` |
| `CLASS` | movement `#8C8C8C`, reward_prediction `#0072B2`, reward_outcome `#E69F00`, action_planning `#B8A40C` |

Diverging maps use `coolwarm`.

## Review Focus

1. **A Wilcoxon that cannot run** (identical trials, all-NaN unit) → that unit gets p = 1 and is "not improved"; nothing crashes. *Task 2, `test_improved_units_degenerate`.*
2. **A monkey with a single complete session** (Gin early on, or `group="Gin"` for selectivity) → the time course draws the mean line without a CI band and emits no NaN warnings. *Task 5, `test_time_course_single_session`.*
3. **Extreme metric outliers** (R² −87 in a failed fit) → axes are clipped at the stated percentile, the panel prints "x% of points outside the axis", and the histogram counts only plotted points. *Task 5, `test_unit_scatter_clips_and_notes`.*
4. **A session rerun or finished after the derived cache was built** → the stale derived pickle is rebuilt, because the newest source mtime is stored with it. *Task 2, `test_load_session_rebuilds_when_source_newer`.*
5. **A session whose SHAP runs are still in progress** (accumulator present, no `selectivity/` results; e.g. Tony_29Jan16) → it is left out of `need="selectivity"` lists but kept for `need="metrics"`. *Task 2, `test_list_sessions_needs`.*

---

### Task 1: Test setup and paper style

**Files:**
- Create: `tests/__init__.py` (empty), `tests/conftest.py`, `tests/test_paper_style.py`
- Modify: `src/plot_functions.py` (append section `# ===== paper figures =====`)

**Interfaces:**
- Produces, in `src/plot_functions.py`:
  - constants `MONKEY`, `MONKEY_MARKER`, `RECORDED`, `MODEL`, `SPLIT`, `CLASS`, `MM = 1 / 25.4`, `PAPER_STYLE: dict`;
  - `set_paper_style() -> None` (applies `PAPER_STYLE` via `mpl.rcParams.update`);
  - `mix(colour, amount: float) -> tuple` (blend towards white, as in the prototype);
  - `panel_letter(ax, letter: str, dx: float = -0.18) -> None`;
  - `outside_note(fraction: float) -> str` (returns `""` when 0, else `"{:.1f}% of points outside the axis"`);
  - `new_figure(width_mm: float, height_mm: float) -> Figure`;
  - `save_paper_figure(fig, name: str, out_dir="plot/paper") -> list[Path]` (writes `name.pdf` and `name.png` at 600 dpi and returns both paths).
- Produces, in `tests/conftest.py`: the fixture `fake_session(monkey="Tony", n_units=20, n_trials=40, seed=0) -> dict`. It is a factory returning a dict with exactly the schema of `paper_data.load_session` (defined in Task 2), filled with random but valid values.

- [ ] **Step 1:** Install pytest into the env: `env/Scripts/python.exe -m pip install pytest`. Expected: `Successfully installed pytest-...`.
- [ ] **Step 2: Write the failing tests** in `tests/test_paper_style.py`:

```python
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
```

- [ ] **Step 3:** Run `env/Scripts/python.exe -m pytest tests/test_paper_style.py -q`. Expected: FAIL (ImportError).
- [ ] **Step 4:** Implement the interfaces above. `PAPER_STYLE` is the `rcParams` block of `reference/proto_mixed.py` (lines 29–36) plus `"savefig.dpi": 600`. Write the `fake_session` fixture after Task 2's schema; until then, the stub may return `{}`.
- [ ] **Step 5:** Run the tests. Expected: 3 passed.
- [ ] **Step 6: Commit:** `git add tests/__init__.py tests/conftest.py tests/test_paper_style.py src/plot_functions.py` then `git commit -m "Add paper figure style and test setup"`.

### Task 2: Real-data loader with derived cache

**Files:**
- Create: `src/paper_data.py`, `tests/test_paper_data.py`
- Modify: `tests/conftest.py` (complete `fake_session` with the schema below)

**Interfaces:**
- Produces, in `src/paper_data.py`:
  - constants `CACHE_ROOT = Path("cache/real-analysis")`, `DERIVED_ROOT = Path("cache/paper-figures")`, `EXCLUDED_SESSIONS`, `VARIABLES`, `TASK_VARIABLES` (the last 6 of `VARIABLES`), `CLASSES` (ordered dict name → member tuple), `BIN_TIMES`, `METRICS = ("correlation", "r2", "mse")`, `MODELS = ("baseline", "mean", "mean_cov")`, `EXAMPLE = {"Tony": "Tony_04Mar16_block1", "Gin": "Gin_30Sep15_block1", "all": "Tony_04Mar16_block1"}`;
  - `list_sessions(group: str, need: str = "metrics", root: Path = CACHE_ROOT) -> list[str]`:
    - `need="metrics"` requires `r2_unit_valid_mean_cov.pkl`;
    - `need="selectivity"` also requires `selectivity/variable_selectivity_significant.pkl`;
    - returns Tony sessions sorted, then Gin sessions sorted, filtered by `group` and minus `EXCLUDED_SESSIONS`;
  - `improved_units(trial_base, trial_model, lower_is_better: bool) -> np.ndarray[bool]`;
  - `load_session(session: str, root: Path = CACHE_ROOT, derived_root: Path = DERIVED_ROOT) -> dict` (schema below).
- The `load_session` dict (the schema every figure consumes):
  - `"name"`, `"monkey"` (`"Tony"`/`"Gin"`), `"n_units"`, `"n_trials_valid"`;
  - `"metric"[split][metric][model]`: per-unit array (`*_unit_*` files), with split ∈ `("train", "valid")`;
  - `"improved"[split][metric]`: mean_cov vs mean;
  - `"improved_mean"[split][metric]`: mean vs baseline;
  - `"traces"`: dict with keys `Y`, `baseline`, `mean`, `mean_cov`. These are fold-0 validation arrays (trials, 21, units) from `Y_valid_mean`, `Y_valid_baseline_hat`, `Y_valid_mean_hat` and `Y_valid_mean_cov_hat`;
  - `"shared"`: filled in Task 3;
  - `"selectivity"`: `None` here, filled in Task 3;
  - `"source_mtime"`: the newest mtime (float) of all files read.

- [ ] **Step 1: Write the failing tests** in `tests/test_paper_data.py`. They build tiny fake cache folders under `tmp_path` with pickles of the right names and shapes.

```python
def test_improved_units_detects_better_model():
    base = [np.zeros(30), np.zeros(30)]; model = [np.full(30, 1.0) + rng.normal(0, .1, 30), rng.normal(0, .1, 30)]
    assert improved_units(base, model, lower_is_better=False).tolist() == [True, False]

def test_improved_units_degenerate():   # Review Focus 1
    base = [np.ones(30), np.full(30, np.nan)]; model = [np.ones(30), np.full(30, np.nan)]
    assert improved_units(base, model, lower_is_better=False).tolist() == [False, False]

def test_improved_units_mse_lower_is_better():
    assert improved_units([np.full(30, 2.0) + noise], [np.full(30, 1.0) + noise], lower_is_better=True).tolist() == [True]

def test_list_sessions_needs(tmp_path):   # Review Focus 5
    # Tony_A: metrics + selectivity; Tony_B: metrics only; Gin_A: metrics + selectivity; Tony_07Dec15_block1: metrics
    assert list_sessions("all", "metrics", root=tmp_path) == ["Tony_A", "Tony_B", "Gin_A"]
    assert list_sessions("Tony", "selectivity", root=tmp_path) == ["Tony_A"]

def test_load_session_schema(tmp_path):
    d = load_session("Tony_A", root=..., derived_root=...)
    assert d["monkey"] == "Tony" and d["metric"]["valid"]["correlation"]["mean_cov"].shape == (d["n_units"],)
    assert d["improved"]["train"]["mse"].dtype == bool

def test_load_session_rebuilds_when_source_newer(tmp_path):   # Review Focus 4
    first = load_session("Tony_A", ...); rewrite r2_unit_valid_mean_cov.pkl with new values and a later mtime
    assert not np.array_equal(load_session("Tony_A", ...)["metric"]["valid"]["r2"]["mean_cov"], first["metric"]["valid"]["r2"]["mean_cov"])
```

- [ ] **Step 2:** Run `env/Scripts/python.exe -m pytest tests/test_paper_data.py -q`. Expected: FAIL (ImportError).
- [ ] **Step 3:** Implement `src/paper_data.py`.
  - `improved_units` ports `reference/proto_styles.py:28-40`.
  - `load_session` reads `derived_root/<session>.pkl` when its stored `source_mtime` is at least the newest mtime of the source files. Otherwise it rebuilds the derived dict and writes it.
- [ ] **Step 4:** Complete `fake_session` in `tests/conftest.py` with this schema, plus a `"shared"` and a `"selectivity"` entry shaped as in Task 3.
- [ ] **Step 5:** Run the tests. Expected: all of `test_paper_data.py` and `test_paper_style.py` pass.
- [ ] **Step 6: Commit:** `git add src/paper_data.py tests/test_paper_data.py tests/conftest.py` then `git commit -m "Add real-data loader for paper figures"`.

### Task 3: Shared-covariance and selectivity summaries

**Files:**
- Modify: `src/paper_data.py`, `tests/test_paper_data.py`

**Interfaces:**
- Consumes: `load_session` from Task 2.
- Produces, in `src/paper_data.py`:
  - `shared_summary(state: dict) -> dict` with keys:
    - `fraction` (float);
    - `spectrum` (cumulative, 1-D);
    - `length_scales_s` and `loading_norm` (only latents with a loading norm > 5% of the max);
    - `corr` (U × U same-bin correlation, NaN diagonal).

    It ports `shared_covariance` and the related lines of `reference/proto_styles.py:43-79`. `load_session` stores it under `"shared"`, from fold 0 of `mean_cov_lit_model_state`.
  - `"selectivity"` is filled by `load_session` when `selectivity/` exists. It is a dict with:
    - `shap_z`: (10, 21, U), the trial mean of `shap/shap_values_standardized_null`;
    - `effect`: (10, U) from `variable_selectivity_standardized_null`;
    - `q`: (10, U);
    - `significant`: (10, U) bool;
    - `classes`: (4, U) bool from `class_selectivity_significant`.
  - `time_course(shap_z) -> np.ndarray (10, 21)`: mean over units of `|shap_z|`.
  - `peak_times(curves (10, 21), bin_times=BIN_TIMES) -> np.ndarray (10,)`: argmax over the full −2 to +2 s window (spec §8a.2).
  - `selectivity_table(sessions: list[dict]) -> tuple[np.ndarray (S, 10), np.ndarray (S, 10) bool]`. Returns the % of units selective per session × variable, and "has ≥ 1 selective unit" (spec §8a.1).
  - `class_overlap(classes (4, U)) -> dict[str, int]`: counts over the three task classes (prediction, outcome, planning). Keys are the 7 non-empty combinations joined by `"+"` in class order, plus `"none"`. Movement is excluded.
  - `mixed_fraction(classes) -> float`: share of units with ≥ 2 task classes.

- [ ] **Step 1: Write the failing tests:**

```python
def test_shared_summary_rank_one():
    state = fake_state(T=21, U=5, K=2, loadings only on latent 0)
    s = shared_summary(state)
    assert s["spectrum"][0] > 0.99 and len(s["length_scales_s"]) == 1 and s["corr"].shape == (5, 5)

def test_peak_times_uses_full_window():
    curves = np.zeros((10, 21)); curves[0, 2] = 1.0       # peak at -1.6 s, before the selectivity window
    assert peak_times(curves)[0] == pytest.approx(-1.6)

def test_selectivity_table_and_grey_cells():
    pct, any_sel = selectivity_table([session with significant[7] = [T, F, F, F], rest False])
    assert pct[0, 7] == 25.0 and any_sel[0, 7] and not any_sel[0, 0]

def test_class_overlap_counts():
    classes = np.array([[1, 0, 0], [1, 1, 0], [0, 1, 0], [0, 0, 0]], bool)   # movement, pred, outcome, planning × 3 units
    assert class_overlap(classes) == {"reward_prediction": 0, "reward_outcome": 1, "action_planning": 0,
        "reward_prediction+reward_outcome": 1, "reward_prediction+action_planning": 0,
        "reward_outcome+action_planning": 0, "reward_prediction+reward_outcome+action_planning": 0, "none": 1}
    assert mixed_fraction(classes) == pytest.approx(1 / 3)
```

- [ ] **Step 2:** Run them. Expected: FAIL.
- [ ] **Step 3:** Implement the functions and extend `load_session`.
- [ ] **Step 4:** Run `env/Scripts/python.exe -m pytest tests -q`. Expected: all pass. Then check on real data: `env/Scripts/python.exe -c "from src.paper_data import *; d=load_session('Tony_04Mar16_block1'); print(d['n_units'], d['selectivity']['classes'].shape, round(d['shared']['fraction'],3))"`. Expected: `75 (4, 75)` and a fraction between 0 and 1.
- [ ] **Step 5: Commit:** `git add src/paper_data.py tests/test_paper_data.py` then `git commit -m "Add shared-covariance and selectivity summaries"`.

### Task 4: Cleaned-trial export for Fig. 3

**Files:**
- Modify: `mean-cov-model-real-analysis.ipynb`. Add one code cell directly after cell 12, the cell that builds `sessions`. **Do not stage this file.**
- Modify: `src/paper_data.py`, `tests/test_paper_data.py`

**Interfaces:**
- The notebook cell writes `cache/real-analysis/<name>/trials.pkl` for every entry of `sessions`, as a dict with these keys:
  - `spikes`: trials × units × 21 counts per bin;
  - `task_vars`: trials × 6;
  - `task_var_names`;
  - `position_vars`: trials × 4 × 21;
  - `position_var_names`;
  - `unit_names`;
  - `trial_indices`;
  - `bin_times`.

  The values come from `session["spikes"]`, `session["task_vars"]` and so on, as cell 12 leaves them. The cell writes only and changes no variable. It uses `save_cache(_subdir=f"real-analysis/{session['name']}", trials=...)`.
- Produces: `load_trials(session: str, root=CACHE_ROOT) -> dict | None` (`None` when `trials.pkl` is missing; figures then draw the Fig. 3 panels that need it as "not available").

- [ ] **Step 1:** Write the failing test `test_load_trials_missing_returns_none` and `test_load_trials_reads_dict`, using `tmp_path`.
- [ ] **Step 2:** Run it. Expected: FAIL.
- [ ] **Step 3:** Implement `load_trials`. Add the notebook cell with this markdown title above it: "Export cleaned trials for the paper figures (writes only)."
- [ ] **Step 4:** Run the tests (pass). Then run notebook cells 1–13 plus the new cell; the user can do this, since it needs the data files. Check that `ls cache/real-analysis/*/trials.pkl | wc -l` equals the number of non-skipped sessions.
- [ ] **Step 5: Commit:** `git add src/paper_data.py tests/test_paper_data.py` then `git commit -m "Add cleaned-trial loader"`. Tell the user the notebook cell is added but not committed.

### Task 5: Panel functions

**Files:**
- Modify: `src/plot_functions.py` (paper section)
- Create: `tests/test_paper_panels.py`

**Interfaces:**
- Produces, in `src/plot_functions.py`:
  - `panel_unit_scatter(ax, train: tuple, valid: tuple, label_x: str, label_y: str, colour_x: str, colour_y: str, title: str, clip_percentile: float | None, delta_label: str) -> dict`.
    - `train` and `valid` are each `(x, y, improved)`.
    - It is the approved prototype panel b (`reference/proto_mixed.py`, panel b block), generalized: half-plane tints `mix(colour_y, 0.07)` above and `mix(colour_x, 0.14)` below; corner labels; train/valid dots at alpha 0.35/0.5 with open n.s. dots; a top-right diagonal histogram (train filled at alpha 0.35, validation as a step outline at alpha 0.7, dotted medians); the legend upper left; the title plus `outside_note`.
    - It returns `{"outside": fraction, "n_plotted": int}`.
  - `panel_session_paired(ax, values: dict[str, np.ndarray], labels: dict[str, str], monkeys: list[str], n_units: list[int], ylabel: str) -> float`. This is Style A, prototype panel d. It draws a Wilcoxon bracket between the last two conditions and returns its P.
  - `panel_fraction_improved(ax, per_session: dict[str, np.ndarray], pooled: dict[str, float], monkeys, n_units, ylabel) -> None`. This is Style B, prototype panel e.
  - `panel_raincloud(ax, values_by_monkey: dict[str, np.ndarray], ylabel: str, clip_percentile=(1, 99)) -> None`. This is prototype panel f.
  - `panel_time_course(ax, curves_by_monkey: dict[str, np.ndarray (S, T)], t: np.ndarray, ylabel: str, shade_window: tuple | None = None) -> None`. It draws a mean line plus a t-based 95% CI per monkey; with S = 1 there is no band. The legend shows `"{monkey} (n = S)"`.
  - `panel_matrix(ax, M, cmap="coolwarm", symmetric=True, cluster=False, grey_mask=None, colorbar_label=None) -> None`.
  - `panel_placeholder(ax, text: str) -> None` (a labelled box, for the schematics).

- [ ] **Step 1: Write the failing tests** (Agg backend, data from `fake_session`):

```python
def test_unit_scatter_clips_and_notes():   # Review Focus 3
    x = np.r_[rng.normal(0, .1, 95), np.full(5, -87.0)]; y = x + .05
    out = panel_unit_scatter(ax, (x, y, ok), (x, y, ok), ..., clip_percentile=5, delta_label="Δr")
    assert out["outside"] > 0 and "outside the axis" in ax.get_title(loc="left")
    assert out["n_plotted"] == int(round((1 - out["outside"]) * 100))

def test_time_course_single_session():   # Review Focus 2
    with warnings.catch_warnings(): warnings.simplefilter("error")
        panel_time_course(ax, {"Tony": rng.normal(size=(3, 21)), "Gin": rng.normal(size=(1, 21))}, BIN_TIMES, "z")
    assert len(ax.collections) == 1        # one CI band (Tony), none for Gin

def test_session_paired_returns_p():
    p = panel_session_paired(ax, {"a": v, "b": v + 1}, ...)
    assert 0 <= p < 0.05

def test_matrix_grey_mask():
    panel_matrix(ax, M, grey_mask=M < 0); assert len(ax.images) >= 1
```

- [ ] **Step 2:** Run them. Expected: FAIL.
- [ ] **Step 3:** Implement the functions. Port the prototype code; do not invent new styling.
- [ ] **Step 4:** Run `env/Scripts/python.exe -m pytest tests -q`. Expected: all pass.
- [ ] **Step 5: Commit:** `git add src/plot_functions.py tests/test_paper_panels.py` then `git commit -m "Add paper panel functions"`.

### Task 6: Fig. 5 (shared variability) and Fig. 4 (task mean vs PSTH)

**Files:**
- Modify: `src/plot_functions.py`
- Create: `tests/test_paper_figures.py`

**Interfaces:**
- Consumes: Task 2/3 schema and Task 5 panels.
- Produces:
  - `figure_5(data: dict[str, dict], group: str, example: str | None = None, pooled_b: bool = False) -> Figure`. `data` maps session name → `load_session` dict. The figure is 183 × 150 mm, 3 × 3 grid, letters a–i, laid out as `reference/proto_mixed.py` with these changes:
    - the metric is correlation (spec §9.2): panel a is unchanged; b is a correlation scatter with label "Δr"; d is the median correlation per session; e is unchanged (MSE, correlation, R²); f is a raincloud of Δr;
    - panel i is the median Δr vs number of units with Spearman ρ (spec §9.3);
    - `pooled_b=True` draws b from all units of `group`; that is the Extended Data form.
  - `figure_4(data, group, example=None, pooled_b=False) -> Figure`: 183 × ~150 mm, panels a–e as in spec §6.4. The models compared are `baseline` (colour `MODEL["baseline"]`) and `mean`, and `improved_mean` gives the flags.

- [ ] **Step 1: Write the failing tests:**

```python
def test_figure_5_layout(fake_sessions):   # 3 Tony + 2 Gin fake sessions
    fig = figure_5(fake_sessions, "all", example="Tony_0")
    assert abs(fig.get_figwidth() * 25.4 - 183) < .5
    letters = [t.get_text() for a in fig.axes for t in a.texts if t.get_fontweight() == "bold" and len(t.get_text()) == 1]
    assert letters == list("abcdefghi")
    assert any("correlation" in a.get_ylabel().lower() for a in fig.axes)

def test_figure_5_group_filters(fake_sessions):
    fig = figure_5(fake_sessions, "Gin", example="Gin_0")   # renders with only the Gin sessions; legend says n = 2

def test_figure_4_layout(fake_sessions):
    assert letters_of(figure_4(fake_sessions, "all", example="Tony_0")) == list("abcde")
```

- [ ] **Step 2:** Run them. Expected: FAIL.
- [ ] **Step 3:** Implement `figure_5` and `figure_4`.
- [ ] **Step 4:** Run the tests (pass). Then render both on real data:

```python
data = {s: load_session(s) for s in list_sessions("all")}
save_paper_figure(figure_5(data, "all"), "fig5_check", out_dir="plot/paper/check")
```

Open the PNG and check it panel by panel against `reference/fig_shared_mixed_white_b-example.png`: no overlapping text, and the note shown when points are clipped. Repeat with `figure_4`.
- [ ] **Step 5: Commit:** `git add src/plot_functions.py tests/test_paper_figures.py` then `git commit -m "Add figures 4 and 5"`.

### Task 7: Fig. 6 (timing) and Fig. 7 (selectivity)

**Files:**
- Modify: `src/plot_functions.py`, `tests/test_paper_figures.py`

**Interfaces:**
- Consumes: `time_course`, `peak_times`, `selectivity_table`, `class_overlap`, `mixed_fraction` (Task 3); `panel_time_course`, `panel_matrix` (Task 5).
- Sessions: only those from `list_sessions(group, "selectivity")`.
- Produces:
  - `figure_6(data, group, example=None) -> Figure`: 183 × ~150 mm, panels a–d as in spec §6.6.
    - Variable order: `("tslp", "last_choice", "rew_ratio", "rew", "tunp", "choice")` under the class headers reward prediction · outcome · action planning. The movement variables are summed into one extra map in panel a.
    - Panel b shades −1 to +2 s at alpha 0.06.
  - `figure_7(data, group, example=None) -> Figure`: 183 × ~150 mm, panels a–e as in spec §6.7.
    - Class colours from `CLASS`.
    - The effect threshold line sits at 5.
    - In panel c, the grey cells are `~any_sel`, and the "n/N sessions" count is printed per variable.

- [ ] **Step 1: Write the failing tests:** `test_figure_6_layout` (letters a–d; panel b has 6 small axes) and `test_figure_7_layout`. The latter checks letters a–e, that the panel c text contains `"/"`, and that a threshold line has ydata 5.
- [ ] **Step 2:** Run them. Expected: FAIL.
- [ ] **Step 3:** Implement both.
- [ ] **Step 4:** Run the tests (pass). Render both on real data for `"all"`, `"Tony"` and `"Gin"` into `plot/paper/check/` and inspect the PNGs. The legends must show Gin n = 4 and Tony n = 9 while 13 sessions are complete.
- [ ] **Step 5: Commit:** `git add src/plot_functions.py tests/test_paper_figures.py` then `git commit -m "Add figures 6 and 7"`.

### Task 8: Fig. 3 (data and task) and per-session galleries

**Files:**
- Modify: `src/plot_functions.py`, `tests/test_paper_figures.py`

**Interfaces:**
- Consumes: `load_trials` (Task 4).
- Produces:
  - `figure_3(data, trials: dict[str, dict | None], group, example=None) -> Figure`: panels a–e as in spec §6.3.
    - Panel a is `panel_placeholder("arena and task schematic")`.
    - Panels b, c and e need `trials`. A missing entry draws `panel_placeholder("cleaned trials not exported")`.
  - `session_gallery(d: dict, trials: dict | None) -> Figure`: 183 mm wide, one page per session with the Ex panels of Figs 4–7:
    - traces;
    - both unit scatters (correlation; R² as an inset or a second row);
    - the correlation matrix;
    - SHAP maps and the selectivity matrix, only when `d["selectivity"]` is not None.

- [ ] **Step 1: Write the failing tests:** `test_figure_3_without_trials_uses_placeholder` and `test_session_gallery_without_selectivity` (fewer axes, no error).
- [ ] **Step 2:** Run them. Expected: FAIL.
- [ ] **Step 3:** Implement both.
- [ ] **Step 4:** Run the tests (pass), render on real data and inspect.
- [ ] **Step 5: Commit:** `git add src/plot_functions.py tests/test_paper_figures.py` then `git commit -m "Add figure 3 and session galleries"`.

### Task 9: Synthetic data module

**Files:**
- Create: `src/paper_synthetic.py`, `tests/test_paper_synthetic.py`

**Interfaces:**
- Ports the computing code of `R/export_data.py` into functions. The CSV writing is not ported. `R/` stays untouched.
- Produces:
  - `STEPS = ("step1", ..., "step6")`;
  - `MODEL_LABELS`, the five labels exactly as keys of `synth_results.pkl`;
  - `prepare() -> dict`, as `export_data.py:52-103`: the recorded data plus `prep`;
  - `generate_all(prep, seed=...) -> dict[str, dict]`, as `export_data.py:104-139`. Per step it returns the counts plus the injected noise for steps 4–6;
  - `load_results() -> dict`, from `cache/synth_results.pkl`;
  - `fold_metric(results, step, label, metric="correlation") -> np.ndarray (n_folds,)`: per fold, the median over units of each unit's mean over trials of the within-trial metric (spec §8a.5);
  - `improved_fraction(results, step, label_base, label_model, metric) -> float`: pooled over folds and units, with the Task 2 `improved_units` test per fold;
  - `example_trial(datasets, trial: int) -> dict[str, np.ndarray (units, bins)]`: z-scored per unit over its dataset;
  - `tuning_maps(prep, datasets) -> dict`, as `export_data.py:184-209`;
  - `covariance_pair(step, label="Conditional / Shared") -> tuple[np.ndarray, np.ndarray]` (truth, learned; unit × unit, bin-averaged, last fold), as `export_data.py:211-252`;
  - `bin_covariance_pair(step, label) -> tuple`: bin × bin, averaged over units;
  - `shared_fraction(step, label) -> np.ndarray (n_folds,)`;
  - `cov_parameters(step, label) -> dict`: length-scales, loading norms and noise, as `export_data.py:324-352`;
  - `attribution_recovery(ensemble: bool = True) -> dict`, as `export_data.py:254-288`. It returns per variable (`tslp`, `rew`) the exact and model maps and r2, slope and pattern r.

- [ ] **Step 1: Write the failing tests:**

```python
def test_fold_metric_shape():
    r = load_results(); assert fold_metric(r, "step3", MODEL_LABELS[3]).shape == (10,)

def test_no_hallucinated_covariance():   # spec claim, datasets 1-3
    assert np.all(shared_fraction("step3", "Conditional / Shared") < 1e-3)

def test_attribution_recovery_matches_recorded_numbers():
    a = attribution_recovery(ensemble=True)
    assert a["rew"]["r2"] == pytest.approx(0.90, abs=0.01) and a["tslp"]["r2"] == pytest.approx(0.77, abs=0.01)

def test_dataset6_has_anticorrelated_block():
    truth, learned = covariance_pair("step6"); assert truth[:11, 11:22].mean() < 0 and learned[:11, 11:22].mean() < 0
```

- [ ] **Step 2:** Run them. Expected: FAIL.
- [ ] **Step 3:** Implement the module by porting. Keep the `export_data.py` line references in the docstrings.
- [ ] **Step 4:** Run the tests. Expected: pass. If `attribution_recovery` misses 0.77 / 0.90, stop and report: the port differs from the notebook.
- [ ] **Step 5: Commit:** `git add src/paper_synthetic.py tests/test_paper_synthetic.py` then `git commit -m "Add synthetic data module for paper figures"`.

### Task 10: Fig. 1 and Fig. 2 (synthetic) with supplementary panels

**Files:**
- Modify: `src/plot_functions.py`, `tests/test_paper_figures.py`

**Interfaces:**
- Consumes: Task 9.
- Produces:
  - `figure_1(synth: dict) -> Figure`: panels a–f as in spec §6.1; `synth` is built by the notebook from the Task 9 functions. Panel a is `panel_placeholder("model schematic")`, and panel d's y-axis is correlation.
  - `figure_2(synth) -> Figure`: panels a–e as in spec §6.2. Panel b has three rows (datasets 4, 5, 6) of truth | learned on a symmetric scale per row.
  - `supplementary_synthetic(synth) -> list[Figure]`. It restyles the training curves, five-model predictions, independent noise, pooled r and pairwise test matrices, by calling the existing `plot_statistics_heatmap`, `plot_training_history` and `plot_prediction` inside `set_paper_style()` where they accept an `ax`. Where they do not, it redraws with the paper panels. The existing functions are not edited.

- [ ] **Step 1: Write the failing tests:** `test_figure_1_layout` (letters a–f) and `test_figure_2_layout` (letters a–e; panel b has 6 image axes). Both use a small `synth` fixture with random arrays of the right shapes.
- [ ] **Step 2:** Run them. Expected: FAIL.
- [ ] **Step 3:** Implement.
- [ ] **Step 4:** Run the tests (pass). Render on real synthetic caches and inspect: the dataset 6 blocks are visible, and Fig. 2a is ≈ 0 for datasets 1–3 under the Conditional mean.
- [ ] **Step 5: Commit:** `git add src/plot_functions.py tests/test_paper_figures.py` then `git commit -m "Add synthetic figures 1 and 2"`.

### Task 11: Notebook and full render

**Files:**
- Create: `paper-figures.ipynb`
- Modify: `.gitignore` (add `cache/paper-figures/` only if `cache/` is not already ignored; it is, so no change is expected)

**Interfaces:**
- Consumes: everything above.
- Notebook cells, in order:
  1. Imports, `set_paper_style()`, `os.chdir` to the project root.
  2. `data = {s: load_session(s) for s in list_sessions("all")}`; `trials = {s: load_trials(s) for s in data}`.
  3. Build `synth` (Task 9).
  4. Fig. 1, Fig. 2 and the synthetic supplementary.
  5. One cell each for Figs 3–7 with `group="all"`, saved as `fig<N>`.
  6. Extended Data: Figs 4–7 for `"Tony"` and `"Gin"`, with `pooled_b=True` for Figs 4–5, saved as `ed_fig<N>_<group>`.
  7. Session galleries, saved as `ed_session_<name>`.
  8. A printed summary: sessions used per figure and the excluded sessions.

- [ ] **Step 1:** Create the notebook.
- [ ] **Step 2:** Run it end to end: `env/Scripts/python.exe -m jupyter nbconvert --to notebook --execute paper-figures.ipynb --output paper-figures.ipynb`. Expected:
  - no error;
  - `plot/paper/` holds fig1–fig7 (PDF and PNG), `ed_fig4..7_{Tony,Gin}`, and one gallery per session;
  - the summary lists Tony_07Dec15_block1 as excluded.
- [ ] **Step 3:** Open every main-figure PNG. Check for overlaps and clipped text, check that the session counts in the legends match the summary, and check the units of the axis labels. Fix and re-run until clean.
- [ ] **Step 4:** Run `env/Scripts/python.exe -m pytest tests -q`. Expected: all pass.
- [ ] **Step 5: Commit:** `git add paper-figures.ipynb` then `git commit -m "Add paper figures notebook"`. Do not commit `plot/paper/` images unless the user asks.
