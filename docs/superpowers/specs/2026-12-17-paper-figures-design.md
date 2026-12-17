# Paper figures: design

Date: 2026-12-17. Status: draft for approval; open questions answered (§9).

## 1. Intent

All the work now goes into a single paper. Its figures must show two things:

- **Validation.** On synthetic data with a known ground truth, the mean–covariance model recovers the structure that was put in. It does not invent structure that was not put in.
- **Findings.** What the model reveals in macaque dlPFC during free foraging, shown for single example sessions and aggregated across sessions. Aggregates are split by monkey (Tony, Gin) and also pooled.

The figures should match the quality and look of Nature, Nature Neuroscience and Nature Communications. They should be built in a way that can be re-run as the remaining sessions finish training.

**Success:** every main and Extended Data figure comes from one notebook run, reading the analysis caches directly. Each figure renders for any group (`"Tony"`, `"Gin"`, `"all"`) or example session, with no manual layout work.

## 2. Goals, non-goals, anti-goals

**Goals**
- Two synthetic validation figures:
  - the dataset construction steps;
  - covariance matrices (ground truth vs learned) and heatmaps.
- Five real-data main figures, listed in §6.
- Extended Data versions of the real-data figures:
  - per monkey;
  - per-session galleries for single-session panels.
- A slot for a later cross-group covariance figure, so that adding it later does not renumber the others.

**Non-goals (now)**
- The cross-group covariance figure itself. Its multi-session analysis has not been run yet.
- The model schematic and the arena schematic as code. These are drawn once by hand (§7.4).
- Rewriting the old R figure pipeline (`R/`). It belongs to the old two-paper plan and is not used.

**Anti-goals: the figures fail if any of these happen, even if they render**
- A number in a figure disagrees with the notebook's own analysis. For example, a per-unit test or FDR scope differs from `plot_model_metric_improvement`.
- A variant other than `others` is used for any mean + shared result.
- Selectivity uses a window other than −1 to +2 s, or SHAP time courses use a window other than −2 to +2 s.
- Points that fall outside an axis are dropped without saying so on the panel.
- Monkey and model colours are used inconsistently from one figure to the next.

## 3. Constraints

**Analysis rules (project rules)**
- Variant `others` everywhere. In `cache/real-analysis/<session>/`, the plain `mean_cov` files are the `others` variant.
- Selectivity interval −1 to +2 s.
- The SHAP training and display window is −2 to +2 s.
- Selectivity criterion: BH-FDR q < 0.05 and standardized effect ≥ 5, as in the notebook.

**Writing rules**
- Panel descriptions, legends and on-figure text are written for the paper's readers.
- Citations in any accompanying text are numeric only.

**Code rules**
- Plot functions live in `src/plot_functions.py` and are called from a notebook.
- Python 3.13 env in `env/`.

**Journal format**
- Widths: 183 mm (double column) or 89 mm (single column). Maximum height 247 mm.
- Text: Arial, 5–7 pt.
- Panel letters: lowercase, bold, 8 pt.
- Output: vector PDF with editable text (`pdf.fonttype 42`), plus PNG at 600 dpi.

**Data available today**

| Analysis | Sessions |
|---|---|
| Metrics and predictions for baseline / mean / mean_cov | All 31 sessions: Tony 19, Gin 12 |
| Repeated-run SHAP and selectivity | 13 sessions: Tony 9, Gin 4 |

The SHAP and selectivity runs for the other sessions are still running. The code finds which sessions are complete and lists the session count on each panel.

**Synthetic results (already cached)**
- Per-fold metrics: `cache/synth_results.pkl` and `metrics_csv/synthetic/...`.
- Checkpoints: `checkpoints/synthetic/{step}/{model}/fold_{k}`.
- SHAP for dataset 3, single run and repeated runs: `cache/shap_values_*step3*`.
- Generator outputs. The code can regenerate them from `src/synthethic.py` with fixed seeds, as `R/export_data.py` does.

## 4. Approaches considered

| | Approach | Trade-off |
|---|---|---|
| **A (chosen)** | Python/matplotlib: panel functions plus one assembly function per figure in `src/plot_functions.py`, called from a new `paper-figures.ipynb` that reads the caches directly. | More layout code than ggplot. In return there is no export step, one language, and the same numbers as the analysis notebook. |
| B | R/ggplot + patchwork, fed by CSVs that Python exports. | Nicer layout for less code, but two languages and an export step that must be re-run (and can drift) after each new session. |
| C | Panels from code, assembled by hand in Illustrator or Inkscape. | Full control but not reproducible. Every session update means redoing the layout. |

You picked A.

## 5. Visual style (decided with you on prototypes)

The look comes from the "shared variability" prototype. You chose a panel-by-panel mix of three styles, with palette C and all-white panels ("version 2"). The reference is the prototype in `2026-12-17-paper-figures-reference/`. It holds `proto_mixed.py`, the throwaway script that draws Fig. 5. `proto_styles.py` and `train_data.py` build its data, and the two PNGs are the approved renders. The builder ports it into the real code (§6.5).

**Palette: fixed meaning in every figure**

| Role | Colour |
|---|---|
| Tony | green `#009E73`, circles |
| Gin | purple `#CC79A7`, diamonds |
| Recorded activity | vermillion `#D55E00` |
| Task mean model | light blue `#56B4E9` |
| Task mean + shared model | near-black `#1F1F1F` |
| PSTH (baseline) model | light grey `#C9C9C9` |
| Train vs validation, in scatter panels only | train purple `#9A5BC2`, validation green `#009E73`. You confirmed these colours even though they repeat the monkey hues. |
| Diverging maps (correlations, standardized SHAP) | `coolwarm`, symmetric about 0 |

**Panel conventions (named after the prototype styles you picked)**

- **Style A, session summaries.**
  - One dot per session, coloured and shaped by monkey and sized by number of units.
  - Thin grey lines join each session's dots across conditions.
  - A thick black bar marks the median.
  - Significance is shown as a bracket labelled "P < 0.001" or with the exact P.
- **Style B, distributions and secondary summaries.**
  - Axes offset 3 pt from the data.
  - Rainclouds (half violin, IQR bar, white median dot, jittered units) for per-unit distributions.
  - For fractions, one dot per session plus a line for all units pooled, labelled as pooled.
  - Mean ± 95% CI where the panel summarizes across sessions.
- **Style C, example traces and time courses.**
  - Example traces: recorded in vermillion, models in their colours, dashed line at the press.
  - Population time courses: a mean line per monkey with a shaded 95% CI across sessions. No line per session.
  - Matrices: `coolwarm` with units clustered and no frame.
- **Unit scatter (model vs model), as in prototype panel b.**
  - Equal axes with a dashed identity line.
  - The half above the diagonal is tinted with the better-model colour (very light), the half below with the other model's colour. Corner labels say which model is better on each side.
  - Train dots (purple) and validation dots (green) are both semi-transparent (alpha 0.35 / 0.5). Units improved after FDR are filled; units that are not significant are drawn as open circles.
  - A diagonal histogram of the per-unit difference sits in the top-right corner, with its 0 on the identity line. Train is drawn as light filled bars and validation as a step outline; a dotted line marks each median.
  - The legend sits in the empty upper left, with counts per category.
- **Outliers.** Axes are clipped at a stated percentile. The panel title prints "x% of points outside the axis". The histogram counts exactly the plotted units.
- **Typography.**
  - 6 pt labels and 5.5 pt ticks.
  - Lowercase bold panel letters.
  - Row titles in bold where a figure has rows with different content.
  - Grey secondary text for session names and notes.

## 6. Figures

Numbering assumes synthetic validation first, then real data. The figure numbers are slots and can be reordered later. "Ex" = example session; "Agg" = aggregated over sessions for the requested group.

### 6.1 Fig. 1: synthetic datasets and recovery of the mean (183 × ~150 mm)

Readers see how each synthetic dataset adds one ingredient. They also see that the model learns task tuning only when the data contain it.

| Panel | Content | Data |
|---|---|---|
| a | Model schematic: covariates → transformer mean μ(x); residuals → low-rank, time-smooth covariance Σ. | hand-drawn SVG (§7.4) |
| b | The six datasets as a row of six small columns. Each column has one line naming the added ingredient (constant rate · PSTH · task tuning · hidden variable · recorded residual covariance · designed block covariance) and one held-out trial as a unit × time heatmap (z-scored counts). Same trial and unit order in all six. | generators (`src/synthethic.py`), fixed seed |
| c | Tuning maps (time since last press × reward) for one unit, recorded vs datasets 3–6, with map similarity r. | generator output + recorded data |
| d | Held-out R² per dataset for the five models (Zero/Id, Baseline/Id, Baseline/Shared, Conditional/Id, Conditional/Shared). One dot per fold; the median is a bar. | `synth_results.pkl` |
| e | Per-unit improvement fractions (Style B) for the key contrasts: Conditional vs Baseline; Shared vs Identity under each mean. | per-fold metric CSVs |
| f | Attribution recovery, dataset 3. Model SHAP vs exact generator SHAP: unit × time maps for time since last press and reward, plus a scatter with R² and slope. | `shap_values_*step3*`, exact SHAP |

### 6.2 Fig. 2: synthetic covariance recovery (183 × ~170 mm)

Readers see that the model invents no shared covariance when none exists, and that a mean which misses the task creates spurious covariance. They also see that injected covariance, including anti-correlated groups, is recovered, though at reduced magnitude.

| Panel | Content |
|---|---|
| a | Learned shared variance (fraction of total) per dataset, under the Baseline mean and under the Conditional mean (paired dots across folds). Datasets 1–3 with the Conditional mean ≈ 0. Dataset 3 with the Baseline mean > 0 is the misfit-mean effect, which is labelled. |
| b | Ground truth vs learned (Conditional/Shared) same-bin unit × unit covariance for datasets 4, 5 and 6: three rows, truth \| learned, on a shared symmetric colour scale per row. Units are in the generator's order, so the dataset 6 blocks are visible. |
| c | Learned vs true for every unit pair, datasets 4–6, with r and slope (the shrinkage is stated). |
| d | Dataset 6 time structure: true vs learned bin × bin covariance, averaged over units. |
| e | Learned length-scales and loading norms per dataset (small multiples). |

**Supplementary (synthetic)**
- Training curves.
- Five-model predictions on one held-out trial.
- Independent noise per dataset.
- Correlation across trials (pooled r).
- Pairwise test matrices for every dataset and metric.

The existing notebook functions (`plot_statistics_heatmap`, `plot_training_history`, `plot_prediction`) are restyled for these, not rewritten.

### 6.3 Fig. 3: data and task (183 × ~110 mm)

| Panel | Content |
|---|---|
| a | Arena and task schematic (hand-drawn SVG). |
| b | Ex: population activity around the press. Units × time heatmap of trial-averaged, z-scored rates, sorted by peak time. |
| c | Ex: three task variables around presses. Distributions of time since last press, time until next press, and reward ratio. Probability of switching box after rewarded vs unrewarded presses. |
| d | Agg: dataset overview. Units vs trials per session (Style A dots, by monkey) with totals per monkey. |
| e | Agg: the press-aligned PSTH of all units (median and IQR across units), per monkey. |

### 6.4 Fig. 4: the task mean explains part of the activity (183 × ~150 mm)

Same layout as Fig. 5, with the comparison task mean vs PSTH:

| Panel | Content |
|---|---|
| a | Ex traces: recorded, PSTH, task mean. |
| b | Unit scatter, PSTH vs task mean, train and validation, with the diagonal histogram. |
| c | Agg: median held-out metric per session (Style A). |
| d | Agg: % of units improved per metric (Style B). |
| e | Agg: raincloud of per-unit ΔR² per monkey. |

### 6.5 Fig. 5: shared variability predicts much more (prototype figure)

This is the approved prototype: 183 × 150 mm, 3 × 3 grid, all-white panels.

| Panel | Content |
|---|---|
| a | Ex: one held-out trial, three units (top, quarter and median gain): recorded, task mean, task mean + shared. |
| b | Unit scatter, task mean vs task mean + shared, train and validation, with the top-right diagonal histogram. A second version pools all units of the group (e.g. all Tony sessions). |
| c | Ex: learned same-bin shared correlation, units clustered. |
| d | Agg: median held-out R² per session for PSTH / task mean / mean + shared, paired, with a Wilcoxon bracket. |
| e | Agg: % of units improved by shared covariance for MSE, correlation and R²; session dots plus a pooled line. |
| f | Agg: raincloud of per-unit ΔR² per monkey. |
| g | Agg: cumulative variance spectrum of the learned shared covariance, mean ± 95% CI per monkey (shaded). |
| h | Agg: latent time-scales per session (dot size = loading norm). |
| i | Agg: the session's median gain (Δr) vs number of units (Spearman; see §9.3). |

### 6.6 Fig. 6: when each variable matters around the press (183 × ~150 mm)

| Panel | Content |
|---|---|
| a | Ex: null-standardized SHAP, a units × time heatmap for each of the six task variables. Small multiples in a fixed variable order: time since last press, last choice, reward ratio, reward, time until next press, choice. Grouped under class headers (reward prediction · outcome · action planning). Movement variables are summed into one extra map. |
| b | Agg: population time course per variable (mean over units of the standardized \|SHAP\|), one small panel per variable. Each panel has a mean line per monkey with a shaded 95% CI across sessions (Style C). The press is at 0 and the −1 to +2 s selectivity window is shaded faintly. |
| c | Agg: peak time per variable, one dot per session (Style A), variables ordered by median peak. This shows the prediction → outcome → planning order. |
| d | Agg: variable × time map of the across-session mean (pooled group). |

### 6.7 Fig. 7: who encodes what (183 × ~150 mm)

| Panel | Content |
|---|---|
| a | Agg: % of units selective per variable. Style B session dots plus a pooled line, by monkey. Horizontal layout with variables grouped by class. |
| b | Agg: ranked effect sizes per variable, a thin line per session and a thick mean, with the effect = 5 threshold dashed. |
| c | Agg: session × variable matrix of % selective units. Cells that do not pass are greyed, and "n/N sessions" counts are printed per variable. |
| d | Agg: overlap of the three task classes (prediction, outcome, planning) as an UpSet-style bar plot of the seven combinations plus "none", with the mixed-selective share stated. Movement is shown separately as a bar. |
| e | Ex: unit × variable selectivity matrix (effect size, non-significant cells greyed), units sorted by class. |

### 6.8 Fig. 8 (later): cross-group covariance

This is a slot only. It is built once the multi-session group analysis exists. It will reuse the Style A/B/C conventions.

### 6.9 Extended Data

- **Per monkey:** Figs 4–7 rendered for Tony only and for Gin only, by the same functions with `group="Tony"` / `"Gin"`.
- **Per-session galleries:** one page per session for the Ex panels of Figs 4–7:
  - traces;
  - unit scatter;
  - correlation matrix;
  - SHAP maps;
  - selectivity matrix.

## 7. Software design

### 7.1 Files

- `src/plot_functions.py` gets a new section "paper figures":
  - `PAPER_STYLE` (an rcParams dict) and `set_paper_style()`;
  - the palette constants from §5;
  - `mm()`, `panel_letter()`, `outside_note()`;
  - the panel functions;
  - one `figure_N(data, group, example_session, ...)` assembly function per figure, which returns the matplotlib Figure.

  Existing functions are not changed.
- `src/paper_data.py` loads and derives everything one figure needs from the caches, per session:
  - the R²/correlation/MSE unit and trial metrics for train and validation;
  - per-unit improvement flags, using the notebook's test: paired Wilcoxon over trials, BH-FDR within session, metric direction respected;
  - the shared-covariance summaries from the `mean_cov` model state: shared fraction, spectrum, length-scales, loading norms, same-bin correlation;
  - the SHAP and selectivity arrays.

  Derived results are cached in `cache/paper-figures/<session>.pkl`. The cache is keyed by the source files' modification times, so new or rerun sessions are picked up.
- `paper-figures.ipynb` has one cell per figure and per Extended Data set. Output goes to `plot/paper/fig<N>[_<group>].{pdf,png}`.

### 7.2 Groups and sessions

- `group` selects sessions by monkey (`"Tony"`, `"Gin"`, `"all"`).
- A figure only uses sessions that have every input it needs. Figs 6–7 need the repeated-run SHAP and selectivity; Figs 4–5 need only the metrics.
- Each panel's legend reports its session count.
- Example sessions: Tony_04Mar16_block1 for Tony and pooled; Gin_30Sep15_block1 for Gin (the largest Gin session with full results). Both are overridable.

### 7.3 Statistics

- **Per-unit improvement:** paired Wilcoxon across validation trials. BH-FDR across the units of a session. "Improved" = significant and better on average. Same for train.
- **Across sessions:** Wilcoxon signed-rank on session medians.
- **CIs:** t-based 95% across sessions.
- **Pooled %:** over all units of the group.
- **Correlations:** Spearman.
- **Reporting:** every test and its n is printed on the panel or in the legend text that the code returns.

### 7.4 Schematics

Fig. 1a and Fig. 3a are drawn once as SVG (Inkscape). They are placed in the matplotlib figure from a PDF/PNG export. They depend on no data, so this does not affect reproducibility.

## 8. Left to the builder

- Exact grid ratios and figure heights within the journal limits.
- Jitter, dot-size scaling and bin widths.
- Clipping percentiles: 1st–5th, chosen so the note stays small.
- How the derived-data cache is invalidated.
- Restyling of the supplementary synthetic panels.
- Class colours for Fig. 7. These must not reuse the monkey or model hues. A proposal: movement grey, prediction blue `#0072B2`, outcome orange `#E69F00`, planning yellow `#F0E442` darkened.

## 8a. Calls made after the builder check (mine, open to veto)

1. **Fig. 7c cells.** No new per-session test is added.
   - Each cell shows the % of selective units, using the per-unit rule of §3.
   - A cell is grey when the session has no selective unit for that variable.
   - "n/N sessions" counts the sessions with at least one selective unit.
2. **Fig. 6c peak time.** For each session, the peak is the argmax, over the full −2 to +2 s window, of the session's mean standardized |SHAP| curve (the curve in Fig. 6b). The −1 to +2 s selectivity window is not used here, because it would cut off pre-press peaks.
3. **Cleaned trials for Fig. 3 and the recorded tuning map in Fig. 1c.**
   - One cell is added at the end of the data-preparation section of `mean-cov-model-real-analysis.ipynb`. It saves each session's cleaned trial table to `cache/real-analysis/<session>/trials.pkl`: task variables, position and press times.
   - That cell only writes what the notebook already computes; no analysis changes.
   - `paper_data.py` reads only caches and never repeats the cleaning.
4. **Fig. 1f.** The model SHAP is the mean over the 100 refits (R² 0.77 / 0.90). The single-run version goes to the synthetic Supplement.
5. **Synthetic R² (Figs 1d, 1e, 2).**
   - Same definition as the real-data figures: within-trial R² per unit, taken from `synth_results.pkl`.
   - If you choose correlation or MSE as the headline in question 2 below, the synthetic panels follow.
   - The per-fold CSVs (R² pooled over trials) are not used in the main figures.
6. **Fig. 5b.** The main figure shows the example session. The pooled version (all units of the group) is panel b in the Extended Data per-monkey versions of Fig. 5. The same rule applies to Fig. 4b.
7. **Covariance summaries** (spectrum, length-scales, correlation) come from fold 0, as in the notebook and the prototype.
8. **Mixed selectivity:** units with two or more of the three task classes.
9. **Schematics:** a labelled placeholder box until the SVGs exist.

## 9. Decisions on the open questions

1. **Tony_07Dec15_block1 is rerun.** 39 of its 54 units have task-mean validation R² below −1, down to −87, so the task-mean fit failed there.
   - The session stays out of every figure until its models are retrained and its task-mean R² looks like the other sessions'.
   - The figure code keeps an explicit `EXCLUDED_SESSIONS` list holding this session, and each figure prints its session count.
2. **Correlation leads.**
   - Session-level panels of the model-comparison figures plot within-trial correlation on the y-axis: Figs 4c and 5d, synthetic Fig. 1d, and Fig. 2a where it shows performance.
   - The unit scatters (Figs 4b, 5b) and the gain rainclouds (Figs 4e, 5f) use correlation too, with Δr in the diagonal histogram.
   - R² and MSE stay in the %-improved panels (Figs 1e, 4d, 5e) and in Extended Data versions of the scatter. R² is explained in the Methods.
   - The approved prototype used R²; only the metric changes, not the design.
3. **Fig. 5 panel i is replaced.** It now plots the session's median gain (Δr) against the number of units, one dot per session, with Spearman ρ.
