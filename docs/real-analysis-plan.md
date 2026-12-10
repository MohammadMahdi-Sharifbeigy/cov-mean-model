# Real-analysis plan (all sessions)

Notebook: `mean-cov-model-real-analysis.ipynb` (copy of `mean-cov-model.ipynb` without the synthetic and positive-control
sections and without the `past_and_others` section). The original cells are kept and wrapped in loops over the sessions; each plot kind
is its own explicit call. New training helpers are in `src/helper_functions.py` (`load_sessions_data`, `compute_fold_metrics`,
fold checkpoint and fingerprint helpers, streaming SHAP accumulators, `find_knee`) and new plots in `src/plot_functions.py`
(`plot_shap_sessions`, `plot_shap_sessions_composite`, `plot_variable_selectivity_ranked`, `plot_variable_selectivity_effects`).
`mean-cov-model.ipynb` is not changed. Branch: `real-analysis`.

## Decisions (user)
- Sessions: the 19 Tony sessions in `data.mat` now. After `filter_data.m` is rerun with the Gin sessions, `data.mat` simply
  holds more sessions; nothing in the code is tied to 19. Sessions are identified by their number (`data['session_names']`).
- Variant `others` for every mean-cov prediction (`mean` only for baseline and mean models).
- 5-fold cross-validation for the three main models; every unit is aggregated from its folds.
- Selectivity window stays -1 to +2 s. Class selectivity is not run now; the analysis stops at the last cell of the
  Functional Selectivity section.
- Cross-Group Covariance cells are kept untouched (single-session variables; not part of this run).

## Data files
`filter_data.m` now reads `sessions/sessions.mat` and `sessions/toShare/data/binned/` and writes `data_tony.mat` (19 sessions,
identical to the previous `data.mat`) and `data_gin.mat` (14 sessions). The notebook loads both (`Conf.paths.data`); a missing
file is skipped. Sessions with fewer than `MIN_TRIALS` (100) valid trials are left out (Gin sessions 20 and 36 keep 22 and 74
trials: position tracking missing in about 100 trials each).

## My calls (change on request)
- 5-fold covers training, metrics and all comparison plots. SHAP, shuffle/permutation runs and selectivity use fold 0
  (one fixed split): 5-fold would multiply 200 trainings per session by 5.
- Best checkpoint (lowest validation loss) is restored after training, as in the synthetic section.
- Covariance-parameter plots (loadings, noise, length scales, covariance matrices) use fold 0, before and after training.
- Example unit/trial for single-unit plots: unit `min(21, n_units - 1)`, first validation trial of fold 0.
- Sessions are named by label (`Tony_04Mar16_block1`); labels come from `SESSION_LABELS` in the config cell.

## Output layout (`<root>` = `real-analysis`)
- `plot/<root>/<session>/...` per-session plots; `plot/<root>/all-sessions/...` pooled plots.
- `cache/<root>/<session>/...` per-session caches (same variable names as before, one pickle per fold and model).
- `checkpoints/<root>/<session>/<model>/fold_<k>/` checkpoints (existing best checkpoint + cache = skipped on rerun).

## Steps
1. **Config.** `Conf.sessions` (None = all in data.mat), `Conf.n_folds = 5`, `SESSION_LABELS`, `CLEANING` (decisions),
   `SELECTIVITY_THRESHOLDS` (per session).
2. **Preprocessing, stage A** (per session, no removal): every unit (`plot_unit_spikes`) and `plot_spike_summary` before any cleaning
   into `plot/real-analysis/<session>/spikes/before/` (default thresholds 0.02 only draw the lines). Task-defined trial validity (finite
   data, non-zero position, `tunp`/`tslp` between 2 and 60 s) is applied as in the existing notebook, and the trial losses are printed.
3. **Preprocessing, stage B**: in the next cell you set `CLEANING[number]` per session: units and trials to remove, `unit_threshold` and
   `trial_threshold` (`None` = no automatic removal), or `"auto"` (default thresholds) or `"skip"`. The notebook then plots the summary with
   those thresholds (`spikes/after/spike-summary-selection.png`), removes, and plots `spike-summary-after.png`; `tunp`/`tslp` are
   log-transformed. A session without a decision stops with a message.
4. **Training** (three cells: baseline, mean, mean-cov; each loops sessions x folds): checkpoints per session, fold metrics
   (train and validation, per unit and trial), history, state dicts cached. Mean-cov loads the same fold's mean weights, frozen.
5. **Results per session** (all existing plots): training history, predictions, `metrics.png` per model, comparison scatter
   plots, improvement plots, covariance parameters.
6. **Results pooled**: `metrics.png` per model with the units of all sessions (box plots, train and validation, 3 metrics);
   comparison plots with all units of all sessions (each unit = mean over its folds).
7. **SHAP**: single-run per session; repeated shuffle/permutation runs per session with streaming sums (no giant arrays),
   resumable every 5 runs. Maps per session (null-standardized mean |SHAP| and Pearson); pooled time courses: mean over units
   per session, then mean over sessions with a 95% interval across sessions (t-based) for |SHAP| and for the signed and
   absolute Pearson correlation. Unit-level maps are not pooled.
8. **Functional selectivity** (window -1 to +2 s unchanged): per session, first the permutation vs shuffle-null histograms
   of unit-level selectivity (representative unit) and the effect-size histograms with the current threshold, to choose
   `alpha` and the minimum effect per session; then significance with the chosen thresholds, the existing plots per session,
   the ranked-selectivity curve per session and pooled (all units of all sessions), each with the knee of the U shape.
9. **Knee**: two straight lines fitted to the ranked curve (break point chosen by least squares, right slope larger than left);
   the intersection marks the first unit of the U shape. The knee rank and effect size go to a table; the minimum effect can be
   taken from the knee with `"min_effect": "knee"`.

## Runtime (to check before the full run)
Per session: 3 models x 5 folds of training, then 100 shuffle + 100 permutation trainings with SHAP. Time the smallest
session first; everything is resumable.
