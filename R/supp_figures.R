# Supplementary figures for the synthetic validation.
# S1 training curves, S2 single-trial predictions, S3 learned covariance parameters,
# S4 correlation across trials (the metric that sees trial-to-trial changes in level),
# S5 pairwise tests between all models, exactly as the notebook heat maps (replaces plot/summary/<step>/heatmap_*).
# Input: R/data/supp_*.csv (from R/export_data.py) and R/data/stats_*.csv (from R/export_stats.py).

source("R/theme.R")

MODEL_LINES <- c(Identity = "dashed", Shared = "solid")

# ---------------------------------------------------------------- S1: training curves
# Zero / Identity has no parameters to train and is left out.
train <- read_csv(file.path(DATA_DIR, "supp_training.csv"), show_col_types = FALSE) |>
  filter(model != "Zero / Identity") |>
  mutate(epoch = epoch + 1, step_lab = step_factor_2l(step), mean_m = mean_part(model), cov_m = cov_part(model),
         run = paste(model, fold))
stops <- train |> group_by(step_lab, model, mean_m, cov_m, fold) |>
  summarise(epoch = max(epoch), valid = last(valid), .groups = "drop")

s1 <- ggplot(train, aes(epoch, valid, colour = mean_m, linetype = cov_m, group = run)) +
  geom_line(linewidth = 0.25, alpha = 0.6) +
  geom_point(data = stops, aes(group = NULL), size = 0.5, shape = 16, show.legend = FALSE) +
  facet_wrap(~step_lab, nrow = 2, scales = "free") +
  scale_colour_manual("Mean", values = MEAN_COLOURS[-1]) +
  scale_linetype_manual("Covariance", values = MODEL_LINES) +
  labs(x = "Epoch", y = "Validation loss (Gaussian NLL per dimension)",
       subtitle = "One line per cross-validation fold; dot: epoch with the lowest validation loss, whose parameters were kept") +
  theme_pub()
save_fig(s1, "supp1_training", height_mm = 100)

# ---------------------------------------------------------------- S2: single-trial predictions
PRED_UNITS <- c(2, 22)
PRED_TRIAL <- 11
pred <- read_csv(file.path(DATA_DIR, "supp_predictions.csv"), show_col_types = FALSE) |>
  filter(trial == PRED_TRIAL, unit %in% PRED_UNITS,
         model %in% c("data", "Baseline / Identity", "Conditional / Identity", "Conditional / Shared")) |>
  mutate(step_lab = step_factor_2l(step), unit = factor(paste("Unit", unit_label(unit)), paste("Unit", unit_label(PRED_UNITS))))
obs <- filter(pred, model == "data")
fit <- filter(pred, model != "data") |> mutate(mean_m = mean_part(model), cov_m = cov_part(model))

s2 <- ggplot(fit, aes(time, value)) +
  geom_line(data = obs, colour = "grey60", linewidth = 0.5) +
  geom_point(data = obs, colour = "grey30", size = 1, stroke = 0) +
  geom_line(aes(colour = mean_m, linetype = cov_m, group = model), linewidth = 0.45) +
  facet_grid(step_lab ~ unit, scales = "free_y") +
  scale_colour_manual("Mean", values = MEAN_COLOURS[-1]) +
  scale_linetype_manual("Covariance", values = MODEL_LINES) +
  scale_x_continuous(breaks = c(-2, -1, 0, 1, 2)) +
  labs(x = "Time from press (s)", y = "Activity",
       subtitle = sprintf("Held-out trial %d of one cross-validation fold. Grey: synthetic data (dots, one per 200 ms bin, joined by straight lines).\nShared models predict each unit from the other units in the same bin",
                          PRED_TRIAL)) +
  theme_pub() +
  theme(strip.text.y = element_text(angle = 0, hjust = 0))
save_fig(s2, "supp2_predictions", height_mm = 170)

# ---------------------------------------------------------------- S3: learned covariance parameters (Conditional / Shared)
# Last fold, as cell 109: a length-scales (plot_cov_length_scales), b loadings (plot_cov_loading_matrix: latent x
# (bin, unit), colour limit = largest |loading| of each step), c noise variance (plot_cov_noise).
lat <- read_csv(file.path(DATA_DIR, "supp_cov_latents.csv"), show_col_types = FALSE) |>
  filter(step %in% c("step4", "step5", "step6")) |>
  mutate(step_lab = step_factor_2l(step))
s3a <- ggplot(lat, aes(factor(latent), length_scale)) +
  geom_col(width = 0.75, fill = "#0072B2") +
  facet_wrap(~step_lab, nrow = 1) +
  scale_x_discrete(breaks = c("1", "8", "16")) +
  labs(x = "Latent", y = "Length-scale (bins)", subtitle = "Learned GP length-scale of each of the 16 latents") +
  theme_pub()

load <- read_csv(file.path(DATA_DIR, "supp_cov_loadings.csv"), show_col_types = FALSE) |>
  filter(step %in% c("step4", "step5", "step6")) |>
  mutate(step_lab = step_factor_2l(step))
load_vmax <- max(abs(load$loading))           # one colour limit for all steps, so unused latents show as blank
s3b <- ggplot(load, aes(feature, latent, fill = loading / load_vmax)) +
  geom_raster() +
  facet_wrap(~step_lab, nrow = 1) +
  scale_fill_gradient2("Loading", low = DIVERGING[1], mid = DIVERGING[2], high = DIVERGING[3],
                       limits = c(-1, 1), breaks = c(-1, 0, 1),
                       labels = c(sprintf("−%.2g", load_vmax), "0", sprintf("%.2g", load_vmax))) +
  scale_x_continuous(expand = c(0, 0), breaks = NULL) +
  scale_y_continuous(expand = c(0, 0), breaks = c(1, 16)) +
  labs(x = "Time bin × unit", y = "Latent",
       subtitle = "Latent loadings (each latent: all units in every bin), one colour scale for all datasets") +
  theme_map()

noise <- read_csv(file.path(DATA_DIR, "supp_cov_noise.csv"), show_col_types = FALSE) |>
  filter(step %in% c("step4", "step5", "step6")) |>
  mutate(step_lab = step_factor_2l(step))
s3c <- ggplot(noise, aes(time, unit, fill = noise)) +
  geom_raster() +
  facet_wrap(~step_lab, nrow = 1) +
  scale_fill_viridis_c("Noise
variance", option = "rocket", direction = -1) +
  scale_x_continuous(breaks = c(-2, 0, 2), expand = c(0, 0)) +
  scale_y_reverse(expand = c(0, 0)) +
  labs(x = "Time from press (s)", y = "Unit",
       subtitle = "Independent noise variance per unit and bin, added to the identity term") +
  theme_map() +
  theme(axis.text.y = element_blank())
save_fig((s3a / s3b / s3c) + plot_layout(heights = c(0.8, 0.6, 1)) +
           plot_annotation(tag_levels = "a",
                           subtitle = "Learned covariance parameters of the Conditional / Shared model (one cross-validation fold)",
                           theme = theme_pub()),
         "supp3_cov_parameters", height_mm = 150)

# ---------------------------------------------------------------- S4: correlation across trials
# One value per fold (mean over units), as in the notebook's boxplot_pearson_pooled (R/data/stats_folds.csv)
pooled <- read_csv(file.path(DATA_DIR, "stats_folds.csv"), show_col_types = FALSE) |>
  transmute(step, model = factor(model_label, MODELS), r = pearson_pooled) |>
  mutate(step_lab = step_factor_2l(step), mean_m = mean_part(model), cov_m = cov_part(model))

s4 <- ggplot(pooled, aes(model, r, colour = mean_m)) +
  geom_point(position = position_jitter(width = 0.15, height = 0, seed = 1), size = 0.6, alpha = 0.5, stroke = 0) +
  stat_summary(aes(shape = cov_m), fun.data = median_iqr, fill = "white", size = 0.3, linewidth = 0.45, stroke = 0.5) +
  facet_wrap(~step_lab, nrow = 1, scales = "free_y") +
  scale_colour_manual("Mean", values = MEAN_COLOURS) +
  scale_shape_manual("Covariance", values = COV_SHAPES) +
  labs(x = NULL, y = "Correlation r across trials",
       subtitle = paste0("Each dot is one validation fold (mean over units).
Per unit, observed and predicted activity are pooled over ",
                         "all validation trials and bins, so trial-to-trial changes in level count")) +
  theme_pub() +
  theme(axis.text.x = element_blank(), axis.ticks.x = element_blank())
save_fig(s4, "supp4_correlation_across_trials", height_mm = 65)

# ---------------------------------------------------------------- S5: pairwise tests between all models
# Statistics exactly as in the notebook's plot_statistics_heatmap (computed by R/export_stats.py): every pair of models
# compared on the 10 fold means (mean over units per fold); n.d. when the difference of means is below the
# threshold (0.015 for r, 0.01 for R^2 and MSE); otherwise a Wilcoxon signed-rank test, BH-corrected within each
# panel (dataset x metric). Colour: advantage of the row model, scaled to the largest difference in that panel.
METRIC_LABELS <- c(pearson_pooled = "Correlation r\n(across trials)", r2 = "R²", mse = "MSE")

pairwise_all <- read_csv(file.path(DATA_DIR, "stats_pairwise.csv"), show_col_types = FALSE) |>
  filter(metric %in% names(METRIC_LABELS)) |>
  group_by(step, metric) |>
  mutate(scaled = { m <- max(abs(advantage)); if (m > 0) advantage / m else advantage }) |>
  ungroup() |>
  mutate(kind = ifelse(nd, "nd", ifelse(!is.na(p_adj) & p_adj < 0.05, "sig", "ns")),
         label = case_when(kind == "nd" ~ "=", kind == "ns" ~ "n.s.", TRUE ~ as.character(p_stars(p_adj))),
         fill = ifelse(kind == "nd", NA, scaled),
         metric = factor(METRIC_LABELS[metric], levels = METRIC_LABELS),
         step_lab = step_factor_2l(step))
write_csv(pairwise_all |> select(step, metric, row, col, delta, advantage, nd, p_raw, p_adj),
          file.path(FIG_DIR, "supp5_pairwise_tests.csv"))

# Lower triangle for a given model order (each pair once; the upper triangle would repeat it with the opposite sign)
lower_triangle <- function(order) {
  pairwise_all |>
    filter(match(row, order) > match(col, order)) |>
    mutate(row = factor(row, levels = order), col = factor(col, levels = order))
}

S5_SUBTITLE <- paste0("Every pair of models, compared on the 10 cross-validation fold means. ",
                      "=: difference below 0.015 for r or 0.01 for R² and MSE, not tested.
",
                      "Stars: Wilcoxon signed-rank test, Benjamini–Hochberg corrected within each panel (* < 0.05, ** < 0.01, ",
                      "*** < 0.001); n.s.: not significant. Colour scaled to the largest difference in each panel")

s5_plot <- function(d, y_limits, x_limits, extra = NULL, text_size = 1.5) {
  ggplot(d, aes(col, row)) +
    extra +
    geom_tile(aes(fill = fill), colour = "white", linewidth = 0.3) +
    geom_text(aes(label = label, colour = kind), size = text_size, vjust = 0.6, show.legend = FALSE) +
    facet_grid(metric ~ step_lab, switch = "y") +
    scale_fill_gradient2("Advantage of the row model (scaled per panel)", low = DIVERGING[1], mid = DIVERGING[2],
                         high = DIVERGING[3], limits = c(-1, 1), breaks = c(-1, 0, 1), na.value = "white",
                         labels = c("column model better", "0", "row model better")) +
    scale_colour_manual(values = c(sig = "black", ns = "grey30", nd = "grey35")) +
    scale_y_discrete(limits = y_limits) +
    scale_x_discrete(limits = x_limits) +
    coord_fixed() +
    labs(x = NULL, y = NULL, subtitle = S5_SUBTITLE) +
    guides(fill = guide_colourbar(title.position = "top", barwidth = unit(45, "mm"), barheight = unit(2.5, "mm"))) +
    theme_map() +
    theme(panel.border = element_blank(), axis.text = element_text(size = 5),
          axis.text.x = element_text(angle = 90, vjust = 0.5, hjust = 1),
          strip.text.y.left = element_text(angle = 90), legend.position = "bottom",
          plot.subtitle = element_text(size = 5.5))
}

# Triangle version (figure model order, empty first row and last column dropped)
save_fig(s5_plot(lower_triangle(MODELS), rev(MODELS[-1]), MODELS[-5]), "supp5_pairwise_tests", height_mm = 135)

# Full 5 x 5 versions: lower triangle with a grey diagonal (a model against itself), one per model order
full_version <- function(order, name) {
  diag_cells <- tidyr::expand_grid(distinct(pairwise_all, metric, step_lab), m = factor(order, levels = order)) |>
    mutate(row = m, col = m)
  save_fig(s5_plot(lower_triangle(order), rev(order), order,
                   extra = geom_tile(data = diag_cells, fill = "grey85", colour = "white", linewidth = 0.3)),
           name, height_mm = 145)
}
full_version(MODELS, "supp5_pairwise_tests_full")
full_version(c("Zero / Identity", "Baseline / Identity", "Conditional / Identity", "Baseline / Shared",
               "Conditional / Shared"), "supp5_pairwise_tests_order_identity_first")
full_version(c("Zero / Identity", "Baseline / Identity", "Conditional / Identity", "Conditional / Shared",
               "Baseline / Shared"), "supp5_pairwise_tests_order_notebook")
