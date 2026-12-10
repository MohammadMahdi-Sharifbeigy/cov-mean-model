# Figure 3. Recovery of the known task effects by the attributions of the fitted mean (dataset 3, known tuning).
# The generator is a known GLM, so its exact Shapley attributions are compared with the model's
# (fold 0 validation trials; model = mean over the refits, single run given for reference).
# Replaces the ground-truth, predicted, standardized-null and per-unit attribution plots, and the table in the slides.
# Numbers: shap_recovery_table of the notebook (cells 141, 153), nothing recomputed in R.
# Input: R/data/fig3_cells.csv, fig3_pooled.csv, fig3_summary.csv (from R/export_data.py).

source("R/theme.R")

VAR_LABELS <- c(tslp = "Time since last press", rew = "Reward")
cells <- read_csv(file.path(DATA_DIR, "fig3_cells.csv"), show_col_types = FALSE) |>
  mutate(variable = factor(VAR_LABELS[variable], levels = VAR_LABELS))
pooled <- read_csv(file.path(DATA_DIR, "fig3_pooled.csv"), show_col_types = FALSE) |>
  mutate(variable = factor(VAR_LABELS[variable], levels = VAR_LABELS))
# shap_recovery_table of notebook cell 141 (single run) and cell 153 (mean over the refits), in long form
summ <- read_csv(file.path(DATA_DIR, "fig3_summary.csv"), show_col_types = FALSE) |>
  mutate(variable = factor(VAR_LABELS[variable], levels = VAR_LABELS))
stat <- function(st, mod) summ |> filter(statistic == st, model == mod) |> select(variable, value)

# ---------------------------------------------------------------- a: model vs exact attribution, every trial, unit and bin
lab_a <- stat("R2 (pooled)", "ensemble") |> rename(r2e = value) |>
  left_join(stat("R2 (pooled)", "single run") |> rename(r2s = value), by = "variable") |>
  left_join(stat("slope (model on true)", "ensemble") |> rename(se = value), by = "variable") |>
  left_join(stat("slope (model on true)", "single run") |> rename(ss = value), by = "variable") |>
  mutate(label = sprintf("R² %.2f (%.2f)
slope %.2f (%.2f)", r2e, r2s, se, ss))
lims <- range(c(pooled$true, pooled$model))

pa <- ggplot(pooled, aes(true, model)) +
  geom_bin_2d(bins = 70) +
  geom_abline(slope = 1, intercept = 0, linewidth = 0.3, linetype = "dashed") +
  geom_text(data = lab_a, aes(x = lims[2], y = lims[1], label = label), hjust = 1, vjust = 0,
            size = 1.9, lineheight = 0.9) +
  facet_wrap(~variable, nrow = 1) +
  scale_fill_viridis_c("Count", option = "mako", direction = -1, trans = "log10") +
  coord_fixed(xlim = lims, ylim = lims) +
  labs(x = "Exact attribution of the generator", y = "Model attribution",
       subtitle = "All validation trials × units × bins; dashed: identity.
Model: mean over 100 refits (single run in brackets)") +
  theme_pub()

# ---------------------------------------------------------------- c: maps of effect size, generator vs model
# mean |SHAP| maps as "ground-truth-effect" and "predicted-mean-abs-shap" (cell 153); generator and model share one
# colour scale (the generator's largest value) so they can be compared directly
maps <- cells |>
  group_by(variable) |>
  mutate(rank = dense_rank(-ave(true_mean_abs, unit)),          # units ordered by their true effect
         scale = max(true_mean_abs)) |>
  ungroup() |>
  pivot_longer(c(true_mean_abs, model_mean_abs), names_to = "source", values_to = "v") |>
  mutate(v = v / scale,
         source = factor(source, c("true_mean_abs", "model_mean_abs"), c("Generator (exact)", "Model")))
pattern <- stat("pattern r (mean |SHAP| maps)", "ensemble") |>
  transmute(variable, source = factor("Model", levels = levels(maps$source)), label = sprintf("pattern r = %.2f", value))

pb <- ggplot(maps, aes(time, rank, fill = v)) +
  geom_raster() +
  geom_text(data = pattern, aes(x = -1.95, y = 75.5, label = label), inherit.aes = FALSE, hjust = 0, vjust = 0,
            size = 1.9) +
  facet_grid(source ~ variable) +
  scale_fill_gradient("Mean |attribution|
(scaled to the
generator's max)", low = "white", high = "#B2182B",
                      limits = c(0, 1), oob = squish, breaks = c(0, 0.5, 1)) +
  scale_x_continuous(breaks = c(-2, 0, 2), expand = c(0, 0)) +
  scale_y_reverse(expand = c(0, 0)) +
  labs(x = "Time from press (s)", y = "Units (by true effect)",
       subtitle = "Effect size per unit and bin") +
  theme_map() +
  theme(axis.text.y = element_blank())

# ---------------------------------------------------------------- b: direction of the effect vs its size
signs <- summ |>
  filter(model == "ensemble", startsWith(statistic, "sign correct (effect quintile")) |>
  mutate(quintile = as.integer(sub(".*quintile ([0-9]).*", "\\1", statistic)))
weighted <- stat("sign correct (variance-weighted)", "ensemble") |>
  mutate(label = sprintf("%s: %.0f%%", variable, 100 * value))

pc <- ggplot(signs, aes(quintile, value, colour = variable)) +
  geom_hline(yintercept = 0.5, linewidth = 0.25, linetype = "dashed", colour = "grey50") +
  geom_line(linewidth = 0.5) +
  geom_point(size = 0.9) +
  annotate("text", x = 5, y = 0.52, label = "chance", hjust = 1, vjust = 0, size = 1.9, colour = "grey40") +
  annotate("text", x = 1, y = 1.04, hjust = 0, vjust = 1, size = 1.9, lineheight = 0.9,
           label = paste0("Weighted by effect variance:
", paste(weighted$label, collapse = "
"))) +
  scale_colour_manual(NULL, values = c("#0072B2", "#D55E00")) +
  scale_x_continuous(breaks = 1:5, labels = c("1
smallest", "2", "3", "4", "5
largest")) +
  scale_y_continuous(labels = percent, limits = c(0.4, 1.05)) +
  labs(x = "True effect size (quintile of unit-bin cells)", y = "Direction correct",
       subtitle = "Share of unit-bin cells where model and generator move together") +
  theme_pub() +
  theme(legend.position = "inside", legend.position.inside = c(0.78, 0.08),
        legend.background = element_blank())

fig <- (pa | pc) / pb + plot_layout(heights = c(1, 1.15)) + plot_annotation(tag_levels = "a")
save_fig(fig, "fig3_attribution", height_mm = 150)
