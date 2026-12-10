# Figure 2. Held-out performance of the five models across the six synthetic datasets.
# a: correlation r (within trial) and MSE, one value per validation fold (mean over units), as in the notebook boxplots.
# b: share of units whose prediction improves significantly, for the comparisons of the notebook's COMPARISON_CONFIG
#    only, computed as in plot_model_metric_improvement (per unit: Wilcoxon over all validation trials of all folds;
#    BH correction across units).
# Input: R/data/stats_folds.csv, stats_improvement.csv (from R/export_stats.py).

source("R/theme.R")

# ---------------------------------------------------------------- a: fold-level r and MSE for every model
METRICS <- c(r2 = "R²", mse = "MSE")
folds <- read_csv(file.path(DATA_DIR, "stats_folds.csv"), show_col_types = FALSE) |>
  mutate(model = factor(model_label, levels = MODELS), step_lab = step_factor_2l(step),
         mean_m = mean_part(model), cov_m = cov_part(model))

metric_row <- function(var, ylab, strips) {
  ggplot(folds, aes(model, .data[[var]], colour = mean_m)) +
    geom_point(position = position_jitter(width = 0.15, height = 0, seed = 1), size = 0.6, alpha = 0.5, stroke = 0) +
    stat_summary(aes(shape = cov_m), fun.data = median_iqr, fill = "white",
                 size = 0.3, linewidth = 0.45, stroke = 0.5) +
    facet_wrap(~step_lab, nrow = 1, scales = "free_y") +
    scale_colour_manual("Mean", values = MEAN_COLOURS) +
    scale_shape_manual("Covariance", values = COV_SHAPES) +
    labs(x = NULL, y = ylab) +
    theme_pub() +
    theme(axis.text.x = element_blank(), axis.ticks.x = element_blank(),
          strip.text = if (strips) element_text(face = "bold", size = 6.5) else element_blank())
}
pa <- (metric_row("r2", "R²", TRUE) +
         labs(subtitle = "Each dot is one validation fold (mean over units); symbol and bar: median and interquartile range of the 10 folds")) /
  metric_row("mse", "MSE", FALSE) +
  plot_layout(guides = "collect")

# ---------------------------------------------------------------- b: share of units significantly improved
# get_proportions of plot_model_metric_improvement: units with a significant (BH-corrected) improvement; the rest is
# split by the same test and "better" flag into significantly worse and not significant
OUTCOME_COLOURS <- c(`Significant improvement` = "#0072B2", `Not significant` = "grey85",
                     `Significantly worse` = "#D55E00")

imp <- read_csv(file.path(DATA_DIR, "stats_improvement.csv"), show_col_types = FALSE) |>
  mutate(comparison = paste0(model, "  vs  ", reference),
         step_lab = step_factor(step),
         metric = factor(c(mse = "MSE", r2 = "R²")[metric], levels = c("R²", "MSE"))) |>
  filter(!is.na(metric))
imp <- imp |>
  arrange(step, comparison) |>
  mutate(comparison = factor(comparison, levels = rev(unique(comparison))))
bars <- imp |>
  pivot_longer(c(significant, not_significant, significantly_worse), names_to = "outcome", values_to = "share") |>
  mutate(outcome = factor(c(significant = "Significant improvement", not_significant = "Not significant",
                            significantly_worse = "Significantly worse")[outcome],
                          levels = names(OUTCOME_COLOURS)))

pb <- ggplot(bars, aes(share, comparison, fill = outcome)) +
  geom_col(width = 0.72, position = position_stack(reverse = TRUE)) +
  geom_text(data = imp, aes(x = 0.01, y = comparison, label = sprintf("%.2f", significant)),
            inherit.aes = FALSE, hjust = 0, size = 1.9,
            colour = ifelse(imp$significant > 0.08, "white", "grey20"), fontface = "bold") +
  facet_grid(step_lab ~ metric, scales = "free_y", space = "free_y", switch = "y") +
  scale_fill_manual(NULL, values = OUTCOME_COLOURS) +
  scale_x_continuous("Proportion of units", breaks = c(0, 0.5, 1), expand = c(0, 0)) +
  labs(y = NULL, subtitle = paste0("First model vs second, for each unit: Wilcoxon signed-rank test over all held-out trials,\n",
                                   "Benjamini–Hochberg corrected across units. ",
                                   "Number: proportion of units with a significant improvement")) +
  theme_pub() +
  theme(strip.text.y.left = element_text(angle = 0, hjust = 1, size = 5.5), strip.placement = "outside",
        axis.text.y = element_text(size = 5.5), legend.position = "bottom", panel.spacing.y = unit(0.8, "mm"),
        panel.spacing.x = unit(5, "mm"),
        axis.line.y = element_blank(), axis.ticks.y = element_blank(), plot.title.position = "plot")

fig <- wrap_elements(full = pa) / pb + plot_layout(heights = c(1.5, 1.3)) + plot_annotation(tag_levels = "a")
save_fig(fig, "fig2_performance", height_mm = 175)

write_csv(imp |> select(step, model, reference, metric, significant, not_significant, significantly_worse),
          file.path(FIG_DIR, "fig2_improvement.csv"))
