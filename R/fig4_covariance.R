# Figure 4. Recovery of the injected shared covariance (datasets 4, 5 and 6), as the notebook's covariance diagnostics
# (cell 109): "covariance-matrix-by-unit-gt" (np.cov of the injected noise) and "covariance-matrix-by-unit" of the
# Conditional / Shared model (get_covariance_matrix, last fold), each collapsed with bin_averaged_unit_covariance.
# a: each matrix coloured as plot_covariance_matrix_by_unit (linear, limit = its largest |off-diagonal| value, printed);
#    the diagonal (variances) is grey. b: learned against ground truth for every pair of units.
# Nothing is recomputed in R.
# Input: R/data/fig4_covariance.csv (from R/export_data.py).

source("R/theme.R")

SOURCES <- c("Ground truth", "Conditional / Shared")
SOURCE_LABELS <- c("Ground truth\n(injected noise)", "Learned\n(Conditional / Shared)")
cov <- read_csv(file.path(DATA_DIR, "fig4_covariance.csv"), show_col_types = FALSE) |>
  filter(source %in% SOURCES) |>
  mutate(step_lab = step_factor_2l(dataset))

# ---------------------------------------------------------------- a: matrices
mats <- cov |>
  mutate(v = ifelse(i == j, NA, cov / vmax),
         source = factor(SOURCE_LABELS[match(source, SOURCES)], levels = SOURCE_LABELS))
limits <- mats |> distinct(step_lab, source, vmax) |> mutate(label = sprintf("±%.3g", vmax))

pa <- ggplot(mats, aes(j, i, fill = v)) +
  geom_raster() +
  geom_label(data = limits, aes(x = 76, y = 1, label = label), inherit.aes = FALSE, hjust = 1, vjust = 1,
             size = 1.7, label.size = 0, label.padding = unit(0.5, "mm"), fill = alpha("white", 0.85)) +
  facet_grid(source ~ step_lab, switch = "y") +
  scale_fill_gradient2("Covariance\n(± limit in panel)", low = DIVERGING[1], mid = DIVERGING[2],
                       high = DIVERGING[3], limits = c(-1, 1), oob = squish, na.value = "grey80",
                       breaks = c(-1, 0, 1), labels = c("−", "0", "+")) +
  scale_x_continuous(expand = c(0, 0)) +
  scale_y_reverse(expand = c(0, 0)) +
  coord_fixed() +
  labs(x = "Unit", y = NULL,
       subtitle = paste0("Same-bin covariance between units, averaged over bins (one cross-validation fold). Ground truth: covariance of ",
                         "the injected noise\n(dataset 4: the latent log-gain; 5 and 6: the added noise). ",
                         "Each matrix is scaled to its largest off-diagonal value; diagonal in grey")) +
  theme_map() +
  theme(axis.text = element_blank(), strip.text.y.left = element_text(angle = 90),
        strip.placement = "outside", panel.border = element_rect(fill = NA, colour = "grey60", linewidth = 0.25),
        plot.subtitle = element_text(size = 5.5))

# ---------------------------------------------------------------- b: learned vs ground truth, every pair of units
pairs <- inner_join(cov |> filter(source == "Ground truth", i < j) |> select(step_lab, i, j, true = cov),
                    cov |> filter(source == "Conditional / Shared", i < j) |> select(step_lab, i, j, learned = cov),
                    by = c("step_lab", "i", "j"))

pb <- ggplot(pairs, aes(true, learned)) +
  geom_hline(yintercept = 0, linewidth = 0.2, colour = "grey60") +
  geom_vline(xintercept = 0, linewidth = 0.2, colour = "grey60") +
  geom_point(size = 0.4, alpha = 0.3, stroke = 0, colour = "#0072B2") +
  facet_wrap(~step_lab, nrow = 1, scales = "free") +
  labs(x = "Ground-truth covariance (injected noise)", y = "Learned covariance",
       subtitle = "Every pair of units (off-diagonal entries of the matrices in a; the two are on different scales)") +
  theme_pub()

fig <- pa / pb + plot_layout(heights = c(1.45, 1)) + plot_annotation(tag_levels = "a")
save_fig(fig, "fig4_covariance", width_mm = 150, height_mm = 150)
