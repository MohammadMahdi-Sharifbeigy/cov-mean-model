# Figure 2, alternative layouts to choose from (same data and tests as R/fig2_performance.R).
#   Option A: panel a as in fig2_performance; panel b as a summary table (share of units improved, median gain, stars).
#   Option B: panel a as in fig2_performance; panel b as paired lines, one per unit, without vs with the added part.
#   Option C: compact; panel a as a table of median scores, panel b as bars of the share of units that improve.
#   Option D: the original fig2_performance, saved under the option naming for side-by-side comparison.
#   Option E: panel a of option A (every unit, median and IQR) with panel b of option C (bars).

source("R/fig2_performance.R", local = TRUE)   # provides units, gain, tests and pa (and re-saves fig2_performance)

IMPROVE_COLOURS <- c(better = "#0072B2", worse = "#D55E00", same = "grey60")
ROW_LABELS <- c(`Conditional mean vs baseline mean` = "Adding task variables\nto the mean",
                `Shared covariance vs identity` = "Adding shared\ncovariance")
EXPLAIN_B <- paste0("Top row: Conditional vs Baseline mean (both with identity covariance). ",
                    "Bottom row: Shared vs Identity covariance (both with the conditional mean).")

summary_b <- gain |>
  group_by(contrast, step, step_num) |>
  summarise(median = median(delta), .groups = "drop") |>
  left_join(tests |> select(contrast, step_num, unchanged, improved, p_adj), by = c("contrast", "step_num")) |>
  mutate(stars = ifelse(unchanged, "", as.character(p_stars(p_adj))),
         row = factor(ROW_LABELS[contrast], levels = ROW_LABELS),
         step_lab = step_factor_2l(step))

# ---------------------------------------------------------------- Option A: summary table for panel b
tiles <- summary_b |>
  mutate(label = ifelse(unchanged, "no change",
                        sprintf("%s of units\nΔR² %+.3f\n%s", percent(improved, 1), median, stars)),
         fill = ifelse(unchanged, NA, improved))
pb_A <- ggplot(tiles, aes(step_lab, row, fill = fill)) +
  geom_tile(colour = "white", linewidth = 0.8) +
  geom_text(aes(label = label), size = 2, lineheight = 0.9) +
  scale_fill_gradient2("Units that\nimprove", low = IMPROVE_COLOURS[["worse"]], mid = "white",
                       high = IMPROVE_COLOURS[["better"]], midpoint = 0.5, limits = c(0, 1),
                       labels = percent, na.value = "grey92") +
  scale_y_discrete(limits = unname(rev(ROW_LABELS))) +
  labs(x = NULL, y = NULL,
       subtitle = paste0("What each part adds to held-out R²: share of units that improve, median gain, ",
                         "Wilcoxon signed-rank test (BH-corrected)")) +
  theme_map() +
  theme(panel.border = element_blank(), axis.text.y = element_text(face = "bold", hjust = 1),
        axis.text.x = element_text(size = 6))
save_fig(wrap_elements(full = pa) / pb_A + plot_layout(heights = c(1.6, 0.55)) + plot_annotation(tag_levels = "a"),
         "fig2_option_A_table", height_mm = 135)

# ---------------------------------------------------------------- Option B: paired lines for panel b
paired <- units |>
  select(step, model, unit, r2) |>
  pivot_wider(names_from = model, values_from = r2) |>
  transmute(step, unit,
            m_without = `Baseline / Identity`, m_with = `Conditional / Identity`,
            c_without = `Conditional / Identity`, c_with = `Conditional / Shared`) |>
  pivot_longer(-c(step, unit), names_to = c("part", "when"), names_sep = "_", values_to = "r2") |>
  pivot_wider(names_from = when, values_from = r2) |>
  mutate(direction = factor(ifelse(with > without, "better", ifelse(with < without, "worse", "same")),
                            levels = names(IMPROVE_COLOURS)),
         step_lab = step_factor_2l(step)) |>
  pivot_longer(c(without, with), names_to = "when", values_to = "r2") |>
  mutate(when = factor(when, c("without", "with")))

paired_row <- function(which_part, title, strips, legend = TRUE) {
  d <- filter(paired, part == which_part)
  lab <- summary_b |>
    filter(contrast == names(ROW_LABELS)[which_part == c("m", "c")]) |>
    mutate(label = ifelse(unchanged, "no change", paste0(percent(improved, 1), " better ", stars)))
  top <- d |> group_by(step_lab) |> summarise(y = max(r2) + 0.08 * diff(range(r2)))
  lab <- left_join(lab, top, by = "step_lab")
  ggplot(d, aes(when, r2)) +
    geom_line(aes(group = unit, colour = direction), linewidth = 0.25, alpha = 0.45) +
    stat_summary(aes(group = 1), fun = median, geom = "line", linewidth = 0.9) +
    stat_summary(fun = median, geom = "point", size = 1.2) +
    geom_text(data = lab, aes(x = 1.5, y = y, label = label), size = 2, vjust = 0) +
    facet_wrap(~step_lab, nrow = 1, scales = "free_y") +
    scale_colour_manual("Unit", values = IMPROVE_COLOURS, drop = FALSE) +
    scale_x_discrete(expand = expansion(add = 0.25)) +
    scale_y_continuous(expand = expansion(mult = c(0.05, 0.18))) +
    labs(x = NULL, y = "Held-out R²", subtitle = title) +
    theme_pub() +
    theme(strip.text = if (strips) element_text(face = "bold", size = 6.5) else element_blank(),
          legend.position = if (legend) "right" else "none")
}
pb_B <- paired_row("m", paste0("Adding task variables to the mean (Conditional vs Baseline mean, identity covariance)\n",
                               "One line per unit; black: median; percentage: units that improve; ",
                               "stars: Wilcoxon signed-rank test (BH-corrected)"), TRUE) /
  paired_row("c", "Adding shared covariance (Shared vs Identity, conditional mean)", FALSE, legend = FALSE)
save_fig(wrap_elements(full = pa) / wrap_elements(full = pb_B) + plot_layout(heights = c(1.6, 1.5)) + plot_annotation(tag_levels = "a"),
         "fig2_option_B_paired", height_mm = 190)

# ---------------------------------------------------------------- Option C: compact tables and bars
medians <- units |>
  group_by(step, model) |>
  summarise(r = median(r, na.rm = TRUE), r2 = median(r2, na.rm = TRUE), .groups = "drop") |>
  mutate(step_lab = step_factor_2l(step))

table_block <- function(var, title, limits, strips) {
  d <- medians |>
    group_by(step) |>
    mutate(best = .data[[var]] == max(.data[[var]])) |>
    ungroup()
  ggplot(d, aes(step_lab, model, fill = .data[[var]])) +
    geom_tile(colour = "white", linewidth = 0.6) +
    geom_text(aes(label = sprintf("%.2f", .data[[var]]), fontface = ifelse(best, "bold", "plain")), size = 2.1) +
    scale_fill_gradient(paste0("Median\n", title), low = "white", high = "#0072B2", limits = limits, oob = squish) +
    scale_y_discrete(limits = rev(MODELS)) +
    scale_x_discrete(position = "top") +
    labs(x = NULL, y = title) +
    theme_map() +
    theme(panel.border = element_blank(), axis.text.x = if (strips) element_text(size = 6, face = "bold") else element_blank(),
          axis.title.y = element_text(face = "bold"))
}
pa_C <- (table_block("r", "Correlation r", c(0, 0.6), TRUE) +
           labs(subtitle = "Median over units of the held-out score (mean over 10 folds per unit); bold: best model on each dataset")) /
  table_block("r2", "R²", c(-0.1, 0.4), FALSE)

bars <- summary_b |>
  mutate(direction = ifelse(unchanged, "same", ifelse(improved >= 0.5, "better", "worse")),
         alpha = ifelse(!unchanged & p_adj < 0.05, "significant", "not significant"),
         label = ifelse(unchanged, "no change", sprintf("%s  (median %+.3f)", stars, median)),
         step_lab = factor(step_lab, levels = rev(levels(step_lab))))
pb_C <- ggplot(bars, aes(improved, step_lab)) +
  geom_col(aes(fill = direction, alpha = alpha), width = 0.7) +
  geom_vline(xintercept = 0.5, linetype = "dashed", linewidth = 0.3, colour = "grey40") +
  geom_text(aes(x = pmax(improved, 0) + 0.02, label = label), hjust = 0, size = 2) +
  facet_wrap(~row, nrow = 1) +
  scale_fill_manual(values = IMPROVE_COLOURS, guide = "none") +
  scale_alpha_manual(values = c(significant = 1, `not significant` = 0.35), guide = "none") +
  scale_x_continuous("Units whose held-out R² improves", labels = percent, limits = c(0, 1.45),
                     breaks = c(0, 0.5, 1), expand = c(0, 0)) +
  labs(y = NULL, subtitle = paste0("Dashed: half of the units. Stars: Wilcoxon signed-rank test (BH-corrected); ",
                                   "faded bar: not significant")) +
  theme_pub() +
  theme(axis.text.y = element_text(size = 6), strip.text = element_text(face = "bold"))
save_fig(wrap_elements(full = pa_C) / pb_C + plot_layout(heights = c(1.3, 1)) + plot_annotation(tag_levels = "a"),
         "fig2_option_C_compact", height_mm = 150)

# ---------------------------------------------------------------- Option D: the original figure
save_fig(fig, "fig2_option_D_original", height_mm = 150)

# ---------------------------------------------------------------- Option E: panel a of option A, panel b of option C
save_fig(wrap_elements(full = pa) / pb_C + plot_layout(heights = c(1.6, 1)) + plot_annotation(tag_levels = "a"),
         "fig2_option_E_units_bars", height_mm = 165)
