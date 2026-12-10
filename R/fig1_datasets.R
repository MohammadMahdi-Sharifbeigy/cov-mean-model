# Figure 1. What each synthetic dataset contains, next to the recorded data (notebook cell 157).
# a: one trial of every unit, each unit z-scored over all its trials and bins (display normalisation only). b: trial-averaged activity (_psth) of example units.
# c: tuning maps as plot_task_tuning_maps: task_tuning_map per dataset, units sorted by the recorded data, colour limit
#    and map similarity r computed by the notebook's formulas.
# Input: R/data/fig1_raster_z.csv, fig1_psth.csv, fig1_tuning.csv, fig1_tuning_meta.csv (from R/export_data.py).

source("R/theme.R")

EXAMPLE_UNITS <- c(2, 22, 24, 47)   # the notebook's UNIT_INDICES_PRED (0-based 1, 21, 23, 46)
UNIT_COLOURS <- c("#000000", "#E69F00", "#009E73", "#CC79A7")
TIME_BREAKS <- c(-2, 0, 2)

no_x <- theme(axis.text.x = element_blank(), axis.ticks.x = element_blank(), axis.title.x = element_blank())
no_strip <- theme(strip.text.x = element_blank())

# ---------------------------------------------------------------- a: single-trial raster (activity above each unit's mean)
RASTER_TRIAL <- 0                   # one of the exported trials (0-4); the same trial in every dataset
raster <- read_csv(file.path(DATA_DIR, "fig1_raster_z.csv"), show_col_types = FALSE) |>
  filter(trial == RASTER_TRIAL) |>
  mutate(dataset = step_factor_2l(dataset))
ticks <- expand.grid(dataset = levels(raster$dataset), unit = EXAMPLE_UNITS) |>
  mutate(dataset = factor(dataset, levels(raster$dataset)), unit_f = factor(unit, levels = EXAMPLE_UNITS))

pa <- ggplot(raster, aes(time, unit, fill = z)) +
  geom_raster() +
  geom_vline(xintercept = 0, linewidth = 0.2, linetype = "dashed", colour = "grey40") +
  geom_segment(data = ticks, aes(x = -2.1, xend = -1.75, y = unit, yend = unit, colour = unit_f),
               inherit.aes = FALSE, linewidth = 0.9, show.legend = FALSE) +
  facet_wrap(~dataset, nrow = 1) +
  scale_fill_gradientn("Activity above
unit mean (z)", colours = c("white", "#C6DBEF", "#4292C6", "#08306B"),
                       limits = c(0, 3), oob = squish, breaks = c(0, 1, 2, 3)) +
  scale_colour_manual(values = UNIT_COLOURS) +
  scale_x_continuous(breaks = TIME_BREAKS, expand = c(0, 0)) +
  scale_y_reverse(expand = c(0, 0)) +
  labs(y = "Unit", subtitle = "One trial, every unit: activity above the unit's mean (z-score); coloured ticks: the units in b") +
  theme_map() + no_x +
  theme(axis.text.y = element_blank())

# ---------------------------------------------------------------- b: trial-averaged activity of example units
psth <- read_csv(file.path(DATA_DIR, "fig1_psth.csv"), show_col_types = FALSE) |>
  filter(unit %in% EXAMPLE_UNITS) |>
  mutate(dataset = step_factor_2l(dataset), unit = factor(unit_label(unit), levels = unit_label(EXAMPLE_UNITS)))

pb <- ggplot(psth, aes(time, rate, colour = unit, fill = unit)) +
  geom_vline(xintercept = 0, linewidth = 0.2, linetype = "dashed", colour = "grey50") +
  geom_ribbon(aes(ymin = rate - sem, ymax = rate + sem), colour = NA, alpha = 0.2) +
  geom_line(linewidth = 0.4) +
  facet_wrap(~dataset, nrow = 1) +
  scale_colour_manual("Unit", values = UNIT_COLOURS) +
  scale_fill_manual("Unit", values = UNIT_COLOURS) +
  scale_x_continuous(breaks = TIME_BREAKS, expand = c(0, 0)) +
  labs(y = "Mean activity", subtitle = "Trial-averaged activity (shading: s.e.m. across trials)") +
  theme_pub() + no_x + no_strip +
  theme(panel.border = element_rect(fill = NA, colour = "grey60", linewidth = 0.25), axis.line = element_blank())

# ---------------------------------------------------------------- c: tuning to the task variables
meta <- read_csv(file.path(DATA_DIR, "fig1_tuning_meta.csv"), show_col_types = FALSE)
vlim <- meta |> distinct(variable, vmax)
VAR_NAMES <- c(tslp = "Time since\nlast press", rew = "Reward")
var_lab <- setNames(VAR_NAMES[vlim$variable], vlim$variable)
relabel <- function(d) mutate(d, dataset = step_factor_2l(dataset),
                              variable = factor(var_lab[variable], levels = var_lab[c("tslp", "rew")]))
tune <- read_csv(file.path(DATA_DIR, "fig1_tuning.csv"), show_col_types = FALSE) |>
  left_join(vlim, by = "variable") |>
  mutate(r_scaled = r / vmax) |>
  relabel()
similarity <- meta |> filter(dataset != "real") |> relabel()

pc <- ggplot(tune, aes(time, row, fill = r_scaled)) +
  geom_raster() +
  geom_vline(xintercept = 0, linewidth = 0.2, linetype = "dashed", colour = "grey40") +
  geom_label(data = similarity, aes(x = 2.05, y = 75.5, label = sprintf("r = %.2f", similarity)), inherit.aes = FALSE,
             hjust = 1, vjust = 1, size = 1.6, label.size = 0, label.padding = unit(0.4, "mm"),
             fill = alpha("white", 0.75)) +
  facet_grid(variable ~ dataset, switch = "y") +
  scale_fill_gradient2("Tuning r\n(one scale\nper variable)", low = DIVERGING[1], mid = DIVERGING[2],
                       high = DIVERGING[3], limits = c(-1, 1), oob = squish, na.value = "grey85",
                       breaks = c(-1, 0, 1), labels = c("−", "0", "+")) +
  scale_x_continuous(breaks = TIME_BREAKS, expand = c(0, 0)) +
  scale_y_continuous(expand = c(0, 0)) +
  labs(x = "Time from press (s)", y = "Units (sorted by tuning in the recorded data)",
       subtitle = paste0("Correlation across trials between each task variable and each unit's activity in each bin; ",
                         "r in the corner: map similarity to the recorded data")) +
  theme_map() + no_strip +
  theme(axis.text.y = element_blank(), strip.text.y.left = element_text(angle = 90))

fig <- pa / pb / pc + plot_layout(heights = c(1.2, 0.9, 1.6)) + plot_annotation(tag_levels = "a")
save_fig(fig, "fig1_datasets", height_mm = 150)
