# Shared style, labels and helpers for the synthetic-validation figures.
# Every figure script sources this file. Run the scripts from the project root:
#   Rscript R/make_figures.R

suppressPackageStartupMessages({
  library(ggplot2)
  library(patchwork)
  library(dplyr)
  library(tidyr)
  library(readr)
  library(scales)
})

if (!dir.exists("metrics_csv/synthetic")) stop("Run from the project root: Rscript R/make_figures.R")
DATA_DIR <- "R/data"
FIG_DIR <- "R/figures"
dir.create(FIG_DIR, showWarnings = FALSE, recursive = TRUE)

# Datasets, named by what they test (not by step number alone)
STEP_LABELS <- c(
  real  = "Recorded data",
  step1 = "1  Constant rate",
  step2 = "2  Time-varying rate",
  step3 = "3  Known tuning",
  step4 = "4  Hidden driver + gain",
  step5 = "5  Realistic covariance",
  step6 = "6  Designed covariance"
)
step_factor <- function(x) factor(STEP_LABELS[x], levels = STEP_LABELS)
# Two-line version for narrow facet strips and axes
STEP_LABELS_2L <- c(
  real  = "Recorded\ndata",
  step1 = "1 Constant\nrate",
  step2 = "2 Time-varying\nrate",
  step3 = "3 Known\ntuning",
  step4 = "4 Hidden driver\n+ gain",
  step5 = "5 Realistic\ncovariance",
  step6 = "6 Designed\ncovariance"
)
step_factor_2l <- function(x) factor(STEP_LABELS_2L[x], levels = STEP_LABELS_2L)

# Models: colour = mean model, filled vs open = shared vs identity covariance
MODELS <- c("Zero / Identity", "Baseline / Identity", "Baseline / Shared",
            "Conditional / Identity", "Conditional / Shared")
MEAN_COLOURS <- c(Zero = "#8C8C8C", Baseline = "#D55E00", Conditional = "#0072B2")
COV_SHAPES <- c(Identity = 21, Shared = 19)
mean_part <- function(m) factor(sub(" / .*", "", m), levels = names(MEAN_COLOURS))
cov_part <- function(m) factor(sub(".* / ", "", m), levels = names(COV_SHAPES))

DIVERGING <- c("#2166AC", "#F7F7F7", "#B2182B")

theme_pub <- function(base = 7) {
  theme_classic(base_size = base, base_family = "sans") +
    theme(
      axis.line = element_line(linewidth = 0.25),
      axis.ticks = element_line(linewidth = 0.25),
      axis.text = element_text(colour = "grey20"),
      strip.background = element_blank(),
      strip.text = element_text(face = "bold", size = base),
      strip.placement = "outside",
      strip.clip = "off",
      panel.spacing = unit(1.6, "mm"),
      legend.key.size = unit(3, "mm"),
      legend.title = element_text(size = base, face = "bold"),
      legend.text = element_text(size = base - 0.5),
      plot.tag = element_text(face = "bold", size = base + 3),
      plot.title = element_text(face = "bold", size = base + 0.5),
      plot.subtitle = element_text(size = base - 0.5, colour = "grey30")
    )
}

# Heat maps: no axis lines, square cells
theme_map <- function(base = 7) {
  theme_pub(base) +
    theme(axis.line = element_blank(), axis.ticks = element_blank(),
          panel.border = element_rect(fill = NA, colour = "grey60", linewidth = 0.25))
}

# Held-out metrics per step, model and unit: mean over the 10 validation folds (`others` conditioning)
read_unit_metrics <- function() {
  files <- list.files("metrics_csv/synthetic", pattern = "^fold_\\d+_metrics_others\\.csv$",
                      recursive = TRUE, full.names = TRUE)
  bind_rows(lapply(files, function(f) {
    p <- strsplit(f, "/")[[1]]
    n <- length(p)
    read_csv(f, show_col_types = FALSE) |>
      mutate(step = p[n - 2], model = gsub("_-_", " / ", p[n - 1]),
             fold = as.integer(sub("^fold_(\\d+)_.*", "\\1", p[n])))
  })) |>
    group_by(step, model, unit) |>
    summarise(r = mean(corr_valid, na.rm = TRUE), r2 = mean(r2_valid, na.rm = TRUE),
              mse = mean(mse_valid, na.rm = TRUE), .groups = "drop") |>
    mutate(model = factor(model, levels = MODELS))
}

# The notebook names units by their recorded number (unit_names), not by position
unit_label <- function(pos) {
  names <- read_csv(file.path(DATA_DIR, "unit_names.csv"), show_col_types = FALSE)
  as.character(names$unit_name[match(pos, names$unit)])
}

median_iqr <- function(y) {
  data.frame(y = median(y, na.rm = TRUE),
             ymin = quantile(y, 0.25, na.rm = TRUE),
             ymax = quantile(y, 0.75, na.rm = TRUE))
}

p_stars <- function(p) cut(p, c(-Inf, 0.001, 0.01, 0.05, Inf), c("***", "**", "*", "n.s."))

save_fig <- function(plot, name, width_mm = 180, height_mm = 120) {
  ggsave(file.path(FIG_DIR, paste0(name, ".pdf")), plot, width = width_mm, height = height_mm,
         units = "mm", device = cairo_pdf)
  ggsave(file.path(FIG_DIR, paste0(name, ".png")), plot, width = width_mm, height = height_mm,
         units = "mm", dpi = 300, bg = "white")
  message("saved ", file.path(FIG_DIR, name), " (.pdf, .png)")
}
