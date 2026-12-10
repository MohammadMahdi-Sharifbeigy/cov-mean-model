# Build all synthetic-validation figures. Run from the project root:
#   env/Scripts/python.exe R/export_data.py      (once, or after re-running the notebook)
#   env/Scripts/python.exe R/export_stats.py     (statistics for Figure 2 and supp. 5, exactly as in the notebook)
#   Rscript R/make_figures.R
# Figures are written to R/figures/ as PDF and 300 dpi PNG.

for (f in c("R/fig1_datasets.R", "R/fig2_performance.R", "R/fig3_attribution.R", "R/fig4_covariance.R",
            "R/supp_figures.R")) {
  message("== ", f)
  source(f, local = new.env())
}
