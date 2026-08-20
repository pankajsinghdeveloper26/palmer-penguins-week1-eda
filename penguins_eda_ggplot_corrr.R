########################################################################
# PROJECT:  Palmer Penguins — Exploratory Data Analysis (Step 2)
# PURPOSE:  Using the CLEANED data produced by Step 1
#           (penguins_preprocessing_pipeline.R), generate:
#             - a summary statistics table (mean, median, SD, skewness)
#             - histograms of numeric distributions
#             - boxplots for category comparisons
#             - a correlation heatmap (via corrr)
#
# NOTE ON WHICH DATA TO USE: EDA is run on train_winsorized — i.e. the
# imputed + outlier-treated data BEFORE min-max scaling/dummy encoding.
# Scaled [0,1] values and dummy columns are excellent for modeling but
# uninterpretable in a report (a "mean" of 0.43 means nothing to a
# reader; a mean of 43.92mm does). Rationale: EDA is for human
# interpretation, so it should stay in the original, meaningful units.
########################################################################

# ------------------------------------------------------------------
# 0. LIBRARIES
# ------------------------------------------------------------------
library(tidyverse)      # dplyr, ggplot2, tidyr
library(corrr)          # tidy correlation matrices + heatmap-ready output
library(palmerpenguins)
library(janitor)

# ------------------------------------------------------------------
# 1. LOAD THE CLEANED DATA FROM STEP 1
# ------------------------------------------------------------------
# Rationale: this script is meant to run AFTER penguins_preprocessing_pipeline.R.
# If train_winsorized already exists in your session (because you just
# ran Step 1), this block is skipped and that object is reused as-is.
# If not, we regenerate it here using the identical median-impute +
# IQR-winsorize logic, so this script can also run standalone.
if (!exists("train_winsorized")) {

  raw_data <- palmerpenguins::penguins %>% janitor::clean_names()

  numeric_cols <- raw_data %>% select(where(is.numeric)) %>% colnames()

  # Median-impute numeric columns (same rationale as Step 1: robust to
  # skew/outliers, since imputation happens before outlier treatment).
  data_imputed <- raw_data %>%
    mutate(across(all_of(numeric_cols), ~ replace_na(., median(., na.rm = TRUE)))) %>%
    mutate(sex = replace_na(sex, names(which.max(table(sex)))))  # mode-impute sex

  # IQR winsorization bounds learned on the full cleaned set here (for
  # a standalone EDA run; Step 1's real pipeline learns these on the
  # train split only — see penguins_preprocessing_pipeline.R).
  winsorize_iqr <- function(x) {
    q1 <- quantile(x, 0.25, na.rm = TRUE)
    q3 <- quantile(x, 0.75, na.rm = TRUE)
    iqr <- q3 - q1
    pmin(pmax(x, q1 - 1.5 * iqr), q3 + 1.5 * iqr)
  }

  train_winsorized <- data_imputed %>%
    mutate(across(all_of(numeric_cols), winsorize_iqr))
}

numeric_cols <- train_winsorized %>% select(where(is.numeric)) %>% colnames()

# ------------------------------------------------------------------
# 2. SUMMARY STATISTICS TABLE (mean, median, SD, skewness)
# ------------------------------------------------------------------
# Rationale: mean/median together flag skew direction at a glance (if
# mean > median, the distribution has a right/positive tail, and vice
# versa); SD quantifies spread in the variable's native units; and an
# explicit skewness coefficient adds a precise magnitude rather than
# just a direction. We compute the classic (Fisher-Pearson) moment
# coefficient of skewness manually below to avoid adding a dependency
# (e.g. {moments} or {e1071}) just for one formula.

skewness <- function(x) {
  x <- x[!is.na(x)]
  n <- length(x)
  m <- mean(x)
  s <- sd(x)
  (sum((x - m)^3) / n) / (s^3)   # moment (type-1) skewness coefficient
}

summary_stats <- train_winsorized %>%
  summarise(across(
    all_of(numeric_cols),
    list(
      mean     = ~ round(mean(.x, na.rm = TRUE), 2),
      median   = ~ round(median(.x, na.rm = TRUE), 2),
      sd       = ~ round(sd(.x, na.rm = TRUE), 2),
      skewness = ~ round(skewness(.x), 2)
    ),
    .names = "{.col}__{.fn}"
  )) %>%
  pivot_longer(everything(), names_to = c("variable", "stat"), names_sep = "__") %>%
  pivot_wider(names_from = stat, values_from = value)

cat("\n================ Summary Statistics Table ================\n")
print(summary_stats)

# Interpretation helper: flag skew direction/magnitude in plain language
summary_stats <- summary_stats %>%
  mutate(skew_interpretation = case_when(
    abs(skewness) < 0.15               ~ "approximately symmetric",
    skewness >= 0.15 & skewness < 0.5  ~ "mild positive (right) skew",
    skewness >= 0.5                    ~ "moderate/strong positive (right) skew",
    skewness <= -0.15 & skewness > -0.5 ~ "mild negative (left) skew",
    skewness <= -0.5                   ~ "moderate/strong negative (left) skew"
  ))
cat("\n================ Summary Statistics with Interpretation ================\n")
print(summary_stats)

write_csv(summary_stats, "eda_summary_statistics.csv")

# ------------------------------------------------------------------
# 3. HISTOGRAMS — numeric distributions
# ------------------------------------------------------------------
# Rationale: a single faceted plot (rather than 5 separate ggsave calls)
# keeps distribution shapes visually comparable side by side.
hist_plot <- train_winsorized %>%
  select(all_of(numeric_cols)) %>%
  pivot_longer(everything(), names_to = "variable", values_to = "value") %>%
  ggplot(aes(x = value)) +
  geom_histogram(aes(y = after_stat(density)), bins = 30, fill = "steelblue", color = "white") +
  geom_density(color = "firebrick", linewidth = 0.8) +
  facet_wrap(~ variable, scales = "free", ncol = 2) +
  labs(title = "Distribution of Numeric Variables",
       subtitle = "Histogram (blue) with kernel density overlay (red)",
       x = NULL, y = "Density") +
  theme_minimal(base_size = 12)

ggsave("eda_histograms.png", plot = hist_plot, width = 10, height = 8, dpi = 150)
print(hist_plot)

# ------------------------------------------------------------------
# 4. BOXPLOTS — category comparisons
# ------------------------------------------------------------------
# Rationale: boxplots by species reveal whether a numeric variable
# separates the categories well (useful signal for later modeling)
# and re-confirm the "no extreme outliers" finding from the IQR audit.
box_plot_species <- train_winsorized %>%
  select(species, all_of(numeric_cols)) %>%
  pivot_longer(-species, names_to = "variable", values_to = "value") %>%
  ggplot(aes(x = species, y = value, fill = species)) +
  geom_boxplot(outlier.color = "red", outlier.shape = 8, alpha = 0.85) +
  facet_wrap(~ variable, scales = "free_y") +
  labs(title = "Numeric Variables by Species",
       subtitle = "Red asterisks mark any 1.5x IQR outliers within each species group",
       x = NULL, y = NULL) +
  theme_minimal(base_size = 12) +
  theme(legend.position = "none")

ggsave("eda_boxplots_by_species.png", plot = box_plot_species, width = 10, height = 8, dpi = 150)
print(box_plot_species)

# Secondary boxplot: body mass by sex (checks a second categorical
# grouping, since sex is a common confound in body-size measurements).
box_plot_sex <- train_winsorized %>%
  ggplot(aes(x = sex, y = body_mass_g, fill = sex)) +
  geom_boxplot(alpha = 0.85) +
  labs(title = "Body Mass by Sex", x = NULL, y = "Body Mass (g)") +
  theme_minimal(base_size = 12) +
  theme(legend.position = "none")

ggsave("eda_boxplot_bodymass_by_sex.png", plot = box_plot_sex, width = 6, height = 5, dpi = 150)
print(box_plot_sex)

# ------------------------------------------------------------------
# 5. CORRELATION HEATMAP (via corrr)
# ------------------------------------------------------------------
# Rationale: corrr::correlate() returns a tidy correlation data frame
# (rather than a base matrix), which stretch() can pivot directly into
# ggplot-ready long format — no manual reshaping required.
corr_df <- train_winsorized %>%
  select(all_of(numeric_cols)) %>%
  corrr::correlate(method = "pearson", quiet = TRUE)

cat("\n================ Correlation Matrix (corrr) ================\n")
print(corr_df)

corr_heatmap <- corr_df %>%
  corrr::stretch() %>%                      # long format: term, term2, r
  filter(!is.na(r)) %>%
  ggplot(aes(x = x, y = y, fill = r)) +
  geom_tile(color = "white") +
  geom_text(aes(label = round(r, 2)), size = 3.5) +
  scale_fill_gradient2(low = "#2166AC", mid = "white", high = "#B2182B",
                        midpoint = 0, limits = c(-1, 1)) +
  labs(title = "Correlation Heatmap — Numeric Variables",
       x = NULL, y = NULL, fill = "Pearson r") +
  theme_minimal(base_size = 12) +
  theme(axis.text.x = element_text(angle = 45, hjust = 1))

ggsave("eda_correlation_heatmap.png", plot = corr_heatmap, width = 7, height = 6, dpi = 150)
print(corr_heatmap)

# Alternative one-liner using corrr's own built-in plot (quick check,
# not saved — useful for interactive exploration in RStudio):
# train_winsorized %>% select(all_of(numeric_cols)) %>% correlate() %>% rplot()

cat("\nEDA complete. Files written:\n",
    " - eda_summary_statistics.csv\n",
    " - eda_histograms.png\n",
    " - eda_boxplots_by_species.png\n",
    " - eda_boxplot_bodymass_by_sex.png\n",
    " - eda_correlation_heatmap.png\n")

########################################################################
# END OF SCRIPT
########################################################################
