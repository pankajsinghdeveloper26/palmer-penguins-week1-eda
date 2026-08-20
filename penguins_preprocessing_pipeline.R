########################################################################
# PROJECT:  Palmer Penguins — Data Preprocessing Pipeline
# AUTHOR:   Senior Data Analyst
# PURPOSE:  End-to-end, production-ready preprocessing pipeline:
#           inspection -> missing-data handling -> outlier treatment ->
#           scaling -> categorical encoding, using tidyverse + recipes.
#
# DATASET:  palmerpenguins::penguins
#           344 observations of 3 penguin species measured on Palmer
#           Archipelago, Antarctica. Chosen because it has a realistic
#           mix of numeric + categorical features AND genuine missing
#           values (unlike Iris), making it ideal for demonstrating a
#           full preprocessing pipeline.
########################################################################

# ------------------------------------------------------------------
# 0. LIBRARIES
# ------------------------------------------------------------------
# tidyverse    -> data wrangling, piping, ggplot for EDA
# recipes      -> declarative, leakage-safe preprocessing pipeline
# palmerpenguins -> the sample dataset itself
# janitor      -> quick cleaning helpers (column names, tabulations)
library(tidyverse)      # dplyr, ggplot2, purrr, tibble, etc.
library(recipes)        # step_*() preprocessing framework
library(palmerpenguins) # sample dataset: `penguins`
library(janitor)        # clean_names(), tabyl() for mode/summary checks

# Set seed for reproducibility (any stochastic steps, e.g. sampling)
set.seed(42)

# ------------------------------------------------------------------
# 1. LOAD DATA
# ------------------------------------------------------------------
# We copy the built-in dataset into our own object so the original
# package data is never mutated — good defensive practice.
raw_data <- palmerpenguins::penguins %>%
  janitor::clean_names()   # enforce snake_case column names for consistency

# ------------------------------------------------------------------
# 2. STRUCTURAL INSPECTION
# ------------------------------------------------------------------
# Rationale: before touching any values we must understand data types,
# cardinality, and distribution shape. This drives every downstream
# decision (which imputation strategy, which encoding, etc.)

cat("\n================ str() ================\n")
str(raw_data)                 # base R: shows type + first few values per column

cat("\n================ glimpse() ================\n")
glimpse(raw_data)             # tidyverse: transposed, easier to read wide data

cat("\n================ summary() ================\n")
summary(raw_data)             # quick numeric ranges + NA counts per column

# Explicit missing-value audit — summary() alone can bury NA counts.
cat("\n================ Missing values per column ================\n")
missing_report <- raw_data %>%
  summarise(across(everything(), ~ sum(is.na(.)))) %>%
  pivot_longer(everything(), names_to = "column", values_to = "n_missing") %>%
  arrange(desc(n_missing))
print(missing_report)

# Class balance check for the categorical target/features — informs
# whether mode-imputation will meaningfully bias any group.
cat("\n================ Species distribution ================\n")
print(janitor::tabyl(raw_data, species))

# ------------------------------------------------------------------
# 3. IDENTIFY COLUMN ROLES
# ------------------------------------------------------------------
# Rationale: separating numeric vs categorical columns up front lets us
# apply the correct step_*() functions programmatically instead of
# hard-coding column names repeatedly (reduces copy-paste errors).

numeric_cols <- raw_data %>%
  select(where(is.numeric)) %>%
  colnames()

categorical_cols <- raw_data %>%
  select(where(~ is.factor(.) || is.character(.))) %>%
  colnames()

cat("\nNumeric columns:    ", paste(numeric_cols, collapse = ", "), "\n")
cat("Categorical columns:", paste(categorical_cols, collapse = ", "), "\n")

# ------------------------------------------------------------------
# 4. MANUAL OUTLIER DIAGNOSTIC (IQR METHOD) — pre-pipeline EDA
# ------------------------------------------------------------------
# Rationale: before we let `recipes` winsorize automatically, we first
# INSPECT how many values would be flagged as outliers under Tukey's
# IQR rule (1.5 * IQR beyond Q1/Q3). This confirms winsorization is
# actually warranted and lets us sanity-check the recipe step later.
iqr_outlier_report <- raw_data %>%
  select(all_of(numeric_cols)) %>%
  pivot_longer(everything(), names_to = "variable", values_to = "value") %>%
  filter(!is.na(value)) %>%
  group_by(variable) %>%
  summarise(
    q1  = quantile(value, 0.25),
    q3  = quantile(value, 0.75),
    iqr = q3 - q1,
    lower_bound = q1 - 1.5 * iqr,
    upper_bound = q3 + 1.5 * iqr,
    n_outliers  = sum(value < lower_bound | value > upper_bound),
    .groups = "drop"
  )

cat("\n================ IQR outlier diagnostic ================\n")
print(iqr_outlier_report)

# ------------------------------------------------------------------
# 5. TRAIN/TEST SPLIT (best practice: fit preprocessing on train ONLY)
# ------------------------------------------------------------------
# Rationale: imputation values, winsorization bounds, and min-max scale
# ranges must be *learned* from training data only and then *applied*
# to test data. Doing this on the full dataset before splitting would
# leak information from test into train (data leakage).
train_idx  <- sample(seq_len(nrow(raw_data)), size = 0.8 * nrow(raw_data))
train_data <- raw_data[train_idx, ]
test_data  <- raw_data[-train_idx, ]

cat("\nTrain rows:", nrow(train_data), " | Test rows:", nrow(test_data), "\n")

# ------------------------------------------------------------------
# 6. PREPROCESSING STRATEGY & STEP ORDER
# ------------------------------------------------------------------
# `recipes` lets us declare each transformation as a "step" that is
# first `prep()`-ped (learns parameters from training data only) and
# then `bake()`-ed (applies those frozen, learned parameters to any
# dataset — train, test, or new production data).
#
# STEP ORDER MATTERS and is enforced across Sections 7-8 below:
#   1. Impute first  -> outlier detection / scaling can't run on NAs.
#   2. Winsorize (cap outliers) -> must happen on clean, imputed data
#      so imputed values aren't themselves wrongly flagged as extreme,
#      and BEFORE scaling so the min-max range reflects capped data
#      rather than being stretched by an extreme value that scaling
#      would then compress everything else into a tiny sub-range.
#   3. Scale numeric -> after outliers are capped, the [0,1] range is
#      stable and meaningful for the bulk of observations.
#   4. Encode categorical -> independent of the numeric steps, so it
#      can safely be applied last.
#
# `recipes` has no single built-in "cap by 1.5*IQR" step, so rather
# than approximate one with generic step_mutate_at() calls (fragile,
# hard to audit), Section 7 implements true IQR-winsorization
# explicitly and transparently as a standalone, testable function —
# learning bounds from train_data ONLY and then applying those exact
# fixed bounds to test_data. Section 8 then builds and fits the
# `recipes` pipeline (impute remaining categoricals -> scale -> encode)
# on top of that already-winsorized data.

# ------------------------------------------------------------------
# 7. EXPLICIT IQR WINSORIZATION FUNCTION (applied pre-recipe)
# ------------------------------------------------------------------
# Rationale: writing this as a standalone function makes the IQR logic
# testable, reusable, and lets us learn bounds ONLY from train_data,
# then apply those same fixed bounds to test_data (no leakage).

compute_iqr_bounds <- function(x) {
  # x: a numeric vector (training column) with NAs already imputed
  q1  <- quantile(x, 0.25, na.rm = TRUE)
  q3  <- quantile(x, 0.75, na.rm = TRUE)
  iqr <- q3 - q1
  tibble(
    lower = q1 - 1.5 * iqr,   # classic Tukey lower fence
    upper = q3 + 1.5 * iqr    # classic Tukey upper fence
  )
}

winsorize_with_bounds <- function(x, bounds) {
  # Cap (winsorize) values outside [lower, upper] rather than deleting
  # rows — this preserves sample size and avoids biasing other columns.
  pmin(pmax(x, bounds$lower), bounds$upper)
}

# Step 7a: median-impute numeric columns manually first (train only),
# mirroring what the recipe will later do, so bounds are computed on
# complete data.
train_imputed <- train_data %>%
  mutate(across(all_of(numeric_cols), ~ replace_na(., median(., na.rm = TRUE))))

# Step 7b: learn IQR bounds from the imputed TRAINING data only.
iqr_bounds_learned <- map(train_imputed[numeric_cols], compute_iqr_bounds) %>%
  set_names(numeric_cols)

cat("\n================ Learned winsorization bounds (train only) ================\n")
print(bind_rows(iqr_bounds_learned, .id = "variable"))

# Step 7c: apply those *fixed* bounds to BOTH train and test sets,
# guaranteeing consistent, leakage-free treatment.
apply_winsorization <- function(df, bounds_list) {
  df %>%
    mutate(across(
      all_of(names(bounds_list)),
      ~ winsorize_with_bounds(., bounds_list[[cur_column()]])
    ))
}

train_winsorized <- train_imputed %>%
  apply_winsorization(iqr_bounds_learned)

test_winsorized <- test_data %>%
  mutate(across(all_of(numeric_cols), ~ replace_na(., median(train_imputed[[cur_column()]], na.rm = TRUE)))) %>%
  apply_winsorization(iqr_bounds_learned)

# ------------------------------------------------------------------
# 8. BUILD THE PRODUCTION RECIPE (post-winsorization)
# ------------------------------------------------------------------
# Rationale: now that outliers are already capped upstream (Section 7),
# the `recipes` pipeline only needs to: impute any remaining
# categorical NAs, min-max scale numerics, and dummy-encode
# categoricals, in that order (see Section 6 for full step-ordering
# rationale).

final_recipe <- recipe(species ~ ., data = train_winsorized) %>%

  # Mode-impute any remaining missing categorical values (e.g., sex).
  # Rationale: mode is the natural "typical value" for nominal data.
  step_impute_mode(all_nominal_predictors()) %>%

  # Min-max scale numeric predictors to [0, 1] using bounds learned
  # from (winsorized) training data only — again avoiding leakage.
  step_range(all_numeric_predictors(), min = 0, max = 1) %>%

  # One-hot/dummy encode categorical predictors (drop first level to
  # avoid multicollinearity in linear models).
  step_dummy(all_nominal_predictors(), one_hot = FALSE) %>%

  # Drop any resulting zero-variance columns (safety net).
  step_zv(all_predictors())

# ------------------------------------------------------------------
# 9. PREP (learn parameters from TRAIN) and BAKE (apply to both sets)
# ------------------------------------------------------------------
# Rationale: `prep()` estimates every step's parameters (impute values,
# scaling min/max, dummy factor levels) strictly from `train_winsorized`.
# `bake()` then applies those *frozen* parameters to any new dataset,
# guaranteeing train and test are transformed identically and without
# leakage.
prepped_recipe <- prep(final_recipe, training = train_winsorized)

train_processed <- bake(prepped_recipe, new_data = NULL)     # baked training set
test_processed  <- bake(prepped_recipe, new_data = test_winsorized)  # applied to test

# ------------------------------------------------------------------
# 10. POST-PROCESSING VALIDATION
# ------------------------------------------------------------------
# Rationale: always verify the pipeline did what you expect before
# handing data to a model — silent preprocessing bugs are costly.

cat("\n================ Processed training data structure ================\n")
glimpse(train_processed)

cat("\n================ Any remaining NAs in processed train data? ================\n")
print(sum(is.na(train_processed)))   # should be 0

cat("\n================ Numeric feature ranges post min-max scaling ================\n")
train_processed %>%
  select(where(is.numeric)) %>%
  summarise(across(everything(), list(min = min, max = max))) %>%
  print()

# ------------------------------------------------------------------
# 11. SAVE OUTPUTS
# ------------------------------------------------------------------
# Rationale: persist both the processed datasets and the fitted recipe
# object itself. Saving the recipe (not just the data) is critical in
# production so that identical transformations can be re-applied to
# brand-new incoming data at inference/serving time.
write_csv(train_processed, "train_processed.csv")
write_csv(test_processed,  "test_processed.csv")
saveRDS(prepped_recipe, "penguins_prepped_recipe.rds")

cat("\nPipeline complete. Outputs written:\n",
    " - train_processed.csv\n",
    " - test_processed.csv\n",
    " - penguins_prepped_recipe.rds (reusable fitted preprocessing object)\n")

########################################################################
# END OF SCRIPT
########################################################################
