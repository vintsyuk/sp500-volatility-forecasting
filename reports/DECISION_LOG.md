# Decision log

Every methodological decision, when it was made, and what evidence it was based
on. Changes made after looking at results are listed separately and in full,
including the numbers before the change.

## Decided before any modelling

| Decision | Choice | Reason |
|---|---|---|
| Target | Forward 5-day realized variance, `RV(t,5) = Σ r²(t+1..t+5)` | Observable after the fact, comparable across all models; 5 days averages out much of the noise of a single r² (≈141% noise-to-signal) |
| Not the target | Backward rolling volatility, conditional volatility, VaR | Backward windows leak known returns; conditional volatility is latent; VaR is built on top of a variance forecast (Phase 6) |
| Sample and split | 2000–2014 train, 2015–2018 validation, 2019+ test | Includes 2008 in training and COVID 2020, 2022 and April 2025 in the test |
| Validation scheme | Expanding walk-forward, monthly refits, purge of h−1 rows | Overlapping 5-day labels would otherwise leak across every training boundary |
| Primary loss | QLIKE; MSE on variance as secondary | Robust to proxy noise (Patton 2011); MAE/RMSE on volatility are not |
| Inference | Diebold–Mariano (HAC, 4 lags, HLN), Model Confidence Set (90%) | Loss differences of overlapping forecasts are autocorrelated; many models are compared at once |
| Baselines | Random walk, EWMA (λ = 0.94), HAR, HAR-X | Without them no claim of skill is interpretable |

## Decided from Phase 1 evidence (before any forecast was made)

| Decision | Evidence |
|---|---|
| Range features use **Parkinson** (High/Low), not Garman-Klass | In 2000–2005, ~95% of `^GSPC` Open prices equal the previous Close (`open_price_quality_by_year.csv`); Garman-Klass needs a real Open |
| Garman-Klass + overnight used only as a robustness **target** in the test period | Open prices are clean from 2014 onwards |
| No volume features | Yahoo index volume is unreliable (zero-volume days produce infinite changes) |

## Decided on validation / training data only (frozen in `tables/model_choices.json`)

| Decision | Choice | Basis |
|---|---|---|
| GARCH-family member for the hybrid and the combination | GJR-GARCH | Lowest validation QLIKE of GARCH, GJR-GARCH and EGARCH |
| XGBoost hyperparameters | depth 2, min_child_weight 20, 300 trees | Purged 4-fold CV on 2000–2014 |
| Hybrid hyperparameters | same grid, chosen separately | Purged 4-fold CV on 2003–2014 |
| Combination weights | fixed 0.5 / 0.5 | No estimation, so nothing to overfit |

## Changes after the first full run

### 1. HAR and HAR-X moved from levels to logs (log-HAR)

**Problem.** The textbook levels HAR-X predicted **negative variances on 120 days
of the 2017 validation period**. A low VIX combined with a negative intercept
pushed the linear forecast below zero, so the forecast was floored at 0.001 %²
and QLIKE exploded (validation QLIKE 107.7). The floored forecasts also broke
its VaR: the standardized surprises z = r / σ became enormous, giving
0 exceptions in 2,000 test days.

**Why the change is legitimate.** The failure was visible in the **validation**
period and is a structural defect: a variance model must not predict negative
variance. Log-HAR is a standard specification in the realized-volatility
literature, and it matches the log target used by the ML models.

**First-run test numbers, for transparency:**

| Model | Test QLIKE (run 1, levels) | Test QLIKE (final, logs) |
|---|---|---|
| HAR | 0.4368 | 0.4637 |
| HAR-X | 0.4486 | 0.3733 |
| XGBoost | 0.3612 | 0.3612 (unchanged) |

The levels HAR was a *slightly stronger* benchmark in the test period. Against it,
XGBoost's QLIKE skill is 17.3% instead of 22.1%. Both numbers are reported in the README.

### 2. EGARCH simulation made reproducible

The EGARCH forecasts are simulated. Passing `random_state` to `forecast()` did
not control the draws in `arch` 8.0, so two identical runs differed slightly
(test QLIKE 0.45685 vs 0.45706). The seed is now set on the `StudentsT`
distribution object, a test checks that two runs are identical, and the
whole forecast file is byte-identical across reruns.

### 3. Last five validation targets purged from model selection

**Problem (found while writing notebook 03).** The 5-day targets of the last five
validation origins (late December 2018) contain returns from the first days of
January 2019, i.e. from the test period. They were included in the validation
QLIKE used to pick the GARCH-family member.

**Fix.** These origins are now labelled `purged`: they are used neither for
validation scoring nor for test scoring. A test checks the labels.

**Effect.** None on any decision or test number. Validation QLIKE is GARCH 0.5886,
GJR-GARCH 0.5657 and EGARCH 0.6249, so GJR-GARCH is still selected and the test
forecasts are unchanged. The fix closes a leakage path in principle; it did not change a result.

### 4. Pipeline EDA limited to data up to 2018

**Problem.** Notebook 02 used data up to 2018 only, but the pipeline's EDA
(figures 1–6, `return_summary_stats.csv`, `stylized_facts.csv`) used the full
sample, including the test period.

**Fix.** `eda.pre_test_sample` now cuts the data at 2018-12-31 and blanks targets
whose window reaches into 2019. A test checks it.

**Effect.** The EDA figures and tables changed. Forecasts and scores do not use
them, so no model result changed. The model families had been fixed in the design
review before the EDA was run.

### 5. Not changed, on purpose

The hybrid's smearing factor (1.765, estimated in CV folds dominated by the
2008 crisis) makes its forecasts too high on average: mean forecast / mean
target is 1.26 in validation and 1.20 in test, and Mincer–Zarnowitz rejects
unbiasedness. A recalibration scheme could fix this, but it would be designed
after seeing the test results. It is therefore reported as a limitation, not tuned away.

### 6. Scoring rules added to the VaR evaluation

**Problem.** All 10 models, even the random walk, passed Kupiec, Christoffersen and the Basel
zone. An independent recalculation of a sample of XGBoost's VaR values, using only past returns,
matched exactly, so look-ahead is not the reason. The reasons are that FHS corrects each model's
scale errors, and that about 20 exceptions give these tests little power.

**Fix.** Added the Engle–Manganelli DQ test, quantile loss for VaR 99% and the FZ0 loss for
VaR/ES 97.5%, compared with DM tests and the MCS.

**Effect.** No forecast or VaR value changed. EWMA fails the DQ test (p = 0.04; one rejection
among 10 models can also be chance). The four models that use the VIX are the only ones in the
90% MCS under both losses. This analysis was added **after** seeing the test results. It uses
standard losses and was not used to choose or tune any model.
