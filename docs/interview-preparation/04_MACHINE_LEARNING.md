# 04 · Machine Learning Deep Dive (Upgraded Platform & Baseline Comparison)

---

## 1. Leakage-Free Feature Engineering (`engine.py:62-75, 480-560`)

### 12 Input Features vs. Excluded Fields
- **Included (`FEATURES`):** `inactive_days`, `logins`, `failed_payments`, `support_contacts`, `products`, `tenure_months`, `credit_score`, `balance_inr`, `credit_utilization`, `tx_count_30d`, `tx_volume_30d`, `prior_complaints_30d`.
- **Leakage Control:** `tx_count_30d`, `tx_volume_30d`, `card_spend_30d`, and `prior_complaints_30d` are strictly aggregated over `[snapshot - 30d, snapshot)` (`date < snapshot`). `tests/test_mvp.py::test_snapshot` asserts zero transactions or complaints have `date >= snapshot`!
- **Fairness / Exclusion:** `region`, `age`, `age_band`, `income_tier`, `churned`, `risk`, `cluster`, `segment` never enter model training.

---

## 2. Chronological Splitting & Rolling-Origin CV (`engine.py:595-605`)

- **Train (`cohort < 6`, Jan–Jun):** Rolling-origin CV folds (`stop in (3, 4, 5)` leaving 1-month label buffer `train_months < stop - 1`).
- **Maturation Gaps:** July (`cohort == 6`) and October (`cohort == 9`) skipped so 30-day outcomes settle before scoring validation/test.
- **Validation (`cohort in (7, 8)`, Aug–Sep):** Doubles validation size vs baseline (`n=802` -> `~1,650`) to select champion by PR-AUC and tune F1 cutoff.
- **Held-Out Test (`cohort >= 10`, Nov–Dec):** `1,625` customers (`15.3%` churn prevalence).

---

## 3. Four-Model Comparison & Calibration Lesson (`seed=42`, `test_n = 1,625`)

| Model | Cutoff | Val PR-AUC | Test PR-AUC | Test ROC-AUC | Precision | Recall | F1 | Brier | ECE | Train (s) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Logistic regression (Champion)** | `0.200` | **0.548** | **0.531** | **0.809** | 0.412 | 0.614 | 0.494 | **0.100** | 0.012 | 0.42 |
| Gradient boosting | `0.200` | 0.527 | 0.513 | 0.807 | **0.446** | 0.610 | **0.515** | 0.101 | 0.012 | 7.17 |
| Random forest | `0.200` | 0.519 | 0.498 | 0.804 | 0.415 | **0.618** | 0.497 | 0.102 | **0.008** | 4.28 |
| Decision tree | `0.625` | 0.443 | 0.422 | 0.761 | 0.370 | 0.586 | 0.453 | 0.173 | 0.224 | 0.37 |

### Mathematical & Senior Engineering Insights
1. **Why Logistic Regression Won (`0.809` ROC-AUC vs `0.769` Baseline):** Adding point-in-time credit utilization, credit score, tenure, and 30d transaction/complaint features boosted ROC-AUC by `+0.040` (`0.769 -> 0.809`) and PR-AUC from `0.484 -> 0.531`. Even with nonlinear cliff terms (`inactive_days >= 28`, `credit_utilization > 0.70 & failed >= 1`), the dominant additive log-odds signal let L2-regularized Logistic Regression (`C=0.1`, `class_weight=None`) generalize cleanly with `0.012` ECE and `0.42s` runtime!
2. **Class Imbalance & Calibration Trap on `DecisionTreeClassifier`:** `GridSearchCV` tuned `class_weight="balanced"` (`max_depth=5`, `min_samples_leaf=35`) for the Decision Tree. Reweighting classes to 50/50 leaves ranking roughly intact (`0.761` ROC-AUC) while shifting raw predicted probabilities steeply upward (`threshold=0.625`, `Brier=0.173`, `ECE=0.224`, clearly visible in `docs/figures/model_diagnostics.png`). In production, balanced trees require post-hoc Platt or Isotonic recalibration before probabilities represent true churn risk!
3. **Local Per-Customer Explainability (`explain_churn_instance`):** For each scored customer, Logistic Regression decomposes log-odds into standardized feature contributions $w_j (x_j - \mu_j)/\sigma_j$, surfacing top risk drivers in FastAPI and UI.

---

## 4. Segmentation: K-Means Sweep (`k=2..7`), PCA & RFM (`engine.py:678-735`)

- **Elbow & Silhouette Sweep:**
  - `k=2`: Inertia `61,860`, Silhouette `0.1905`
  - `k=3` *(selected in 3..5 range)*: Inertia `53,143`, Silhouette `0.1807`
  - `k=4`: Inertia `48,081`, Silhouette `0.1789`
  - `k=5`: Inertia `43,667`, Silhouette `0.1627`
  - `k=6`: Inertia `41,111`, Silhouette `0.1402`
  - `k=7`: Inertia `39,176`, Silhouette `0.1416`
- **Actual Cluster Profiles (`k=3`, 8 standardized features):**
  - `1 · Frequent digital use` (`n=3,742`): `8.3%` churn, `10.4` inactive days, `13.8` logins, low `9.0%` card utilization.
  - `2 · Active transactors` (`n=3,540`): `6.6%` churn, `7.2` inactive days, `16.0` logins, active `36.2%` card utilization.
  - `3 · High inactivity` (`n=2,718`): **`35.3%` churn**, `24.6` inactive days, `9.1` logins, `37.2%` utilization.
- **PCA (`57.2%` variance explained: `36.9% + 20.3%`)** & **RFM Tiers (`compute_rfm`)**: `Core Engaged` (`n=2,922`, `5.7%` churn), `Steady Transactors` (`9.0%`), `Cooling Activity` (`13.6%`), `Dormant / At-Risk` (`34.9%` churn).
