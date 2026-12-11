# Model Methodology

## Chronological Evaluation & Leakage Controls
- Each customer snapshot contributes one observation dated `2025-01-01` through `2025-12-01`.
- Historical features (`tx_count_30d`, `tx_volume_30d`, `card_spend_30d`, `prior_complaints_30d`) are computed strictly from records dated `[snapshot - 30d, snapshot)`.
- Demographic attributes (`region`, `age_band`, `income_tier`) and future labels (`churned`) are excluded from `FEATURES`.
- **Splits (`seed=42`):** Train = Jan–Jun (`cohort < 6`), Maturation Gap 1 = Jul (`cohort == 6`), Validation = Aug–Sep (`cohort in {7, 8}`), Maturation Gap 2 = Oct (`cohort == 9`), Held-out Test = Nov–Dec (`cohort >= 10`, `n = 1,625`, `15.3%` churn).

## Churn Model Comparison (`seed=42`, Held-Out Test `n = 1,625`)
| Model | Cutoff | Val PR-AUC | Test PR-AUC | Test ROC-AUC | Precision | Recall | F1 | Brier | ECE |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Logistic regression (Champion)** | 0.200 | 0.548 | 0.531 | 0.809 | 0.412 | 0.614 | 0.494 | 0.100 | 0.012 |
| Gradient boosting | 0.200 | 0.527 | 0.513 | 0.807 | 0.446 | 0.610 | 0.515 | 0.101 | 0.012 |
| Random forest | 0.200 | 0.519 | 0.498 | 0.804 | 0.415 | 0.618 | 0.497 | 0.102 | 0.008 |
| Decision tree (`balanced`) | 0.625 | 0.443 | 0.422 | 0.761 | 0.370 | 0.586 | 0.453 | 0.173 | 0.224 |

- **Why Logistic Regression Won:** It achieved the highest August–September validation PR-AUC (`0.548`) and strong calibration (`Brier 0.100`, `ECE 0.012`) with fast deterministic training (`0.42s`). Note that `DecisionTreeClassifier` tuned into `class_weight="balanced"`, which shifted its predicted probabilities upward (`threshold=0.625`, `Brier=0.173`, `ECE=0.224`).

## Customer Segmentation & NLP
- **Segmentation:** K-Means sweeps `k = 2..7` over 8 standardized behavioral/financial features. Selected `k = 3` (silhouette `0.181`) alongside 2D PCA (`57.2%` cumulative variance) and behavioral RFM tiers (`Core Engaged` 5.7% churn vs `Dormant / At-Risk` 34.9% churn).
- **NLP:** Disjoint training vs. unseen test complaint templates (`653` held-out messages) evaluate BoW + LR, TF-IDF + LR, TF-IDF + MultinomialNB, and TF-IDF + LinearSVC while preserving negation words (`not`, `no`, `never`, `cannot`). TF-IDF + LR achieved `90.5%` category accuracy and `86.7%` sentiment accuracy on unseen phrasings.
