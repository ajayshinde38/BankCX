# Model methodology
Each customer contributes one snapshot. The next 30 days supply a simulated binary outcome. Activity counts, inactivity and product holdings precede the outcome. Region, cluster and observed churn are excluded from model inputs.

January–June trains the models. Rolling-origin folds leave a month between training and validation. A two-value grid per estimator searches regularization, leaf size or tree depth by average precision. August average precision selects the champion. Each candidate threshold maximizes August F1 over the configured grid. November and December are held out until evaluation.

For seed 42, the test set contains 1,625 people and 267 positives. Logistic regression produces 144 true positives, 246 false positives, 123 false negatives and 1,112 true negatives at probability 0.225. Average precision is 0.484 versus a 0.164 positive fraction. F1 is 0.438 and Brier score is 0.112. This measures recovery of synthetic behavior. It provides no evidence for use on bank customers.

K-means segments use standardized behavior across all snapshots for descriptive analysis. The UI labels clusters by their most elevated standardized feature. PCA projects the same scaled inputs for visualization. Complaint topic and tone classifiers are separate TF-IDF logistic models trained on short synthetic phrase lists. The corpus shares that vocabulary, so parity checks measure implementation fidelity rather than language generalization.
