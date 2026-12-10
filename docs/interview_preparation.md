# BankCX interview preparation
## Data engineering
1. **What is the customer grain?** A customer appears once at one observation date. Splitting customers by snapshot date therefore also separates their identities across model evaluation cohorts.
2. **How is a transaction linked?** Each transaction carries an account and customer ID. The normalized schema enforces ownership using a composite foreign key to accounts.
3. **Why keep bronze data?** It retains the input batch before type conversions or filtering. The original rows can be inspected when a quality report changes.
4. **Which rows fail validation?** Invalid dates, nonpositive or nonfinite amounts, nonintegral IDs and mismatched account owners are rejected before duplicate IDs are removed.
5. **How are nulls handled?** Missing channels become Unknown during cleaning. Missing satisfaction and resolution duration remain null for open complaints so that open cases do not look like immediate resolutions.
6. **What happens on replay?** The processor hashes the transaction and ownership frames. If that batch has already been published, it returns the existing report.
7. **What happens after an interrupted write?** Layers are prepared in a temporary directory. Only a complete directory is renamed into the published location, so readers do not consume a half-written batch.
8. **Why use Parquet?** It preserves types and supports column selection for analytical reads. The Spark job uses partitioned monthly outputs for downstream queries.
9. **How are rankings calculated?** The SQL example first aggregates churn by region and segment. DENSE_RANK compares those rates within each region and keeps tied segments at the same rank.
10. **What is measured by the ETL timer?** It covers the Pandas processing and layer writes after input reading and identity checks. A benchmark must use equivalent boundaries before making a speed comparison.
## Machine learning
11. **What is the prediction target?** A simulated churn event in the following 30 days. The target is sampled probabilistically, so identical behavior can produce different outcomes.
12. **Why use chronological validation?** A deployment scores future observations using earlier training data. Chronological splits approximate that sequence and separate threshold selection from final evaluation.
13. **Why leave gaps?** A customer observed near the end of one training period needs time for the 30-day label to mature. Gaps prevent using labels that would still be unavailable.
14. **Which features enter the model?** Inactivity, logins, failed payments, support contacts and product count. Observed churn and predicted risk are excluded to prevent leakage.
15. **Why scale logistic regression inputs?** Standardization places each feature on a comparable numerical scale for regularization. The scaler fits on training rows in each pipeline fit.
16. **How does tuning work?** A rolling-origin grid search evaluates two hyperparameter values per candidate. Average precision determines the preferred setting within each model family.
17. **Why compare three algorithms?** Logistic regression models additive log-odds, while the tree models can capture nonlinear structure. The validation cohort provides the selection criterion.
18. **Why use average precision?** Churn is a minority outcome. Average precision evaluates the ordering of positive examples and gives context against the positive fraction.
19. **How was the cutoff selected?** Candidate cutoffs were evaluated on August outcomes and the highest validation F1 was selected. The final test labels do not select the threshold.
20. **What does the confusion matrix tell you?** At the bundled cutoff the champion flags 144 actual churners and 246 retained customers. Another 123 churners fall below the cutoff.
21. **How does Brier score differ from ROC-AUC?** Brier score measures squared probability error against binary outcomes. ROC-AUC measures how often the ranking orders a positive above a negative.
22. **How is feature importance computed?** Each held-out feature is shuffled repeatedly and average precision is measured again. A larger mean decline indicates a larger contribution to ranking on this sample.
23. **Why fit K-means separately?** It summarizes behavioral similarity without a churn label. Standardization prevents naturally larger numeric ranges from dominating distances.
24. **How are cluster names assigned?** The system compares each cluster's mean to the overall standardized profile. Its most elevated feature supplies the descriptive label.
25. **What does the PCA chart show?** It projects five standardized features onto the first two variance directions. Groups can overlap in this view even if they are more distinct in the original feature space.
26. **What does silhouette measure?** It compares a customer's within-cluster distance to distance from its nearest alternative cluster. BankCX calculates it on a reproducible sample to limit computation.
## NLP and serving
27. **How is complaint text represented?** The vectorizer builds unigram and bigram TF-IDF weights after English stop-word filtering. The browser uses the exported vocabulary, IDF weights and normalization.
28. **Why separate topic and sentiment models?** A complaint can concern card service and express any sentiment. Separate classifiers allow those dimensions to vary independently.
29. **How is unseen vocabulary handled?** When no tokens match, the interactive classifier returns Unclassified. Overlapping a known phrase can still yield a wrong prediction, so the demo discloses its narrow corpus.
30. **What does parity testing establish?** JavaScript churn probabilities are compared against stored Python predictions, and both complaint classifications are checked for each record. This tests export fidelity, not real-world predictive accuracy.
31. **How does FastAPI validate requests?** Strict Pydantic schemas enforce integer ranges, required fields and maximum text length. Invalid inputs receive a validation response and appear in request failure counts.
32. **Why use a separate operational database?** The portfolio is immutable during serving. A second database can append traffic measurements without modifying training artifacts.
33. **How is request latency measured?** Middleware uses a monotonic performance counter around each prediction request. The monitoring endpoint summarizes elapsed milliseconds from completed calls.
34. **How does the assistant ground answers?** A selected question runs a predefined aggregation over filtered rows. Results include the relevant cohort or case count.
## Deployment and operations
35. **Why can Vercel host the complete dashboard?** The export contains browser-readable model parameters, data and evaluation summaries. Browser JavaScript performs filtering and inference with static assets.
36. **How does local serving differ?** Streamlit reads the SQLite snapshot, and optional API mode sends scenario scoring to FastAPI. This makes backend logging available for local service predictions.
37. **How would you use MLflow?** Set a tracking URI before training. The optional integration records candidate parameters, metrics and fitted pipelines, then registers the champion with a candidate alias.
38. **How does Spark aggregate payments?** It reads validated Parquet, uses SQL for monthly channel counts and sums, joins period IDs and ranks channels with a window function. The output is partitioned by month.
39. **How is distribution drift simulated?** Add 15 inactive days to the current cohort and rescore it. Compare reference and current distributions using smoothed bins and Population Stability Index.
40. **How do CI and containers fit together?** The pipeline installs dependencies, runs the tests and browser parity checks, validates Compose, and builds an image. A successful local test run is distinct from a hosted CI run.
