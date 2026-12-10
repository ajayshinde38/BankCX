# Data dictionary
| Entity | Grain and fields |
|---|---|
| Customers | One distinct customer at one monthly observation date. Region is synthetic. |
| Accounts | One synthetic account per customer with balance in INR and type. |
| Transactions | One payment with a unique transaction ID, owner, account, amount in INR, date and channel. Dates lie within 30 days preceding the observation. |
| Customer activity | One row per customer with inactive days, monthly logins, failed payments, support contacts and banking products. |
| Complaints | One case per complaint ID with message, issue category, sentiment, channel and date. Open cases have null resolution hours and satisfaction. Closed cases have satisfaction from 1 to 5. |
| Labels | One 30-day churn flag per customer. The future outcome is sampled from a behavior-dependent probability. |
| Predictions | Customer, model version, estimated probability and review flag. |
| Segments | Cluster assignment and descriptive name per customer. |
| Model registry | Snapshot version, champion and threshold. |
| Request logs | Prediction endpoint, timestamp, status, elapsed milliseconds and model version. Complaint text and scenario inputs are excluded. |
