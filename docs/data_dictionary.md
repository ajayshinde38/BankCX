# Data Dictionary

| Entity | Grain & Key Fields |
|---|---|
| `customers` | One row per distinct customer at one monthly observation date (`customer_id` PK, `region`, `snapshot`, `age`, `age_band`, `income_tier`). Demographics are excluded from churn ML features. |
| `accounts` | One primary synthetic account per customer (`account_id` PK, `customer_id`, `balance_inr`, `account_type`, `tenure_months`, `credit_score`, `has_credit_card`, `card_tier`, `credit_limit_inr`, `revolving_balance_inr`, `credit_utilization`, `card_spend_30d`, `late_payments_90d`). |
| `transactions` | One payment event per `transaction_id` strictly within the 30 days preceding the customer's `snapshot` (`customer_id`, `account_id`, `amount_inr > 0`, `date`, `channel` in `{UPI, Card, ATM, NetBanking, Branch}`, `merchant_category`, `status` in `{Success, Failed}`). Composite FK `(account_id, customer_id)` enforces account ownership. |
| `customer_activity` | Point-in-time behavioral features (`inactive_days`, `logins`, `failed_payments`, `support_contacts`, `products`, `tx_count_30d`, `tx_volume_30d`, `prior_complaints_30d`). |
| `complaints` | One case per `complaint_id` dated strictly before `snapshot` (`message`, `channel`, `date`, synthetic `true_category`/`true_sentiment`, model-predicted `category`/`sentiment`, nullable `resolution_hours`, nullable `csat` 1–5 for closed cases). |
| `churn_labels` | Forward 30-day binary churn indicator (`churned` in `{0, 1}`, `horizon_days = 30`). |
| `customer_segments` | K-Means assignment (`cluster`, descriptive `segment`) and behavioral RFM quintiles (`rfm_r`, `rfm_f`, `rfm_m`, `rfm_tier`). |
| `churn_predictions` | Versioned risk probabilities (`risk` in `[0, 1]`, `flagged` against `model_registry.review_threshold`). |
| `model_registry` | Snapshot `version` (SHA-256 prefix), `champion` estimator name, and `review_threshold`. |
| `requests` (`requests.db`) | Operational prediction telemetry (`at`, `path`, `status`, `ms`, `version`). Excludes raw complaint text and customer PII. |
