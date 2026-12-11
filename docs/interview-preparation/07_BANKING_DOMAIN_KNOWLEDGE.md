# 07 · Banking Domain Knowledge & Citi CX Alignment (Upgraded Platform)

---

## 1. Credit Card & Transaction CX Analytics (`sql/analytics.sql` Query 7 & Page 5)

BankCX now models end-to-end retail banking + credit card engagement across `10,000` accounts (`72%+` cardholders across `Classic`, `Gold`, `Platinum` tiers) and `100,000` transactions (`₹17.82 crore` total, `₹3.42 crore` Card spend, `₹7.85 crore` UPI spend):
- **Credit Card Utilization vs. Churn (Verified Portfolio Data):**
  - Customers with **High utilization (`>= 65%`)** (`n=720`) exhibit **`30.14%` observed churn**—nearly double the overall portfolio average (`15.03%`)!
  - Why? Revolving high utilization combined with payment failures signals financial liquidity strain and imminent charge-off or account abandonment.
- **Channel Economics & Friction:** `UPI` accounts for `44,347` transactions (`₹7.85 cr`, `1,492` failed transactions) and `Card` accounts for `18,866` transactions (`₹3.42 cr`, `611` failed transactions). Failed payments drive support calls (`support_contacts`) and churn (`r = +0.371` correlation between `support_contacts` and prior 30-day complaints!).

---

## 2. Behavioral Segmentation & RFM Retention Economics

- **Cluster Profiles (`k=3`):**
  1. `1 · Frequent digital use` (`n=3,742`, `8.3%` churn): Low utilization (`9.0%`), strong logins (`13.8`). Ideal for credit card cross-sell.
  2. `2 · Active transactors` (`n=3,540`, `6.6%` churn): Highest logins (`16.0`), healthy card utilization (`36.2%`). Protect top-of-wallet card share.
  3. `3 · High inactivity` (`n=2,718`, `35.3%` churn): High inactivity (`24.6` days), lowest logins (`9.1`), high utilization (`37.2%`). Primary target for proactive retention outreach!
- **RFM Tiers (`compute_rfm`):** `Core Engaged` (`n=2,922`, `5.75%` churn, `₹31,147` avg 30d spend) vs. `Dormant / At-Risk` (`34.9%` churn, `₹5,807` avg 30d spend). Combining churn probability with `balance_inr` (`sql/analytics.sql` Query 9: `risk * balance_inr`) prioritizes high-CLV saves first!

---

## 3. Complaint SLA, CSAT & Open Backlog Management

- Mean closed SLA across `2,650` resolved complaints is `~24.3 hours`, with mean CSAT `2.79 / 5`.
- Crucially, `683` (`20.5%`) tickets remain **open** (`resolution_hours IS NULL`, `csat IS NULL`). `Transfers` generates the highest complaint volume (`1,167` cases, `259` open) while `Branch` has the longest closed resolution time (`24.87h`). Leaving open cases as `NULL` rather than imputing `0` prevents hiding unresolved backlog.

---

## 4. Responsible AI, Privacy & Model Risk Management (SR 11-7)

1. **Fairness by Design:** Demographic attributes (`region`, `age`, `age_band`, `income_tier`) are collected for aggregate portfolio monitoring/EDA only and **excluded** from churn model `FEATURES`.
2. **Conceptual Soundness:** Point-in-time feature windows (`date < snapshot`) prevent look-ahead leakage (`test_snapshot` verifies zero future transactions/complaints).
3. **Calibration & Threshold Governance:** Champion Logistic Regression maintains `0.012` ECE and `0.100` Brier score; `DecisionTreeClassifier` demonstrates why `class_weight="balanced"` breaks probability calibration (`ECE = 0.224`) without recalibration.
4. **Delayed Outcome Monitoring:** Live Accuracy/F1 are explicitly withheld until 30-day outcomes settle; monitoring tracks PSI drift and data quality failures first.
