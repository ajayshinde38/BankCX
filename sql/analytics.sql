-- 1. Regional churn with dense ranking across behavioral segments
WITH rates AS (
 SELECT c.region, s.segment, COUNT(*) AS customers, AVG(1.0 * l.churned) AS churn_rate
 FROM customers c
 JOIN customer_segments s USING(customer_id)
 JOIN churn_labels l USING(customer_id)
 GROUP BY c.region, s.segment
)
SELECT *, DENSE_RANK() OVER (PARTITION BY region ORDER BY churn_rate DESC) AS risk_rank
FROM rates;

-- 2. Customer lifetime transaction activity and volume
SELECT c.customer_id, COUNT(t.transaction_id) AS transactions, COALESCE(SUM(t.amount_inr), 0) AS volume_inr
FROM customers c
LEFT JOIN transactions t USING(customer_id)
GROUP BY c.customer_id;

-- 3. Complaint SLA and open backlog percentage by category
SELECT category,
       COUNT(*) AS complaints,
       SUM(CASE WHEN resolution_hours IS NULL THEN 1 ELSE 0 END) AS open_cases,
       ROUND(AVG(resolution_hours), 2) AS mean_closed_hours,
       ROUND(AVG(csat), 2) AS mean_csat
FROM complaints
GROUP BY category
ORDER BY complaints DESC;

-- 4. Complaint channel SLA and satisfaction matrix
SELECT channel,
       COUNT(*) AS total_cases,
       ROUND(AVG(resolution_hours), 2) AS avg_resolution_hours,
       ROUND(AVG(csat), 2) AS avg_csat
FROM complaints
GROUP BY channel
ORDER BY avg_resolution_hours DESC;

-- 5. Monthly transaction volume with month-over-month delta using LAG()
WITH monthly_tx AS (
 SELECT substr(CAST(date AS TEXT), 1, 7) AS month, COUNT(*) AS tx_count, ROUND(SUM(amount_inr), 2) AS volume_inr
 FROM transactions
 GROUP BY 1
)
SELECT month, tx_count, volume_inr,
       LAG(volume_inr) OVER (ORDER BY month) AS prev_month_volume,
       ROUND(100.0 * (volume_inr - LAG(volume_inr) OVER (ORDER BY month)) / NULLIF(LAG(volume_inr) OVER (ORDER BY month), 0), 2) AS mom_growth_pct
FROM monthly_tx;

-- 6. Transaction channel share within each region using window totals
WITH reg_ch AS (
 SELECT c.region, t.channel, COUNT(*) AS tx_count, ROUND(SUM(t.amount_inr), 2) AS volume_inr
 FROM transactions t
 JOIN customers c USING(customer_id)
 GROUP BY c.region, t.channel
)
SELECT region, channel, tx_count, volume_inr,
       ROUND(100.0 * volume_inr / SUM(volume_inr) OVER (PARTITION BY region), 2) AS regional_volume_share_pct
FROM reg_ch;

-- 7. Credit card utilization bands vs observed churn and balance
SELECT CASE
         WHEN a.has_credit_card = 0 THEN 'No Card'
         WHEN a.credit_utilization < 0.30 THEN 'Low (<30%)'
         WHEN a.credit_utilization < 0.65 THEN 'Moderate (30-65%)'
         ELSE 'High (>=65%)'
       END AS utilization_band,
       COUNT(*) AS customers,
       ROUND(AVG(1.0 * l.churned) * 100, 2) AS churn_rate_pct,
       ROUND(AVG(a.card_spend_30d), 2) AS avg_card_spend_30d,
       ROUND(AVG(a.revolving_balance_inr), 2) AS avg_revolving_balance
FROM accounts a
JOIN churn_labels l USING(customer_id)
GROUP BY 1
ORDER BY churn_rate_pct DESC;

-- 8. RFM tier retention and monetary summary
SELECT s.rfm_tier,
       COUNT(*) AS customers,
       ROUND(AVG(ca.tx_count_30d), 2) AS avg_tx_count,
       ROUND(AVG(ca.tx_volume_30d), 2) AS avg_tx_volume,
       ROUND(AVG(1.0 * l.churned) * 100, 2) AS churn_pct
FROM customer_segments s
JOIN customer_activity ca USING(customer_id)
JOIN churn_labels l USING(customer_id)
GROUP BY s.rfm_tier
ORDER BY avg_tx_volume DESC;

-- 9. High-value at-risk retention priority queue (top 3 per region)
WITH ranked_risk AS (
 SELECT c.customer_id, c.region, a.balance_inr, p.risk,
        ROW_NUMBER() OVER (PARTITION BY c.region ORDER BY (p.risk * a.balance_inr) DESC) AS priority_rank
 FROM customers c
 JOIN accounts a USING(customer_id)
 JOIN churn_predictions p USING(customer_id)
 WHERE p.flagged = 1
)
SELECT * FROM ranked_risk WHERE priority_rank <= 3;

-- 10. Correlated subquery: customers above regional tx volume average who had payment failures
SELECT c.customer_id, c.region, ca.tx_volume_30d, ca.failed_payments, l.churned
FROM customers c
JOIN customer_activity ca USING(customer_id)
JOIN churn_labels l USING(customer_id)
WHERE ca.failed_payments >= 2
  AND ca.tx_volume_30d > (
    SELECT AVG(ca2.tx_volume_30d)
    FROM customers c2
    JOIN customer_activity ca2 USING(customer_id)
    WHERE c2.region = c.region
  );
