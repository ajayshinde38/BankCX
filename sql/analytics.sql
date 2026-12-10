-- Regional churn with a segment ranking within each region
WITH rates AS (
 SELECT c.region,s.segment,COUNT(*) AS customers,AVG(1.0*l.churned) AS churn_rate
 FROM customers c JOIN customer_segments s USING(customer_id) JOIN churn_labels l USING(customer_id)
 GROUP BY c.region,s.segment
)
SELECT *, DENSE_RANK() OVER (PARTITION BY region ORDER BY churn_rate DESC) AS risk_rank FROM rates;

-- Customer lifetime activity within the synthetic history
SELECT c.customer_id,COUNT(t.transaction_id) AS transactions,COALESCE(SUM(t.amount_inr),0) AS volume_inr
FROM customers c LEFT JOIN transactions t USING(customer_id) GROUP BY c.customer_id;
SELECT category,COUNT(*) AS complaints,AVG(resolution_hours) AS mean_closed_hours FROM complaints GROUP BY category;
