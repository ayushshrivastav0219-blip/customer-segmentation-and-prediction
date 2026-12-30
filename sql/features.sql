-- Customer features as known on :cutoff, plus what happened in the next :horizon days.
-- Every feature uses order_date <= :cutoff only. Labels use order_date > :cutoff only.
WITH hist AS (SELECT * FROM purchases WHERE order_date <= :cutoff),
o AS (SELECT customer_id, order_id, order_date, SUM(net_amount) AS amount FROM hist GROUP BY 1,2,3),
f AS (
  SELECT customer_id,
         julianday(:cutoff) - julianday(MAX(order_date)) AS recency_days,
         julianday(:cutoff) - julianday(MIN(order_date)) AS tenure_days,
         COUNT(*) AS frequency,
         SUM(amount) AS monetary,
         AVG(amount) AS avg_order_value,
         SUM(order_date > date(:cutoff,'-90 day')) AS orders_90d,
         SUM(CASE WHEN order_date > date(:cutoff,'-90 day') THEN amount ELSE 0 END) AS spend_90d,
         SUM(order_date > date(:cutoff,'-365 day')) AS orders_365d
  FROM o GROUP BY 1),
pref AS (
  SELECT customer_id,
         AVG(discount > 0) AS discount_share,
         SUM(CASE WHEN category='Electronics' THEN net_amount ELSE 0 END)/SUM(net_amount) AS share_electronics,
         SUM(CASE WHEN category='Home'        THEN net_amount ELSE 0 END)/SUM(net_amount) AS share_home,
         SUM(CASE WHEN category='Fashion'     THEN net_amount ELSE 0 END)/SUM(net_amount) AS share_fashion,
         SUM(CASE WHEN category='Beauty'      THEN net_amount ELSE 0 END)/SUM(net_amount) AS share_beauty,
         SUM(CASE WHEN category='Sports'      THEN net_amount ELSE 0 END)/SUM(net_amount) AS share_sports
  FROM hist GROUP BY 1),
future AS (
  SELECT customer_id, SUM(net_amount) AS future_spend FROM purchases
  WHERE order_date > :cutoff AND order_date <= date(:cutoff, '+' || :horizon || ' day') GROUP BY 1)
SELECT f.*, f.frequency / (MAX(f.tenure_days, 90) / 30.0) AS orders_per_month,
       pref.discount_share, share_electronics, share_home, share_fashion, share_beauty, share_sports,
       c.age, c.gender, c.region, c.income_band, c.acquisition_channel,
       :cutoff AS cutoff,
       COALESCE(future.future_spend, 0) AS future_spend,
       CASE WHEN future.future_spend IS NULL THEN 0 ELSE 1 END AS will_buy
FROM f JOIN pref USING (customer_id) JOIN customers c USING (customer_id) LEFT JOIN future USING (customer_id)
ORDER BY f.customer_id;
