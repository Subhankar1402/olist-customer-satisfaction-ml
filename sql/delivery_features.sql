-- STEP 4 — CREATE DELIVERY TIME FEATURES

SELECT
    order_id,
    -- Note: Date subtraction syntax may vary depending on your SQL dialect.
    -- (e.g., SQLite uses julianday(), PostgreSQL uses EXTRACT(EPOCH...)).
    -- We're using standard timestamp subtraction here.
    (order_delivered_customer_date - order_purchase_timestamp) AS delivery_time,
    (order_approved_at - order_purchase_timestamp) AS approval_time
FROM orders;
