-- STEP 3 — CREATE PAYMENT FEATURES

SELECT
    order_id,
    COUNT(payment_type) AS payment_count,
    MAX(payment_type) AS dominant_payment_type
FROM payments
GROUP BY order_id;
