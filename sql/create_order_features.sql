-- STEP 1 — CREATE ORDER ITEM FEATURES
SELECT
    order_id,
    SUM(price) AS total_order_value,
    SUM(freight_value) AS total_freight_cost,
    COUNT(product_id) AS number_of_items
FROM order_items
GROUP BY order_id;
