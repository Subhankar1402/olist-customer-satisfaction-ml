-- STEP 6 — BUILD MASTER DATASET
-- Assumes the previous steps saved their results as tables or views

WITH review_features AS (
    -- STEP 5 — CREATE REVIEW FEATURES
    SELECT
        order_id,
        MAX(review_score) AS review_score -- MAX used to handle orders with multiple reviews
    FROM reviews
    GROUP BY order_id
)

SELECT
    o.order_id,
    c.customer_id,
    
    -- Order features
    o.order_status,
    o.order_purchase_timestamp,
    
    -- STEP 1: Item features
    oi.total_order_value,
    oi.total_freight_cost,
    oi.number_of_items,
    
    -- STEP 2: Product features
    pf.most_common_product_category,
    
    -- STEP 3: Payment features
    pay.payment_count,
    pay.dominant_payment_type,
    
    -- STEP 5: Review features
    r.review_score,
    
    -- STEP 4: Delivery features
    df.delivery_time,
    df.approval_time

FROM orders o
LEFT JOIN customers c
    ON o.customer_id = c.customer_id
LEFT JOIN order_item_features oi
    ON o.order_id = oi.order_id
LEFT JOIN product_features pf
    ON o.order_id = pf.order_id
LEFT JOIN payment_features pay
    ON o.order_id = pay.order_id
LEFT JOIN review_features r
    ON o.order_id = r.order_id
LEFT JOIN delivery_features df
    ON o.order_id = df.order_id;
