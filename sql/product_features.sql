-- STEP 2 — CREATE PRODUCT CATEGORY FEATURES

WITH category_counts AS (
    SELECT
        oi.order_id,
        p.product_category_name,
        COUNT(p.product_category_name) as category_count
    FROM order_items oi
    JOIN products p
        ON oi.product_id = p.product_id
    GROUP BY
        oi.order_id,
        p.product_category_name
),
ranked_categories AS (
    SELECT
        order_id,
        product_category_name,
        ROW_NUMBER() OVER(PARTITION BY order_id ORDER BY category_count DESC) as rn
    FROM category_counts
)
SELECT
    order_id,
    product_category_name AS most_common_product_category
FROM ranked_categories
WHERE rn = 1;
