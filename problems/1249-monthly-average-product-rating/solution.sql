-- your query
SELECT
DATE_TRUNC('month', review_date) AS month,
product_id,
ROUND(AVG(stars), 2) AS avg_stars
FROM reviews
GROUP BY month, product_id;