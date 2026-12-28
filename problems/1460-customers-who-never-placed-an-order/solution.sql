-- your query
SELECT a.customer_id, a.name
FROM customers as a
LEFT JOIN orders as b
on a.customer_id = b.customer_id
WHERE order_id is NULL
ORDER BY customer_id ASC