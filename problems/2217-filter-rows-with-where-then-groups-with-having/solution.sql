-- Repeat buyers by completed orders
SELECT customer_id, COUNT(order_id) AS completed_orders, SUM(amount) AS total_spent
FROM orders
WHERE status = 'completed'
GROUP BY customer_id
HAVING completed_orders >= 2 AND total_spent >= 100;