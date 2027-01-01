WITH first_posts AS (
    SELECT 
        user_id,
        MIN(created_at) AS first_post_at
    FROM posts
    GROUP BY user_id
)
SELECT 
    COUNT(CASE WHEN DATE(u.registered_at) = DATE(fp.first_post_at) THEN 1 END) AS same_day_users,
    ROUND(
        COUNT(CASE WHEN DATE(u.registered_at) = DATE(fp.first_post_at) THEN 1 END) * 1.0 / COUNT(*), 
        4
    ) AS same_day_share
FROM users u
LEFT JOIN first_posts fp 
    ON u.user_id = fp.user_id;
