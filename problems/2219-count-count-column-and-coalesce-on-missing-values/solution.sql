-- Per-department bonus summary
SELECT 
Coalesce(department, 'Unassigned') as department,
Count(*) as headcount,
Count(bonus) as with_bonus,
Avg(bonus) as avg_recorded_bonus,
Avg(COALESCE(bonus, 0)) as avg_bonus_all

From employees
Group by COALESCE(department, 'Unassigned');