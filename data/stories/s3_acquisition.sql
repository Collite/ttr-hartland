-- NH-D41: per-rep acquisition wins and eligible store-days over the S3 window.
-- The first win day is at risk before the draw. A loss never restores eligibility.
-- The historical pinned placements still use detectors/s3.sql.
WITH as_of AS (
    SELECT MAX(ordered_on) AS day FROM sales_order
),
duty AS (
    SELECT
        a.employee_id,
        a.area_id,
        GREATEST(a.valid_from, DATE '2024-01-01') AS from_day,
        LEAST(a.valid_to, as_of.day) AS to_day
    FROM assignment a
    CROSS JOIN as_of
    WHERE a.kind = 'rep_area' AND a.valid_to >= DATE '2024-01-01' AND a.valid_from <= as_of.day
),
eligible AS (
    SELECT c.customer_id, s.area_id, s.opened_on, s.closed_on, c.since
    FROM customer c
    JOIN store s ON s.store_id = c.store_id
    LEFT JOIN chain ch ON ch.chain_id = s.chain_id
    WHERE c.channel = 'small_retail' AND s.store_class <> 'horeca' AND NOT COALESCE(ch.is_key_account, false)
),
counts AS (
    SELECT
        d.employee_id,
        COUNT(*) FILTER (WHERE e.since BETWEEN d.from_day AND d.to_day) AS wins,
        COALESCE(SUM(GREATEST(
            LEAST(d.to_day, e.closed_on, e.since) - GREATEST(d.from_day, e.opened_on) + 1, 0
        )) FILTER (WHERE e.customer_id IS NOT NULL), 0) AS potential_days
    FROM duty d
    LEFT JOIN eligible e ON e.area_id = d.area_id
    GROUP BY d.employee_id
)
SELECT employee_id, wins, potential_days, wins::numeric / NULLIF(potential_days, 0) AS acquisition
FROM counts
ORDER BY employee_id;
