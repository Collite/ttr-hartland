-- A run starts at the end of warm-up. Its opening is implicit in SQL because the checkpoint holds the warm-up stock.
WITH movements AS (
    SELECT sku_id, dc_site_id, day, sum(qty_cases) AS delta
    FROM stock_movement
    GROUP BY sku_id, dc_site_id, day
), snapshots AS (
    SELECT *, min(day) OVER () AS first_day,
           lag(day) OVER series AS previous_day,
           lag(on_hand_cases) OVER series AS previous_on_hand
    FROM stock_day
    WINDOW series AS (PARTITION BY sku_id, dc_site_id ORDER BY day)
)
SELECT 'stock_day_equals_movements' AS invariant, count(*) AS violations
FROM snapshots s
FULL JOIN movements m USING (sku_id, dc_site_id, day)
WHERE s.day IS NULL
   OR s.on_hand_cases < 0
   OR (s.previous_day IS NOT NULL AND s.day <> s.previous_day + 1)
   OR (s.day = s.first_day AND s.on_hand_cases - coalesce(m.delta, 0) < 0)
   OR (s.day <> s.first_day AND s.on_hand_cases <> coalesce(s.previous_on_hand, 0) + coalesce(m.delta, 0));
