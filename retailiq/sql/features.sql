-- Window-function features for the demand forecaster.
-- {h} is the forecast horizon in weeks; LEAD(units, h) is the training target.
SELECT
    s.product_id,
    s.week_start,
    s.units                                   AS lag_0,
    LAG(s.units, 1) OVER w                    AS lag_1,
    LAG(s.units, 2) OVER w                    AS lag_2,
    LAG(s.units, 4) OVER w                    AS lag_4,
    LAG(s.units, 8) OVER w                    AS lag_8,
    AVG(s.units) OVER (PARTITION BY s.product_id ORDER BY s.week_start
                       ROWS BETWEEN 3 PRECEDING AND CURRENT ROW)  AS roll_mean_4,
    AVG(s.units) OVER (PARTITION BY s.product_id ORDER BY s.week_start
                       ROWS BETWEEN 7 PRECEDING AND CURRENT ROW)  AS roll_mean_8,
    s.price,
    s.promo,
    s.price / p.price                         AS price_ratio,
    p.category,
    p.color_cluster,
    LEAD(s.units, {h}) OVER w                 AS target
FROM sales s
JOIN products p USING (product_id)
WINDOW w AS (PARTITION BY s.product_id ORDER BY s.week_start)
ORDER BY s.week_start, s.product_id;
