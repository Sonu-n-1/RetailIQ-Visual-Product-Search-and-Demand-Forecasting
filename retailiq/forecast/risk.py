"""Turn forecasts + inventory into merchandising signals."""

import pandas as pd

from ..db import read_sql


def merchandising_table(conn) -> pd.DataFrame:
    df = read_sql(
        """
        SELECT p.product_id, p.title, p.category, p.price, i.stock,
               SUM(f.predicted_units) AS forecast_4w,
               (SELECT AVG(units) FROM (SELECT units FROM sales s WHERE s.product_id = p.product_id
                                        ORDER BY week_start DESC LIMIT 8)) AS recent_weekly_avg
        FROM products p
        JOIN inventory i USING (product_id)
        JOIN forecasts f USING (product_id)
        GROUP BY p.product_id
        """,
        conn,
    )
    weekly = (df["forecast_4w"] / 4).clip(lower=1e-6)
    df["weeks_of_cover"] = df["stock"] / weekly
    df["trend_ratio"] = weekly / df["recent_weekly_avg"].clip(lower=0.1)
    df["stockout_risk"] = pd.cut(df["weeks_of_cover"], [-1, 2, 4, 1e9], labels=["high", "medium", "low"])
    df["status"] = "normal"
    df.loc[df["trend_ratio"] > 1.25, "status"] = "trending"
    df.loc[(df["trend_ratio"] < 0.75) & (df["weeks_of_cover"] > 12), "status"] = "slow_mover"
    return df.sort_values("weeks_of_cover")
