"""Shared application layer used by both the FastAPI backend and the Streamlit app."""

from __future__ import annotations

import json
from functools import cached_property

import numpy as np
import pandas as pd
from PIL import Image

from . import db
from .config import ARTIFACTS
from .forecast.risk import merchandising_table
from .search.embedder import get_embedder
from .search.index import ChromaStore, FaissIndex


class RetailIQ:
    def __init__(self, conn=None):
        self.conn = conn or db.connect()
        self.products = db.read_sql("SELECT * FROM products", self.conn).set_index("product_id", drop=False)
        self.meta = json.loads((ARTIFACTS / "meta.json").read_text())

    # Heavy components load on first use, so pages that only read SQL open instantly.
    @cached_property
    def embedder(self):
        return get_embedder(self.meta["embedder"])

    @cached_property
    def faiss(self):
        return FaissIndex.load(ARTIFACTS / "faiss")

    @cached_property
    def chroma(self):
        return ChromaStore.try_open(ARTIFACTS / "chroma")

    # ---------- search ----------
    def _ok(self, pid: int, f: dict) -> bool:
        r = self.products.loc[pid]
        return (
            (f.get("max_price") is None or r.price <= f["max_price"])
            and (not f.get("color") or r.color == f["color"])
            and (not f.get("category") or r.category == f["category"])
        )

    def _format(self, hits) -> list[dict]:
        cols = ["product_id", "title", "category", "color", "price", "image_path"]
        return [{**self.products.loc[pid, cols].to_dict(), "score": round(score, 4)} for pid, score in hits]

    def _search_vec(self, vec: np.ndarray, k: int, filters: dict | None):
        filters = {k_: v for k_, v in (filters or {}).items() if v not in (None, "")}
        if filters and self.chroma is not None:
            return self.chroma.search(vec, k, filters)
        if not filters:
            return self.faiss.search(vec, k)
        hits = [h for h in self.faiss.search(vec, max(k * 20, 200)) if self._ok(h[0], filters)]
        return hits[:k]

    def search_image(self, img: Image.Image, k: int = 8, filters: dict | None = None) -> list[dict]:
        return self._format(self._search_vec(self.embedder.embed_images([img.convert("RGB")])[0], k, filters))

    def search_text(self, query: str, k: int = 8, filters: dict | None = None) -> list[dict]:
        try:
            vec = self.embedder.embed_texts([query])[0]
            return self._format(self._search_vec(vec, k, filters))
        except NotImplementedError:  # keyword fallback when no text-capable embedder is available
            toks = set(query.lower().split())
            scored = []
            for pid, r in self.products.iterrows():
                if filters and not self._ok(pid, {k_: v for k_, v in filters.items() if v}):
                    continue
                scored.append((pid, len(toks & set(r.title.lower().split())) / max(len(toks), 1)))
            scored.sort(key=lambda x: -x[1])
            return self._format(scored[:k])

    # ---------- forecasting ----------
    def forecast(self, product_id: int, history_weeks: int = 26) -> dict:
        hist = db.read_sql(
            "SELECT week_start, units FROM sales WHERE product_id=? ORDER BY week_start DESC LIMIT ?",
            self.conn,
            (product_id, history_weeks),
        ).iloc[::-1]
        fc = db.read_sql(
            "SELECT horizon, week_start, predicted_units, model "
            "FROM forecasts WHERE product_id=? ORDER BY horizon",
            self.conn,
            (product_id,),
        )
        return {
            "product_id": product_id,
            "history": hist.to_dict("records"),
            "forecast": fc.to_dict("records"),
        }

    def merchandising(self) -> pd.DataFrame:
        return merchandising_table(self.conn)

    # ---------- dashboard helpers ----------
    def has_forecasts(self) -> bool:
        return int(db.read_sql("SELECT COUNT(*) FROM forecasts", self.conn).iloc[0, 0]) > 0

    def kpis(self) -> dict:
        def q(sql):
            return db.read_sql(sql, self.conn).iloc[0, 0]

        last4 = "week_start >= (SELECT date(MAX(week_start), '-21 days') FROM sales)"
        prev4 = (
            "week_start >= (SELECT date(MAX(week_start), '-49 days') FROM sales) AND "
            "week_start <  (SELECT date(MAX(week_start), '-21 days') FROM sales)"
        )
        rev, rev_prev = (
            float(q(f"SELECT COALESCE(SUM(units*price),0) FROM sales WHERE {w}")) for w in (last4, prev4)
        )
        units, units_prev = (
            float(q(f"SELECT COALESCE(SUM(units),0) FROM sales WHERE {w}")) for w in (last4, prev4)
        )
        m = self.merchandising()
        forecast = float(m["forecast_4w"].sum())
        return {
            "products": len(self.products),
            "indexed": int(self.meta.get("n_indexed", 0)),
            "revenue_4w": rev,
            "revenue_delta": rev / rev_prev - 1 if rev_prev else 0.0,
            "units_4w": units,
            "units_delta": units / units_prev - 1 if units_prev else 0.0,
            "forecast_units_4w": forecast,
            "forecast_delta": forecast / units - 1 if units else 0.0,
            "high_risk": int((m["stockout_risk"] == "high").sum()),
            "medium_risk": int((m["stockout_risk"] == "medium").sum()),
            "trending": int((m["status"] == "trending").sum()),
        }

    def last_week(self) -> str:
        return str(db.read_sql("SELECT MAX(week_start) AS w FROM sales", self.conn).iloc[0, 0])

    def spark_data(self, weeks: int = 12) -> dict[int, list[float]]:
        """Per product: last `weeks` weeks of sales followed by the forecast, for table sparklines."""
        sales = db.read_sql(
            "SELECT product_id, units FROM sales "
            "WHERE week_start > (SELECT date(MAX(week_start), ?) FROM sales) "
            "ORDER BY product_id, week_start",
            self.conn,
            (f"-{weeks * 7} days",),
        )
        fc = db.read_sql(
            "SELECT product_id, predicted_units FROM forecasts ORDER BY product_id, horizon", self.conn
        )
        out: dict[int, list[float]] = {
            int(p): g["units"].astype(float).tolist() for p, g in sales.groupby("product_id")
        }
        for p, g in fc.groupby("product_id"):
            out.setdefault(int(p), []).extend(g["predicted_units"].round(1).tolist())
        return out

    def similar_to(self, product_id: int, k: int = 5) -> list[dict]:
        """Nearest products to an indexed product, using stored vectors (no embedding model needed)."""
        pos = np.where(self.faiss.ids == product_id)[0]
        if len(pos) == 0:
            return []
        vec = self.faiss.index.reconstruct(int(pos[0]))
        return self._format([h for h in self.faiss.search(vec, k + 1) if h[0] != product_id][:k])

    def weekly_totals(self, weeks: int = 52) -> pd.DataFrame:
        df = db.read_sql(
            "SELECT week_start, SUM(units) AS units, SUM(units * price) AS revenue "
            "FROM sales GROUP BY week_start ORDER BY week_start DESC LIMIT ?",
            self.conn,
            (weeks,),
        ).iloc[::-1]
        df["week_start"] = pd.to_datetime(df["week_start"])
        return df

    def forecast_totals(self) -> pd.DataFrame:
        df = db.read_sql(
            "SELECT week_start, SUM(predicted_units) AS units FROM forecasts "
            "GROUP BY horizon ORDER BY horizon",
            self.conn,
        )
        df["week_start"] = pd.to_datetime(df["week_start"])
        return df

    def model_metrics(self) -> dict:
        out = {}
        for name in ("search_metrics", "forecast_metrics", "lstm_metrics"):
            f = ARTIFACTS / f"{name}.json"
            if f.exists():
                out[name] = json.loads(f.read_text())
        return out
