"""RetailIQ dashboard. Sidebar navigation: only the selected page runs, which keeps it fast."""

import base64
import html
import io
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))  # make `retailiq` importable

import altair as alt
import pandas as pd
import streamlit as st
from PIL import Image, ImageFilter

from retailiq.config import ARTIFACTS, DB_PATH
from retailiq.llm.summarize import describe_stream, restock_stream
from retailiq.service import RetailIQ

st.set_page_config(page_title="RetailIQ", page_icon="📈", layout="wide", initial_sidebar_state="expanded")
ACCENT, WARM, GREY, RED, GREEN = "#4F46E5", "#F59E0B", "#9CA3AF", "#EF4444", "#22C55E"
RISK_LABEL = {"high": "🔴 High", "medium": "🟠 Medium", "low": "🟢 Low"}
STATUS_LABEL = {"trending": "📈 Trending", "slow_mover": "🐢 Slow mover", "normal": "Normal"}
NO_FORECASTS = "Forecasts have not been built yet. Run `retailiq build` without `--skip-forecast`."

st.markdown(
    """
<style>
.block-container {padding-top: 1.4rem; max-width: 1320px;}
#MainMenu, footer {visibility: hidden;}
.ph h2 {font-weight: 780; letter-spacing: -0.02em; margin: 0; font-size: 1.7rem; padding: 0;}
.ph p {color: #6B7280; margin: 0.15rem 0 0.4rem 0; font-size: 0.95rem;}
.chips {text-align: right; padding-top: 0.5rem;}
[data-testid="stMetricValue"] {font-size: 1.55rem;}
.pill {display:inline-block; padding:2px 10px; margin:0 4px 4px 0; border-radius:999px;
       background:#EEF2FF; color:#4338CA; font-size:0.72rem; font-weight:600;}
.pill.grey {background:#F1F5F9; color:#475569;}
.pill.red {background:#FEE2E2; color:#B91C1C;}
.pill.green {background:#DCFCE7; color:#15803D;}
.clamp {display:-webkit-box; -webkit-line-clamp:2; -webkit-box-orient:vertical; overflow:hidden;
        min-height:2.7em; font-weight:600; font-size:0.88rem; line-height:1.35;}
.price {font-size:1.02rem; font-weight:700;}
</style>""",
    unsafe_allow_html=True,
)

DB_VERSION = DB_PATH.stat().st_mtime if DB_PATH.exists() else 0  # changes after every rebuild


# ---------------- data access (cached, reloads after a rebuild) ----------------
@st.cache_resource(show_spinner=False)
def get_service(version: float):
    return RetailIQ()


@st.cache_data(show_spinner=False)
def cached_merchandising(version: float) -> pd.DataFrame:
    return get_service(version).merchandising()


@st.cache_data(show_spinner=False)
def cached_kpis(version: float) -> dict:
    return get_service(version).kpis()


@st.cache_data(show_spinner=False)
def cached_weekly(version: float) -> pd.DataFrame:
    return get_service(version).weekly_totals(52)


@st.cache_data(show_spinner=False)
def cached_fc_totals(version: float) -> pd.DataFrame:
    return get_service(version).forecast_totals()


@st.cache_data(show_spinner=False)
def cached_sparks(version: float) -> dict:
    return get_service(version).spark_data(12)


@st.cache_data(show_spinner=False)
def cached_last_week(version: float) -> str:
    return get_service(version).last_week()


@st.cache_data(show_spinner=False, max_entries=4096)
def thumb_uri(path: str, height: int = 56) -> str:
    """Small JPEG as a data URI for table cells. Shrinking a thumbnail keeps it sharp."""
    im = Image.open(path).convert("RGB")
    im = im.resize((round(im.width * height / im.height), height), Image.LANCZOS)
    buf = io.BytesIO()
    im.save(buf, "JPEG", quality=85)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()


@st.cache_data(show_spinner=False, max_entries=1024)
def crisp(path: str, width: int = 130) -> Image.Image:
    """Moderate upscale (about 2x) with light sharpening. Larger stretching only looks blurry."""
    im = Image.open(path).convert("RGB")
    if im.width < width:
        im = im.resize((width, round(im.height * width / im.width)), Image.LANCZOS)
        im = im.filter(ImageFilter.UnsharpMask(radius=1.2, percent=120, threshold=2))
    return im


try:
    svc = get_service(DB_VERSION)
except FileNotFoundError:
    st.error("Index not built yet. Run `retailiq build` first.")
    st.stop()

synthetic = svc.meta.get("source", "synthetic") == "synthetic"
has_fc = svc.has_forecasts()


# ---------------- small UI helpers ----------------
def inr(v):
    return f"₹{v:,.0f}"


def esc(x):
    return html.escape(str(x))


def pill(text, kind=""):
    return f"<span class='pill {kind}'>{esc(text)}</span>"


def header(title: str, subtitle: str):
    left, right = st.columns([3, 2], vertical_alignment="center")
    left.markdown(
        f"<div class='ph'><h2>{esc(title)}</h2><p>{esc(subtitle)}</p></div>", unsafe_allow_html=True
    )
    source = "Synthetic demo data" if synthetic else "Real photos · simulated sales"
    right.markdown(
        f"<div class='chips'>{pill('Data through ' + cached_last_week(DB_VERSION)[:10], 'grey')}"
        f"{pill(source, 'grey')}</div>",
        unsafe_allow_html=True,
    )


def line_chart(df: pd.DataFrame, height: int = 300, title: str | None = None):
    chart = (
        alt.Chart(df)
        .mark_line(strokeWidth=2.5)
        .encode(
            x=alt.X("week_start:T", title=None),
            y=alt.Y("units:Q", title="Units per week"),
            color=alt.Color(
                "series:N",
                scale=alt.Scale(domain=["Actual", "Forecast"], range=[ACCENT, WARM]),
                legend=alt.Legend(orient="top", title=None),
            ),
            strokeDash=alt.StrokeDash(
                "series:N",
                scale=alt.Scale(domain=["Actual", "Forecast"], range=[[1, 0], [6, 4]]),
                legend=None,
            ),
        )
    )
    if title:
        chart = chart.properties(title=title)
    return chart.properties(height=height)


def table_view(df: pd.DataFrame) -> pd.DataFrame:
    """Inventory rows as a display table: thumbnail, bars and sparklines like a real analytics app."""
    sparks = cached_sparks(DB_VERSION)
    return pd.DataFrame(
        {
            "Photo": [thumb_uri(svc.products.loc[p, "image_path"]) for p in df.product_id],
            "Product": df.title.values,
            "Category": df.category.str.title().values,
            "In stock": df.stock.astype(int).values,
            "Forecast 4w": df.forecast_4w.values,
            "Cover": df.weeks_of_cover.values,
            "Trend": [sparks.get(int(p), []) for p in df.product_id],
            "Risk": df.stockout_risk.astype(str).map(RISK_LABEL).values,
            "Status": df.status.map(STATUS_LABEL).values,
            "Growth": (df.trend_ratio - 1).values,
        }
    )


COLUMN_CONFIG = {
    "Photo": st.column_config.ImageColumn(" ", width="small"),
    "Product": st.column_config.TextColumn("Product", width="large"),
    "Category": st.column_config.TextColumn("Category", width="small"),
    "In stock": st.column_config.NumberColumn("In stock", format="%d", width="small"),
    "Forecast 4w": st.column_config.NumberColumn("Forecast (4 wks)", format="%.0f", width="small"),
    "Cover": st.column_config.ProgressColumn("Weeks of cover", min_value=0, max_value=12, format="%.1f"),
    "Trend": st.column_config.LineChartColumn("Last 12 wks + forecast", width="medium"),
    "Growth": st.column_config.NumberColumn("vs recent pace", format="percent", width="small"),
    "Risk": st.column_config.TextColumn("Stock-out risk", width="small"),
    "Status": st.column_config.TextColumn("Trend", width="small"),
}


def show_table(df: pd.DataFrame, columns: list[str], max_rows: int = 12):
    view = table_view(df.head(max_rows))
    st.dataframe(
        view,
        column_config=COLUMN_CONFIG,
        column_order=columns,
        hide_index=True,
        width="stretch",
        row_height=60,
        height=min(640, 42 + 60 * max(len(view), 1)),
    )


def card_title(text: str) -> str:
    return f"<div class='clamp'>{esc(text)}</div>"


# ---------------- pages ----------------
def page_overview():
    header("Overview", "Demand, stock levels and trends across the catalogue")
    if not has_fc:
        st.info(NO_FORECASTS)
        return
    k = cached_kpis(DB_VERSION)
    weekly = cached_weekly(DB_VERSION)
    fc_tot = cached_fc_totals(DB_VERSION)
    c = st.columns(5)
    c[0].metric(
        "Revenue, last 4 weeks",
        inr(k["revenue_4w"]),
        f"{k['revenue_delta']:+.1%}",
        chart_data=weekly["revenue"].tail(12).tolist(),
        chart_type="area",
        border=True,
        help="Compared with the 4 weeks before.",
    )
    c[1].metric(
        "Units sold, last 4 weeks",
        f"{k['units_4w']:,.0f}",
        f"{k['units_delta']:+.1%}",
        chart_data=weekly["units"].tail(12).tolist(),
        chart_type="bar",
        border=True,
        help="Compared with the 4 weeks before.",
    )
    c[2].metric(
        "Forecast, next 4 weeks",
        f"{k['forecast_units_4w']:,.0f}",
        f"{k['forecast_delta']:+.1%}",
        chart_data=weekly["units"].tail(8).tolist() + fc_tot["units"].tolist(),
        chart_type="line",
        border=True,
        help="Units, compared with the last 4 weeks of sales.",
    )
    c[3].metric(
        "High stock-out risk",
        k["high_risk"],
        border=True,
        help=f"Products with under 2 weeks of cover. {k['medium_risk']} more are at medium risk.",
    )
    c[4].metric(
        "Trending products", k["trending"], border=True, help="Forecast demand is well above recent sales."
    )

    m = cached_merchandising(DB_VERSION)
    left, right = st.columns([2, 1])
    with left, st.container(border=True):
        hist = weekly.assign(series="Actual")
        bridge = hist.tail(1).assign(series="Forecast")[["week_start", "units", "series"]]
        st.altair_chart(
            line_chart(
                pd.concat([hist, bridge, fc_tot.assign(series="Forecast")]), 280, "Weekly demand and forecast"
            ),
            width="stretch",
        )
    with right, st.container(border=True):
        cat = m.groupby("category", as_index=False)["forecast_4w"].sum().nlargest(8, "forecast_4w")
        st.altair_chart(
            alt.Chart(cat)
            .mark_bar(color=ACCENT, cornerRadiusEnd=3)
            .encode(
                x=alt.X("forecast_4w:Q", title="Forecast units (4 weeks)"),
                y=alt.Y("category:N", sort="-x", title=None),
            )
            .properties(height=280, title="Forecast by category"),
            width="stretch",
        )

    t1, t2 = st.columns(2)
    with t1, st.container(border=True):
        st.markdown("**🔴 Restock now**")
        urgent = m[m["stockout_risk"].astype(str).isin(["high", "medium"])]
        if urgent.empty:
            st.caption("Nothing is close to running out.")
        else:
            show_table(urgent, ["Photo", "Product", "Cover", "Trend"], 6)
    with t2, st.container(border=True):
        st.markdown("**📈 Trending up**")
        rising = m[m["status"] == "trending"].nlargest(6, "trend_ratio")
        if rising.empty:
            st.caption("No products are trending right now.")
        else:
            show_table(rising, ["Photo", "Product", "Growth", "Trend"], 6)


COLOURS = sorted(svc.products.color.unique())
CATEGORIES = sorted(svc.products.category.unique())


def filter_widgets(prefix: str) -> dict:
    """Each search mode keeps its own filter state, so text filters never leak into photo search."""
    color = st.selectbox(
        "Colour", [""] + COLOURS, key=f"{prefix}_color", format_func=lambda x: x.title() or "Any"
    )
    category = st.selectbox(
        "Category", [""] + CATEGORIES, key=f"{prefix}_cat", format_func=lambda x: x.title() or "Any"
    )
    max_price = st.number_input(
        "Max price (₹)", 0, 100000, 0, step=100, key=f"{prefix}_price", help="0 = no limit"
    )
    return {"max_price": max_price or None, "color": color, "category": category}


def active_filters_text(f: dict) -> str:
    parts = [f["color"].title()] if f["color"] else []
    parts += [f["category"].title()] if f["category"] else []
    parts += [f"under {inr(f['max_price'])}"] if f["max_price"] else []
    return " · ".join(parts)


@st.fragment
def result_card(r: dict, rel: float):
    """A fragment: clicking its button reruns only this card, not the whole page."""
    with st.container(border=True):
        st.image(crisp(r["image_path"], 130), width=130)
        st.markdown(card_title(r["title"]), unsafe_allow_html=True)
        tags = pill(r["category"].title()) + pill(r["color"].title())
        st.markdown(f"{tags}<div class='price'>{inr(r['price'])}</div>", unsafe_allow_html=True)
        st.progress(rel, text=f"match {rel:.0%}")
        key = f"desc_{r['product_id']}"
        if st.button("AI description", key=f"btn_{r['product_id']}", width="stretch"):
            with st.spinner("Writing..."):
                stream, src = describe_stream(svc.products.loc[r["product_id"]].to_dict())
            st.session_state[key] = (st.write_stream(stream), src)
        elif key in st.session_state:
            st.write(st.session_state[key][0])
        if key in st.session_state:
            src = st.session_state[key][1]
            st.caption("generated by local LLM" if src == "llm" else "template (start Ollama for LLM text)")


def render_results(results: list[dict], filters: dict):
    if not results:
        st.warning("No matches. Try removing a filter.")
        return
    top = max(r["score"] for r in results) or 1.0
    note = active_filters_text(filters)
    st.markdown(f"**{len(results)} matches**" + (f"  ·  filtered by {note}" if note else ""))
    cols = st.columns(4)
    for i, r in enumerate(results):
        with cols[i % 4]:
            result_card(r, max(0.0, min(1.0, r["score"] / top)))


def ensure_model():
    if "embedder" not in svc.__dict__:  # loaded lazily on the first search
        with st.spinner("Loading the search model (first search only)..."):
            _ = svc.embedder


def page_search():
    header("Product search", "Find products by description or by photo")
    left, right = st.columns([1, 3], gap="large")
    q = up = None
    with left, st.container(border=True):
        mode = (
            st.segmented_control("Search by", ["Text", "Photo"], default="Text", label_visibility="collapsed")
            or "Text"
        )
        if mode == "Text":
            q = st.text_input("Describe the product", placeholder="e.g. black running shoes")
            st.markdown("**Filters**")
            filters = filter_widgets("t")
        else:
            up = st.file_uploader("Upload a product photo", type=["png", "jpg", "jpeg"])
            if up:
                st.image(Image.open(up), caption="Your photo", width=120)
            with st.expander("Refine results (optional)"):
                filters = filter_widgets("p")
    with right:
        if mode == "Text":
            if q:
                ensure_model()
                render_results(svc.search_text(q, 8, filters), filters)
            else:
                st.info("Type a description on the left to find matching products.")
        elif up:
            ensure_model()
            render_results(svc.search_image(Image.open(up), 8, filters), filters)
        else:
            st.info("Upload a product photo on the left to find visually similar items.")


def page_forecast():
    header("Demand forecast", "Four-week outlook for each product")
    if not has_fc:
        st.info(NO_FORECASTS)
        return
    m = cached_merchandising(DB_VERSION)
    pid = st.selectbox(
        "Product", svc.products.product_id, format_func=lambda p: f"{svc.products.loc[p, 'title']}  ·  #{p}"
    )
    data = svc.forecast(int(pid))
    hist, fc = pd.DataFrame(data["history"]), pd.DataFrame(data["forecast"])
    row = m.set_index("product_id").loc[pid]
    prod = svc.products.loc[pid]
    with st.container(border=True):
        img_col, info_col = st.columns([1, 6], vertical_alignment="center")
        img_col.image(crisp(prod.image_path, 120), width=120)
        info_col.markdown(f"### {esc(prod.title)}")
        info_col.markdown(
            pill(prod.category.title()) + pill(prod.color.title()) + pill(inr(prod.price), "grey"),
            unsafe_allow_html=True,
        )
    a = st.columns(4)
    a[0].metric("Next week", f"{fc.predicted_units.iloc[0]:.0f} units", border=True)
    a[1].metric(
        "Next 4 weeks",
        f"{fc.predicted_units.sum():.0f} units",
        f"{row.trend_ratio - 1:+.0%} vs recent",
        border=True,
    )
    a[2].metric("In stock", f"{int(row.stock)}", border=True)
    a[3].metric(
        "Weeks of cover",
        f"{row.weeks_of_cover:.1f}",
        RISK_LABEL[str(row.stockout_risk)],
        delta_color="off",
        border=True,
    )
    h = hist.assign(series="Actual", week_start=pd.to_datetime(hist.week_start))[
        ["week_start", "units", "series"]
    ]
    f = fc.assign(series="Forecast", week_start=pd.to_datetime(fc.week_start), units=fc.predicted_units)[
        ["week_start", "units", "series"]
    ]
    with st.container(border=True):
        st.altair_chart(
            line_chart(pd.concat([h, h.tail(1).assign(series="Forecast"), f]), 320), width="stretch"
        )
        st.caption(
            f"Model: {fc.model.iloc[0].upper()} (one model per week ahead, trained on SQL window features)"
        )
    with st.expander("Forecast table"):
        st.dataframe(
            fc.rename(
                columns={
                    "horizon": "Weeks ahead",
                    "week_start": "Week of",
                    "predicted_units": "Forecast units",
                }
            )[["Weeks ahead", "Week of", "Forecast units"]],
            column_config={"Forecast units": st.column_config.NumberColumn(format="%.1f")},
            hide_index=True,
            width="stretch",
        )
    st.markdown("**Similar products**")
    similar = svc.similar_to(int(pid), 6)
    for col, r in zip(st.columns(6), similar, strict=False):
        with col, st.container(border=True):
            st.image(crisp(r["image_path"], 100), width=100)
            st.markdown(card_title(r["title"]), unsafe_allow_html=True)
            st.caption(inr(r["price"]))


@st.fragment
def restock_panel(m: pd.DataFrame):
    with st.container(border=True):
        st.markdown("**Restock summary**")
        if st.button("Generate restock summary", type="primary"):
            with st.spinner("Starting the local model..."):
                stream, src = restock_stream(m)
            st.session_state["restock"] = (st.write_stream(stream), src)
        elif "restock" in st.session_state:
            st.markdown(st.session_state["restock"][0])
        if "restock" in st.session_state:
            src = st.session_state["restock"][1]
            st.caption("generated by local LLM" if src == "llm" else "template (start Ollama for LLM text)")


def page_inventory():
    header("Inventory risk", "Which products need restocking, and which are overstocked")
    if not has_fc:
        st.info(NO_FORECASTS)
        return
    m = cached_merchandising(DB_VERSION)
    risk_col = m["stockout_risk"].astype(str)
    c = st.columns(4)
    c[0].metric("High risk", int((risk_col == "high").sum()), border=True, help="Under 2 weeks of cover")
    c[1].metric("Medium risk", int((risk_col == "medium").sum()), border=True, help="2 to 4 weeks of cover")
    c[2].metric("Healthy", int((risk_col == "low").sum()), border=True, help="More than 4 weeks of cover")
    c[3].metric(
        "Slow movers",
        int((m["status"] == "slow_mover").sum()),
        border=True,
        help="Overstocked, falling demand",
    )
    with st.container(border=True):
        f1, f2, f3 = st.columns(3)
        cat = f1.selectbox("Category", ["Any"] + sorted(m.category.unique()), key="inv_cat")
        risk = f2.selectbox("Risk", ["Any", "high", "medium", "low"], key="inv_risk")
        trend = f3.selectbox("Trend", ["Any", "trending", "slow_mover", "normal"], key="inv_trend")
        view = m.assign(stockout_risk=risk_col)
        if cat != "Any":
            view = view[view.category == cat]
        if risk != "Any":
            view = view[view.stockout_risk == risk]
        if trend != "Any":
            view = view[view.status == trend]
        st.markdown(f"**{len(view)} products** · showing the 15 most urgent")
        show_table(
            view,
            ["Photo", "Product", "Category", "In stock", "Forecast 4w", "Cover", "Trend", "Risk", "Status"],
            15,
        )
        st.download_button(
            "Download full table (CSV)",
            m.assign(stockout_risk=risk_col).to_csv(index=False),
            "retailiq_inventory.csv",
            "text/csv",
        )
    restock_panel(m)


def page_performance():
    header("Model performance", "How well search and forecasting work on the evaluation data")
    mm = svc.model_metrics()
    sm = mm.get("search_metrics")
    if sm:
        with st.container(border=True):
            st.markdown("**Search quality**")
            lat = sm.get("latency", {})
            s = st.columns(5 if "chroma_ms" in lat else 4)
            s[0].metric("MRR", f"{sm['mrr_attr']:.2f}", border=True)
            s[1].metric("Category precision@1", f"{sm['category_precision@1']:.2f}", border=True)
            s[2].metric("Recall@10 (exact item)", f"{sm['recall_exact@10']:.2f}", border=True)
            s[3].metric("FAISS query time", f"{lat.get('faiss_ms', 0):.2f} ms", border=True)
            if "chroma_ms" in lat:
                s[4].metric("Chroma query time", f"{lat['chroma_ms']:.1f} ms", border=True)
            st.caption(
                f"{sm['n_queries']} perturbed product photos used as queries · embedder: {sm['embedder']}"
            )
    fm = mm.get("forecast_metrics")
    if fm:
        with st.container(border=True):
            st.markdown("**Forecast accuracy vs. naive baseline**")
            rows = [
                {
                    "Horizon": f"{h} wk",
                    "Model": ("Naive (last week)" if name == "naive_last_week" else name.upper()),
                    "WAPE": v["wape"],
                }
                for h, d in fm.items()
                for name, v in d["metrics"].items()
            ]
            df = pd.DataFrame(rows)
            names = list(dict.fromkeys(df["Model"]))
            palette = {"Naive (last week)": GREY, "HGB": ACCENT, "RF": "#10B981", "LGBM": WARM}
            st.altair_chart(
                alt.Chart(df)
                .mark_bar(cornerRadiusEnd=3)
                .encode(
                    x=alt.X("Horizon:N", title=None, axis=alt.Axis(labelAngle=0)),
                    y=alt.Y("WAPE:Q", title="WAPE (lower is better)", axis=alt.Axis(format="%")),
                    xOffset="Model:N",
                    color=alt.Color(
                        "Model:N",
                        legend=alt.Legend(orient="top", title=None),
                        scale=alt.Scale(domain=names, range=[palette.get(n, "#6B7280") for n in names]),
                    ),
                )
                .properties(height=300),
                width="stretch",
            )
            imp = pd.DataFrame(
                {
                    "Horizon": [f"{h} wk" for h in fm],
                    "Best model": [d["best"].upper() for d in fm.values()],
                    "Error reduction vs naive": [d["wape_improvement_vs_naive"] for d in fm.values()],
                }
            )
            st.dataframe(
                imp,
                column_config={"Error reduction vs naive": st.column_config.NumberColumn(format="percent")},
                hide_index=True,
                width="stretch",
            )
            st.caption(
                "Time-based split with a horizon-sized gap, so no training target overlaps the test weeks."
            )
    if "lstm_metrics" in mm:
        with st.container(border=True):
            st.markdown("**LSTM (1 week ahead)**")
            lm = mm["lstm_metrics"]
            names = [("MAE", "mae"), ("RMSE", "rmse"), ("WAPE", "wape"), ("sMAPE", "smape")]
            for col, (label, key) in zip(st.columns(4), names, strict=True):
                col.metric(label, f"{lm[key]:.3f}", border=True)
    if not mm:
        st.info("Run the build command to generate metrics.")


# ---------------- navigation and sidebar ----------------
pages = [
    st.Page(page_overview, title="Overview", icon="📊", url_path="overview", default=True),
    st.Page(page_search, title="Product search", icon="🔎", url_path="search"),
    st.Page(page_forecast, title="Demand forecast", icon="📈", url_path="forecast"),
    st.Page(page_inventory, title="Inventory risk", icon="📦", url_path="inventory"),
    st.Page(page_performance, title="Model performance", icon="🧪", url_path="performance"),
]
nav = st.navigation(pages)

with st.sidebar:
    st.divider()
    st.markdown("**RetailIQ**")
    st.caption("Visual search and demand forecasting")
    chroma = "FAISS + Chroma" if (ARTIFACTS / "chroma").exists() else "FAISS"
    st.markdown(
        f"- Embedder: `{svc.meta['embedder']}`\n- Products: `{svc.meta.get('n_indexed', '?')}`\n"
        f"- Index: `{chroma}`\n- Data: `{'synthetic demo' if synthetic else 'real photos'}`"
    )

nav.run()
