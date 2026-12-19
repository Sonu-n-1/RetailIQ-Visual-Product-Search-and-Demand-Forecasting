import numpy as np
import pandas as pd
from PIL import Image

from retailiq.forecast.features import FEATURES, load_features, split_train_test
from retailiq.forecast.metrics import wape
from retailiq.vision.quality import passes_qc, quality_metrics


def test_data_and_qc(built):
    conn, _ = built
    p = pd.read_sql_query("SELECT * FROM products", conn)
    assert len(p) == 60 and p.passed_qc.mean() > 0.9
    assert p.dominant_hex.str.match(r"^#[0-9a-f]{6}$").all()
    assert p.color_cluster.notna().all()


def test_blur_detected(built, tmp_path):
    conn, _ = built
    path = pd.read_sql_query("SELECT image_path FROM products LIMIT 1", conn).image_path[0]
    sharp = quality_metrics(path)["blur_score"]
    Image.open(path).resize((8, 8)).resize((128, 128)).save(tmp_path / "blur.png")
    assert quality_metrics(tmp_path / "blur.png")["blur_score"] < sharp
    assert not passes_qc(1.0, 120)


def test_sql_features_no_leakage(built):
    conn, _ = built
    df = load_features(conn, horizon=4)
    assert set(FEATURES) <= set(df.columns)
    train, test = split_train_test(df, horizon=4, test_weeks=10)
    # the last training row's target week must precede the first test week
    assert train.week_start.max() + pd.Timedelta(weeks=4) <= test.week_start.min()
    # SQL LAG check against pandas
    one = df[df.product_id == df.product_id.iloc[0]].sort_values("week_start")
    assert np.allclose(one.lag_1.iloc[5], one.lag_0.iloc[4])


def test_forecast_beats_naive(built):
    _, report = built
    assert report[1]["wape_improvement_vs_naive"] > 0
    assert (built[0].execute("SELECT COUNT(*) FROM forecasts").fetchone()[0]) == 60 * 2


def test_search_finds_same_attributes(built):
    from retailiq.search.evaluate import evaluate_search
    from retailiq.service import RetailIQ

    conn, _ = built
    svc = RetailIQ(conn)
    m = evaluate_search(svc.embedder, svc.faiss, svc.products.reset_index(drop=True), n_queries=40)
    assert m["category_precision@1"] > 0.8
    assert m["hit_attr@10"] > 0.7
    res = svc.search_text("blue dress", 5, {"max_price": 4000})
    assert len(res) <= 5 and all(r["price"] <= 4000 for r in res)


def test_api(built):
    from fastapi.testclient import TestClient

    from retailiq.api import main
    from retailiq.service import RetailIQ

    conn, _ = built
    main.svc.cache_clear()
    main.svc = lambda: RetailIQ(conn)
    c = TestClient(main.app)
    assert c.get("/health").json() == {"status": "ok"}
    assert len(c.get("/search/text", params={"q": "red shoes", "k": 3}).json()) == 3
    path = pd.read_sql_query("SELECT image_path FROM products LIMIT 1", conn).image_path[0]
    with open(path, "rb") as f:
        r = c.post("/search/image", files={"file": ("x.png", f, "image/png")}, params={"k": 4})
    assert r.status_code == 200 and len(r.json()) == 4
    fc = c.get("/forecast/1").json()
    assert len(fc["forecast"]) == 2 and len(fc["history"]) == 26
    assert c.get("/forecast/9999").status_code == 404
    assert c.get("/risk", params={"n": 5}).json()
    assert c.get("/restock-summary").json()["source"] in ("llm", "template")
    assert wape([1, 2], [1, 2]) == 0


def test_has_forecasts_flag(built):
    from retailiq.service import RetailIQ

    conn, _ = built
    assert RetailIQ(conn).has_forecasts() is True
