import numpy as np
import pandas as pd

from retailiq import db
from retailiq.data.fashion_dataset import load_fashion
from retailiq.data.synthetic import COLORS, draw_product
from retailiq.vision.enrich import enrich_products


def make_fake_kaggle(root, n=48):
    """Same layout as Kaggle 'Fashion Product Images (Small)': styles.csv + images/<id>.jpg"""
    (root / "images").mkdir(parents=True)
    rng = np.random.default_rng(0)
    rows = []
    for i in range(n):
        art = ["Tshirts", "Shoes", "Handbags"][i % 3]
        draw_product(["shirt", "shoes", "bag"][i % 3], list(COLORS)[i % 8], "solid", rng).save(
            root / "images" / f"{1000 + i}.jpg"
        )
        rows.append(
            dict(
                id=1000 + i,
                gender="Women",
                masterCategory="Apparel",
                subCategory="x",
                articleType=art,
                baseColour=["Navy Blue", "Red", "Black"][i % 3],
                season=["Summer", "Winter", "Fall"][i % 3],
                year=2012,
                usage="Casual",
                productDisplayName=f"Brand {art} {i}",
            )
        )
    rows.append(
        dict(
            id=9999,
            gender="Men",
            masterCategory="Apparel",
            subCategory="x",
            articleType="Tshirts",
            baseColour="Red",
            season="Summer",
            year=2012,
            usage="Casual",
            productDisplayName="Missing image item",
        )
    )
    pd.DataFrame(rows).to_csv(root / "styles.csv", index=False)


def test_load_fashion(tmp_path):
    make_fake_kaggle(tmp_path / "ds")
    conn = db.connect(tmp_path / "t.db")
    db.init_db(conn)
    info = load_fashion(conn, tmp_path / "ds", n_items=100, n_weeks=30)
    assert info["products"] == 48 and info["categories"] == 3  # row with a missing image is skipped
    p = pd.read_sql_query("SELECT * FROM products", conn)
    assert set(p.color) == {"navy blue", "red", "black"} and (p.price > 0).all()
    assert conn.execute("SELECT COUNT(*) FROM sales").fetchone()[0] == 48 * 30
    assert enrich_products(conn) == 48
    assert pd.read_sql_query("SELECT passed_qc FROM products", conn).passed_qc.mean() > 0.9


def test_locate_accepts_folder_or_csv_path(tmp_path):
    import pytest

    from retailiq.data.fashion_dataset import _locate

    make_fake_kaggle(tmp_path / "ds")
    for given in (tmp_path / "ds", tmp_path / "ds" / "styles.csv", tmp_path):
        csv, images = _locate(given)
        assert csv.name == "styles.csv" and images.name == "images"
    (tmp_path / "only").mkdir()
    (tmp_path / "only" / "styles.csv").write_text((tmp_path / "ds" / "styles.csv").read_text())
    with pytest.raises(FileNotFoundError, match="no folder of .jpg"):
        _locate(tmp_path / "only" / "styles.csv")
