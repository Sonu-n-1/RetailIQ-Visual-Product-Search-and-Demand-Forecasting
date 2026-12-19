import numpy as np
import pandas as pd
import pytest

from retailiq import pipeline
from retailiq.data.fashion_dataset import load_fashion
from retailiq.data.fashion_fetch import fetch_fashion_subset
from retailiq.data.synthetic import draw_product
from retailiq.search.embedder import HistogramEmbedder


def fake_rows(n):
    rng = np.random.default_rng(0)
    for i in range(n):
        yield {
            "id": 500 + i,
            "gender": "Women",
            "masterCategory": "Apparel",
            "subCategory": "x",
            "articleType": ["Tshirts", "Shoes"][i % 2],
            "baseColour": ["Red", "Blue"][i % 2],
            "season": "Summer",
            "year": 2012,
            "usage": "Casual",
            "productDisplayName": f"Item {i}",
            "image": draw_product(["shirt", "shoes"][i % 2], ["red", "blue"][i % 2], "solid", rng),
        }


def test_fetch_subset_writes_loader_compatible_layout(tmp_path):
    n = fetch_fashion_subset(10, tmp_path / "subset", rows=fake_rows(50))
    assert n == 10
    assert len(list((tmp_path / "subset" / "images").glob("*.jpg"))) == 10
    assert len(pd.read_csv(tmp_path / "subset" / "styles.csv")) == 10

    from retailiq import db

    conn = db.connect(tmp_path / "t.db")
    db.init_db(conn)
    info = load_fashion(conn, tmp_path / "subset", n_items=100, n_weeks=20)
    assert info["products"] == 10


def test_fetch_rejects_unexpected_format(tmp_path):
    with pytest.raises(ValueError, match="Unexpected dataset format"):
        fetch_fashion_subset(1, tmp_path, rows=[{"foo": 1}])


def test_embedding_cache_reuses_vectors(tmp_path, monkeypatch):
    monkeypatch.setattr(pipeline, "ARTIFACTS", tmp_path)
    rng = np.random.default_rng(1)
    paths = []
    for i in range(6):
        p = tmp_path / f"{i}.png"
        draw_product("dress", "red", "solid", rng).save(p)
        paths.append(str(p))

    class Counting(HistogramEmbedder):
        calls = 0

        def embed_images(self, images, batch_size=64):
            Counting.calls += len(images)
            return super().embed_images(images)

    emb = Counting()
    first = pipeline.embed_with_cache(emb, paths)
    assert Counting.calls == 6
    second = pipeline.embed_with_cache(emb, paths)
    assert Counting.calls == 6  # nothing recomputed
    assert np.allclose(first, second)
