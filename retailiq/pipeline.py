"""End-to-end build:  retailiq build --n-products 300 --embedder auto"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import os
from pathlib import Path

os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")  # quieter Windows output
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
os.environ.setdefault("TF_ENABLE_ONEDNN_OPTS", "0")

import numpy as np
from PIL import Image

from . import db
from .config import ARTIFACTS, DATA, ensure_dirs
from .data import synthetic
from .data.fashion_dataset import load_fashion
from .forecast import models
from .search.embedder import get_embedder
from .search.evaluate import evaluate_search
from .search.index import ChromaStore, FaissIndex, compare_latency
from .vision.enrich import enrich_products

log = logging.getLogger("retailiq")


def embed_with_cache(embedder, image_paths: list[str], batch: int = 64) -> np.ndarray:
    """Embed images, reusing vectors from earlier builds (keyed by file content hash)."""
    cache_file = ARTIFACTS / f"embed_cache_{embedder.name}.npz"
    cache: dict[str, np.ndarray] = {}
    if cache_file.exists():
        with np.load(cache_file) as z:
            cache = dict(zip(z["keys"].tolist(), z["vecs"], strict=True))
    keys = [hashlib.md5(Path(p).read_bytes()).hexdigest() for p in image_paths]
    todo = [i for i, k in enumerate(keys) if k not in cache]
    log.info("   embeddings: %d cached, %d to compute", len(keys) - len(todo), len(todo))
    steps = range(0, len(todo), batch)
    for start in _progress(steps, "embedding"):
        idx = todo[start : start + batch]
        vecs = embedder.embed_images([Image.open(image_paths[i]) for i in idx])
        for i, v in zip(idx, vecs, strict=True):
            cache[keys[i]] = v
    if todo:
        ARTIFACTS.mkdir(parents=True, exist_ok=True)
        np.savez(cache_file, keys=np.array(list(cache)), vecs=np.stack(list(cache.values())))
    return np.stack([cache[k] for k in keys]).astype("float32")


def _progress(iterable, desc: str):
    try:
        from tqdm import tqdm

        return tqdm(iterable, desc=desc, unit="batch")
    except ImportError:
        return iterable


def build_search(conn, embedder_kind: str = "auto", source: str = "synthetic") -> dict:
    prods = db.read_sql("SELECT * FROM products WHERE passed_qc = 1", conn)
    embedder = get_embedder(embedder_kind)
    vecs = embed_with_cache(embedder, prods.image_path.tolist())
    index = FaissIndex(vecs.shape[1])
    index.add(prods.product_id.values, vecs)
    index.save(ARTIFACTS / "faiss")
    np.save(ARTIFACTS / "embeddings.npy", vecs)

    chroma = None
    try:
        chroma = ChromaStore(ARTIFACTS / "chroma")
        meta = prods[["category", "color", "pattern", "price"]].to_dict("records")
        chroma.add(prods.product_id.values, vecs, meta)
    except Exception as e:
        log.warning("ChromaDB not available (%s); FAISS-only mode.", e)

    (ARTIFACTS / "meta.json").write_text(
        json.dumps({"embedder": embedder.name, "n_indexed": len(prods), "source": source})
    )
    metrics = evaluate_search(embedder, index, prods)
    metrics["latency"] = compare_latency(index, chroma, vecs[:50])
    metrics["embedder"] = embedder.name
    (ARTIFACTS / "search_metrics.json").write_text(json.dumps(metrics, indent=2))
    return metrics


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    for noisy in ("httpx", "httpcore", "huggingface_hub", "urllib3", "faiss", "faiss.loader"):
        logging.getLogger(noisy).setLevel(logging.WARNING)
    ap = argparse.ArgumentParser(prog="retailiq")
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build", help="generate data, index images, train forecasters")
    b.add_argument("--n-products", type=int, default=300)
    b.add_argument("--n-weeks", type=int, default=104)
    b.add_argument("--embedder", choices=["auto", "clip", "histogram"], default="auto")
    b.add_argument("--n-iter", type=int, default=6, help="random-search iterations per model")
    b.add_argument(
        "--source",
        choices=["synthetic", "fashion"],
        default="synthetic",
        help="fashion = real photos from the Kaggle 'Fashion Product Images (Small)' dataset",
    )
    b.add_argument(
        "--dataset-dir",
        help="folder with styles.csv and images/ (for --source fashion). Default: data/fashion_subset",
    )
    b.add_argument(
        "--models",
        default="hgb",
        help="comma list from: hgb (fast, default), rf (slower), lgbm (needs lightgbm)",
    )
    b.add_argument("--skip-forecast", action="store_true")
    b.add_argument("--lstm", action="store_true", help="also train the TensorFlow LSTM (needs tensorflow)")
    b.add_argument("--no-mlflow", action="store_true")
    f = sub.add_parser(
        "fetch-fashion", help="fast download of N real product photos (no full Kaggle download)"
    )
    f.add_argument("--n-items", type=int, default=1500)
    f.add_argument("--out", default=None, help="output folder (default: data/fashion_subset)")
    args = ap.parse_args()

    if args.cmd == "fetch-fashion":
        from .data.fashion_fetch import fetch_fashion_subset

        out = Path(args.out) if args.out else DATA / "fashion_subset"
        ensure_dirs()
        log.info("Streaming %d products from Hugging Face into %s ...", args.n_items, out)
        log.info(
            "Done: %d products. Next: retailiq build --source fashion",
            fetch_fashion_subset(args.n_items, out),
        )
        return

    ensure_dirs()
    if (DATA / "retailiq.db").exists():
        (DATA / "retailiq.db").unlink()
    conn = db.connect()
    db.init_db(conn)
    if args.source == "fashion":
        dataset_dir = args.dataset_dir or DATA / "fashion_subset"
        if not Path(dataset_dir).exists():
            ap.error(f"{dataset_dir} not found. Run `retailiq fetch-fashion` first, or pass --dataset-dir.")
        log.info(
            "1/4 loading real fashion photos: %s",
            load_fashion(conn, dataset_dir, args.n_products, args.n_weeks),
        )
    else:
        log.info(
            "1/4 generating synthetic catalogue: %s", synthetic.generate(conn, args.n_products, args.n_weeks)
        )
    log.info("2/4 OpenCV quality + colour enrichment: %d products", enrich_products(conn))
    log.info("3/4 embedding + indexing: %s", build_search(conn, args.embedder, source=args.source))
    if not args.skip_forecast:
        report = models.train_all(
            conn,
            n_iter=args.n_iter,
            use_mlflow=not args.no_mlflow,
            kinds=[m for m in args.models.split(",") if m in models.SEARCH_SPACES],
        )
        models.predict_next(conn)
        for h, r in report.items():
            log.info(
                "4/4 horizon %s: best=%s  WAPE improvement vs naive=%.1f%%",
                h,
                r["best"],
                100 * r["wape_improvement_vs_naive"],
            )
        if args.lstm:
            from .forecast.lstm import train_lstm

            m = train_lstm(conn, horizon=1)
            (ARTIFACTS / "lstm_metrics.json").write_text(json.dumps(m, indent=2))
            log.info("LSTM (h=1): %s", m)
    log.info("Done. Run:  uvicorn retailiq.api.main:app --reload   and   streamlit run app/streamlit_app.py")


if __name__ == "__main__":
    main()
