"""Run quality checks + colour extraction for every product and store the results."""

import cv2

from ..db import read_sql
from .colors import cluster_colors, dominant_color_hex
from .quality import quality_metrics


def enrich_products(conn, n_color_clusters: int = 8) -> int:
    df = read_sql("SELECT product_id, image_path FROM products", conn)
    hexes = []
    for r in df.itertuples():
        q = quality_metrics(r.image_path)
        img = cv2.imread(r.image_path)
        hx = dominant_color_hex(img) if img is not None else "#808080"
        hexes.append(hx)
        conn.execute(
            "UPDATE products SET blur_score=?, brightness=?, passed_qc=?, dominant_hex=? WHERE product_id=?",
            (q["blur_score"], q["brightness"], q["passed_qc"], hx, r.product_id),
        )
    clusters = cluster_colors(hexes, k=n_color_clusters)
    conn.executemany(
        "UPDATE products SET color_cluster=? WHERE product_id=?",
        [(int(c), int(pid)) for c, pid in zip(clusters, df.product_id, strict=False)],
    )
    conn.commit()
    return len(df)
