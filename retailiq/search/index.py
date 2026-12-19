"""FAISS (fast exact search) and ChromaDB (metadata-filtered search) behind one small API."""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np


class FaissIndex:
    def __init__(self, dim: int):
        import faiss

        self.faiss = faiss
        self.index = faiss.IndexFlatIP(dim)  # inner product == cosine for L2-normalised vectors
        self.ids = np.zeros(0, dtype=np.int64)

    def add(self, ids, vecs: np.ndarray) -> None:
        self.index.add(np.ascontiguousarray(vecs, dtype="float32"))
        self.ids = np.concatenate([self.ids, np.asarray(ids, dtype=np.int64)])

    def search(self, vec: np.ndarray, k: int = 10) -> list[tuple[int, float]]:
        k = min(k, len(self.ids))
        scores, idx = self.index.search(np.ascontiguousarray(vec.reshape(1, -1), dtype="float32"), k)
        return [(int(self.ids[i]), float(s)) for i, s in zip(idx[0], scores[0], strict=False) if i >= 0]

    def save(self, folder: Path) -> None:
        folder.mkdir(parents=True, exist_ok=True)
        self.faiss.write_index(self.index, str(folder / "index.faiss"))
        np.save(folder / "ids.npy", self.ids)

    @classmethod
    def load(cls, folder: Path) -> FaissIndex:
        import faiss

        index = faiss.read_index(str(folder / "index.faiss"))
        obj = cls(index.d)
        obj.index, obj.ids = index, np.load(folder / "ids.npy")
        return obj


def build_where(filters: dict | None) -> dict | None:
    """Translate {'max_price':1500,'color':'blue'} into a Chroma `where` clause."""
    conds = []
    if filters:
        if filters.get("max_price") is not None:
            conds.append({"price": {"$lte": float(filters["max_price"])}})
        for key in ("color", "category", "pattern"):
            if filters.get(key):
                conds.append({key: {"$eq": filters[key]}})
    if not conds:
        return None
    return conds[0] if len(conds) == 1 else {"$and": conds}


class ChromaStore:
    def __init__(self, path: Path, name: str = "products"):
        import chromadb

        self.col = chromadb.PersistentClient(path=str(path)).get_or_create_collection(
            name, metadata={"hnsw:space": "cosine"}
        )

    def add(self, ids, vecs: np.ndarray, metadatas: list[dict], chunk: int = 1000) -> None:
        for i in range(0, len(ids), chunk):
            self.col.upsert(
                ids=[str(x) for x in ids[i : i + chunk]],
                embeddings=vecs[i : i + chunk].tolist(),
                metadatas=metadatas[i : i + chunk],
            )

    def search(self, vec: np.ndarray, k: int = 10, filters: dict | None = None) -> list[tuple[int, float]]:
        res = self.col.query(query_embeddings=[vec.tolist()], n_results=k, where=build_where(filters))
        return [(int(i), 1.0 - float(d)) for i, d in zip(res["ids"][0], res["distances"][0], strict=False)]

    @classmethod
    def try_open(cls, path: Path):
        try:
            return cls(path) if path.exists() else None
        except Exception:
            return None


def compare_latency(
    faiss_idx: FaissIndex, chroma: ChromaStore | None, queries: np.ndarray, k: int = 10
) -> dict:
    """Mean per-query latency in ms (README table: FAISS vs Chroma)."""
    out = {}
    t = time.perf_counter()
    for q in queries:
        faiss_idx.search(q, k)
    out["faiss_ms"] = (time.perf_counter() - t) / len(queries) * 1000
    if chroma is not None:
        t = time.perf_counter()
        for q in queries:
            chroma.search(q, k)
        out["chroma_ms"] = (time.perf_counter() - t) / len(queries) * 1000
    return out
