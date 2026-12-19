"""Central paths and settings. Override the data folder with RETAILIQ_DATA."""

import os
from pathlib import Path

PACKAGE_DIR = Path(__file__).resolve().parent
DATA = Path(os.getenv("RETAILIQ_DATA", Path.cwd() / "data"))  # created in the folder you run from
DB_PATH = DATA / "retailiq.db"
IMG_DIR = DATA / "images"
ARTIFACTS = DATA / "artifacts"
SQL_DIR = PACKAGE_DIR / "sql"

HORIZONS = (1, 2, 3, 4)  # forecast weeks ahead
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "llama3.2:3b")
CLIP_MODEL = os.getenv("CLIP_MODEL", "openai/clip-vit-base-patch32")


def ensure_dirs() -> None:
    for p in (DATA, IMG_DIR, ARTIFACTS):
        p.mkdir(parents=True, exist_ok=True)
