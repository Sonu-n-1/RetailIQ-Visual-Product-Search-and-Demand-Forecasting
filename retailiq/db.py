import sqlite3
from pathlib import Path

import pandas as pd

from .config import DB_PATH, SQL_DIR


def connect(path: Path | str | None = None, check_same_thread: bool = False) -> sqlite3.Connection:
    return sqlite3.connect(str(path or DB_PATH), check_same_thread=check_same_thread)


def init_db(conn: sqlite3.Connection) -> None:
    conn.executescript((SQL_DIR / "schema.sql").read_text())
    conn.commit()


def read_sql(query: str, conn: sqlite3.Connection, params=None) -> pd.DataFrame:
    return pd.read_sql_query(query, conn, params=params)
