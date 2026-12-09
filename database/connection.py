"""Database connection utilities for BullRadar Quant Model Lab.

Strictly isolates read-only market data (market_data.db) from read-write
Quant Lab experiment/ML/backtest storage (bullradar_quantlab.db).
"""

from contextlib import contextmanager
from pathlib import Path
import sqlite3
from typing import Iterator, Optional

from config.settings import MARKET_DB_PATH, QUANTLAB_DB_PATH


def get_market_db(db_path: Optional[Path] = None) -> sqlite3.Connection:
    """Open the copied BullRadar market database in strict read-only mode."""
    target = Path(db_path or MARKET_DB_PATH).resolve()
    if not target.exists():
        raise FileNotFoundError(f"Market database not found at: {target}")
    uri = f"file:{target}?mode=ro"
    conn = sqlite3.connect(uri, uri=True, check_same_thread=False)
    conn.row_factory = sqlite3.Row
    return conn


def get_quantlab_db(db_path: Optional[Path] = None) -> sqlite3.Connection:
    """Open the Quant Lab SQLite database with foreign keys and WAL enabled."""
    target = Path(db_path or QUANTLAB_DB_PATH).resolve()
    target.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(target), check_same_thread=False)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON;")
    conn.execute("PRAGMA journal_mode = WAL;")
    return conn


@contextmanager
def market_db_session(db_path: Optional[Path] = None) -> Iterator[sqlite3.Connection]:
    """Context manager yielding a read-only market database connection."""
    conn = get_market_db(db_path)
    try:
        yield conn
    finally:
        conn.close()


@contextmanager
def quantlab_db_session(db_path: Optional[Path] = None) -> Iterator[sqlite3.Connection]:
    """Context manager yielding a transactional Quant Lab database connection."""
    conn = get_quantlab_db(db_path)
    try:
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()
