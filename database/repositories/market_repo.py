"""Read-only repository for inspecting market_data.db (copied BullRadar data)."""

from pathlib import Path
from typing import Any, Dict, List, Optional

from database.connection import market_db_session


def get_market_data_summary(db_path: Optional[Path] = None) -> Dict[str, Any]:
    """Return high-level coverage statistics from the read-only market database."""
    with market_db_session(db_path) as conn:
        daily = conn.execute(
            """
            SELECT COUNT(*) AS row_count,
                   COUNT(DISTINCT symbol) AS symbol_count,
                   MIN(trade_date) AS min_date,
                   MAX(trade_date) AS max_date
            FROM daily_price_history
            """
        ).fetchone()
        weekly = conn.execute(
            """
            SELECT COUNT(*) AS row_count,
                   COUNT(DISTINCT symbol) AS symbol_count,
                   MIN(week_date) AS min_date,
                   MAX(week_date) AS max_date
            FROM price_history
            """
        ).fetchone()
        sec_cnt = conn.execute("SELECT COUNT(*) AS cnt FROM security_master").fetchone()["cnt"]
        sector_cnt = conn.execute("SELECT COUNT(DISTINCT sector) AS cnt FROM sector_index_map").fetchone()["cnt"]
        return {
            "security_master_count": sec_cnt,
            "sector_count": sector_cnt,
            "daily_rows": daily["row_count"],
            "daily_symbols": daily["symbol_count"],
            "daily_min_date": daily["min_date"],
            "daily_max_date": daily["max_date"],
            "weekly_rows": weekly["row_count"],
            "weekly_symbols": weekly["symbol_count"],
            "weekly_min_date": weekly["min_date"],
            "weekly_max_date": weekly["max_date"],
        }


def list_sectors(db_path: Optional[Path] = None) -> List[Dict[str, Any]]:
    """Return sectors and constituent counts from sector_index_map."""
    with market_db_session(db_path) as conn:
        rows = conn.execute(
            """
            SELECT m.sector,
                   COALESCE(n.sector_name, m.sector) AS sector_name,
                   COUNT(DISTINCT m.symbol) AS stock_count
            FROM sector_index_map m
            LEFT JOIN sector_name_mapping n ON m.sector = n.sector_symbol
            GROUP BY m.sector, n.sector_name
            ORDER BY stock_count DESC, m.sector ASC
            """
        ).fetchall()
        return [dict(r) for r in rows]
