"""Historical market data loader, corporate-action scanner, and NIFTY50_EW benchmark builder.

Reads exclusively from read-only market_data.db and stores quality flags and
benchmark series in bullradar_quantlab.db.
"""

from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple
import numpy as np
import pandas as pd

from config.settings import (
    DEFAULT_BENCHMARK_SYMBOL,
    DEFAULT_MIN_HISTORY_DAYS,
    DEFAULT_SPIKE_EXCLUSION_WINDOW,
    DEFAULT_SPIKE_THRESHOLD_PCT,
    DEFAULT_WARMUP_DAYS,
)
from database.connection import market_db_session, quantlab_db_session


def get_universe_symbols(
    mode: str = "full",
    sectors: Optional[Sequence[str]] = None,
    industries: Optional[Sequence[str]] = None,
    custom_symbols: Optional[Sequence[str]] = None,
    min_history_days: int = DEFAULT_MIN_HISTORY_DAYS,
    only_fno: bool = False,
    cap_tiers: Optional[Sequence[str]] = None,
    market_db_path: Optional[Path] = None,
) -> List[str]:
    """Return sorted list of NSE symbols matching the selected universe filter."""
    with market_db_session(market_db_path) as conn:
        base_symbols: List[str] = []
        if mode == "individual" or mode == "custom":
            syms = sorted({s.strip().upper() for s in (custom_symbols or []) if s and s.strip()})
            if not syms:
                return []
            placeholders = ",".join("?" for _ in syms)
            rows = conn.execute(
                f"""
                SELECT symbol, COUNT(*) AS cnt
                FROM daily_price_history
                WHERE symbol IN ({placeholders})
                GROUP BY symbol
                HAVING cnt >= ?
                ORDER BY symbol
                """,
                (*syms, min_history_days),
            ).fetchall()
            base_symbols = [r["symbol"] for r in rows]

        elif mode == "sector" and sectors:
            sec_list = [s.strip().upper() for s in sectors if s and s.strip()]
            placeholders = ",".join("?" for _ in sec_list)
            rows = conn.execute(
                f"""
                SELECT d.symbol, COUNT(*) AS cnt
                FROM daily_price_history d
                JOIN sector_index_map m ON d.symbol = m.symbol
                WHERE UPPER(m.sector) IN ({placeholders})
                GROUP BY d.symbol
                HAVING cnt >= ?
                ORDER BY d.symbol
                """,
                (*sec_list, min_history_days),
            ).fetchall()
            base_symbols = [r["symbol"] for r in rows]

        elif mode == "industry" and industries:
            ind_list = [i.strip() for i in industries if i and i.strip()]
            placeholders = ",".join("?" for _ in ind_list)
            rows = conn.execute(
                f"""
                SELECT d.symbol, COUNT(*) AS cnt
                FROM daily_price_history d
                JOIN security_master sm ON d.symbol = sm.nse_symbol
                WHERE sm.eulerpool_industry IN ({placeholders})
                GROUP BY d.symbol
                HAVING cnt >= ?
                ORDER BY d.symbol
                """,
                (*ind_list, min_history_days),
            ).fetchall()
            base_symbols = [r["symbol"] for r in rows]

        else:
            # Default: full universe meeting minimum history requirement
            rows = conn.execute(
                """
                SELECT symbol, COUNT(*) AS cnt
                FROM daily_price_history
                GROUP BY symbol
                HAVING cnt >= ?
                ORDER BY symbol
                """,
                (min_history_days,),
            ).fetchall()
            base_symbols = [r["symbol"] for r in rows]

        if not base_symbols:
            return []

        if only_fno:
            fno_rows = conn.execute(
                "SELECT nse_symbol FROM security_master WHERE is_fno IN ('1', 'Y', 'TRUE')"
            ).fetchall()
            fno_set = {r["nse_symbol"] for r in fno_rows}
            base_symbols = [s for s in base_symbols if s in fno_set]

        if cap_tiers:
            tier_list = [t.strip() for t in cap_tiers if t and t.strip()]
            if tier_list:
                ph_t = ",".join("?" for _ in tier_list)
                cap_rows = conn.execute(
                    f"""
                    SELECT REPLACE(ticker, '.NS', '') AS sym
                    FROM funda_milestone_market_caps
                    WHERE milestone_date = (SELECT MAX(milestone_date) FROM funda_milestone_market_caps)
                      AND sebi_tier IN ({ph_t})
                    """,
                    tier_list,
                ).fetchall()
                cap_set = {r["sym"] for r in cap_rows}
                base_symbols = [s for s in base_symbols if s in cap_set]

        return base_symbols


def load_daily_ohlcv(
    symbols: Optional[Sequence[str]] = None,
    start_date: Optional[str] = None,
    end_date: Optional[str] = None,
    warmup_days: int = DEFAULT_WARMUP_DAYS,
    include_sector: bool = True,
    market_db_path: Optional[Path] = None,
) -> pd.DataFrame:
    """Load daily OHLCV from read-only market_data.db with chronological warm-up buffer."""
    with market_db_session(market_db_path) as conn:
        effective_start = start_date
        if start_date and warmup_days > 0:
            # Estimate calendar days for trading-day warm-up (~1.48x + buffer)
            cal_days = int(warmup_days * 1.55) + 15
            effective_start = (
                pd.Timestamp(start_date) - pd.Timedelta(days=cal_days)
            ).strftime("%Y-%m-%d")

        conditions = []
        params: List[object] = []

        if symbols is not None:
            sym_list = sorted({s.strip().upper() for s in symbols if s and s.strip()})
            if not sym_list:
                return pd.DataFrame(
                    columns=["symbol", "trade_date", "open", "high", "low", "close", "volume", "sector"]
                )
            placeholders = ",".join("?" for _ in sym_list)
            conditions.append(f"d.symbol IN ({placeholders})")
            params.extend(sym_list)

        if effective_start:
            conditions.append("d.trade_date >= ?")
            params.append(effective_start)
        if end_date:
            conditions.append("d.trade_date <= ?")
            params.append(end_date)

        where_clause = f"WHERE {' AND '.join(conditions)}" if conditions else ""

        if include_sector:
            query = f"""
                SELECT d.symbol, d.trade_date, d.open, d.high, d.low, d.close, d.volume,
                       COALESCE(sm.manual_sector, 'GENERAL') AS sector
                FROM daily_price_history d
                LEFT JOIN security_master sm ON d.symbol = sm.nse_symbol
                {where_clause}
                ORDER BY d.symbol ASC, d.trade_date ASC
            """
        else:
            query = f"""
                SELECT d.symbol, d.trade_date, d.open, d.high, d.low, d.close, d.volume
                FROM daily_price_history d
                {where_clause}
                ORDER BY d.symbol ASC, d.trade_date ASC
            """

        df = pd.read_sql_query(query, conn, params=params)
        if not df.empty:
            df["trade_date"] = pd.to_datetime(df["trade_date"])
        return df


def scan_and_store_data_quality_flags(
    spike_threshold: float = DEFAULT_SPIKE_THRESHOLD_PCT,
    min_history_days: int = DEFAULT_MIN_HISTORY_DAYS,
    market_db_path: Optional[Path] = None,
    quantlab_db_path: Optional[Path] = None,
) -> Dict[str, int]:
    """Scan market_data.db for corporate-action spikes, zero volume, and short history."""
    with market_db_session(market_db_path) as mconn:
        spike_rows = mconn.execute(
            """
            WITH ret AS (
                SELECT symbol, trade_date, close,
                       LAG(close) OVER (PARTITION BY symbol ORDER BY trade_date) AS prev_close
                FROM daily_price_history
            )
            SELECT symbol, trade_date, prev_close, close,
                   (close / prev_close - 1.0) AS daily_return
            FROM ret
            WHERE prev_close > 0
              AND (close / prev_close - 1.0 > ? OR close / prev_close - 1.0 < ?)
            ORDER BY symbol, trade_date
            """,
            (spike_threshold, -spike_threshold),
        ).fetchall()

        zero_vol_rows = mconn.execute(
            """
            SELECT symbol, trade_date, close
            FROM daily_price_history
            WHERE volume <= 0 OR volume IS NULL
            """
        ).fetchall()

        short_hist_rows = mconn.execute(
            """
            SELECT symbol, MAX(trade_date) AS last_date, COUNT(*) AS cnt
            FROM daily_price_history
            GROUP BY symbol
            HAVING cnt < ?
            """,
            (min_history_days,),
        ).fetchall()

    flags_to_insert: List[Tuple] = []
    for r in spike_rows:
        flags_to_insert.append(
            (
                r["symbol"],
                r["trade_date"],
                "CORPORATE_ACTION_SPIKE",
                float(r["daily_return"]),
                float(r["prev_close"]),
                float(r["close"]),
                f"Single-day return {r['daily_return']*100:.2f}% exceeds +/-{spike_threshold*100:.0f}%",
            )
        )
    for r in zero_vol_rows:
        flags_to_insert.append(
            (
                r["symbol"],
                r["trade_date"],
                "ZERO_VOLUME",
                None,
                None,
                float(r["close"]) if r["close"] is not None else None,
                "Zero or null daily volume",
            )
        )
    for r in short_hist_rows:
        flags_to_insert.append(
            (
                r["symbol"],
                r["last_date"],
                "SHORT_HISTORY",
                None,
                None,
                None,
                f"Only {r['cnt']} daily candles (< {min_history_days})",
            )
        )

    with quantlab_db_session(quantlab_db_path) as qconn:
        qconn.execute("DELETE FROM data_quality_flags")
        qconn.executemany(
            """
            INSERT INTO data_quality_flags (
                symbol, trade_date, flag_type, daily_return, prev_close, close, details
            ) VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            flags_to_insert,
        )

    return {
        "corporate_action_spikes": len(spike_rows),
        "zero_volume_rows": len(zero_vol_rows),
        "short_history_symbols": len(short_hist_rows),
        "total_flags": len(flags_to_insert),
    }


def get_spike_exclusion_windows(
    window_trading_days: int = DEFAULT_SPIKE_EXCLUSION_WINDOW,
    quantlab_db_path: Optional[Path] = None,
    market_db_path: Optional[Path] = None,
) -> pd.DataFrame:
    """Return DataFrame of (symbol, trade_date) within +/- window_trading_days of a spike."""
    with quantlab_db_session(quantlab_db_path) as qconn:
        spikes = qconn.execute(
            """
            SELECT symbol, trade_date
            FROM data_quality_flags
            WHERE flag_type = 'CORPORATE_ACTION_SPIKE'
            """
        ).fetchall()

    if not spikes:
        return pd.DataFrame(columns=["symbol", "trade_date"])

    spike_syms = sorted({r["symbol"] for r in spikes})
    with market_db_session(market_db_path) as mconn:
        placeholders = ",".join("?" for _ in spike_syms)
        dates_df = pd.read_sql_query(
            f"""
            SELECT symbol, trade_date
            FROM daily_price_history
            WHERE symbol IN ({placeholders})
            ORDER BY symbol, trade_date
            """,
            mconn,
            params=spike_syms,
        )

    spike_map: Dict[str, set] = {}
    for r in spikes:
        spike_map.setdefault(r["symbol"], set()).add(r["trade_date"])

    excluded_records: List[Tuple[str, str]] = []
    for sym, grp in dates_df.groupby("symbol"):
        sym_dates = grp["trade_date"].tolist()
        date_to_idx = {d: i for i, d in enumerate(sym_dates)}
        flagged_indices = set()
        for sd in spike_map.get(sym, set()):
            idx = date_to_idx.get(sd)
            if idx is not None:
                lo = max(0, idx - window_trading_days)
                hi = min(len(sym_dates) - 1, idx + window_trading_days)
                flagged_indices.update(range(lo, hi + 1))
        for i in sorted(flagged_indices):
            excluded_records.append((sym, sym_dates[i]))

    out = pd.DataFrame(excluded_records, columns=["symbol", "trade_date"])
    if not out.empty:
        out["trade_date"] = pd.to_datetime(out["trade_date"])
    return out


def build_and_store_nifty50_ew_benchmark(
    spike_threshold: float = DEFAULT_SPIKE_THRESHOLD_PCT,
    market_db_path: Optional[Path] = None,
    quantlab_db_path: Optional[Path] = None,
) -> Dict[str, object]:
    """Construct equal-weighted NIFTY50_EW daily series and store in benchmark_daily_ohlcv."""
    with market_db_session(market_db_path) as mconn:
        df = pd.read_sql_query(
            """
            SELECT d.symbol, d.trade_date, d.close
            FROM daily_price_history d
            JOIN sector_index_map m ON d.symbol = m.symbol
            WHERE m.sector = 'NIFTY50'
            ORDER BY d.symbol, d.trade_date
            """,
            mconn,
        )

    if df.empty:
        return {"rows_written": 0, "min_date": None, "max_date": None}

    df["prev_close"] = df.groupby("symbol")["close"].shift(1)
    df["ret"] = (df["close"] / df["prev_close"]) - 1.0
    # Exclude corporate-action spike days on constituents
    df.loc[df["ret"].abs() > spike_threshold, "ret"] = np.nan

    daily = (
        df.groupby("trade_date")
        .agg(
            daily_return=("ret", "mean"),
            constituents_used=("ret", "count"),
        )
        .reset_index()
        .sort_values("trade_date")
        .reset_index(drop=True)
    )
    daily["daily_return"] = daily["daily_return"].fillna(0.0)

    # Chain equal-weighted index from base 100.0
    closes = [100.0]
    for r in daily["daily_return"].iloc[1:]:
        closes.append(closes[-1] * (1.0 + float(r)))
    daily["close"] = np.round(closes, 4)

    rows = [
        (
            DEFAULT_BENCHMARK_SYMBOL,
            row["trade_date"],
            float(row["close"]),
            float(row["close"]),
            float(row["close"]),
            float(row["close"]),
            float(row["daily_return"]),
            int(row["constituents_used"]),
        )
        for _, row in daily.iterrows()
    ]

    with quantlab_db_session(quantlab_db_path) as qconn:
        qconn.execute(
            "DELETE FROM benchmark_daily_ohlcv WHERE symbol = ?",
            (DEFAULT_BENCHMARK_SYMBOL,),
        )
        qconn.executemany(
            """
            INSERT INTO benchmark_daily_ohlcv (
                symbol, trade_date, open, high, low, close, daily_return, constituents_used
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """,
            rows,
        )

    return {
        "rows_written": len(rows),
        "min_date": daily["trade_date"].iloc[0],
        "max_date": daily["trade_date"].iloc[-1],
    }
