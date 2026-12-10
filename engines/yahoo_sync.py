"""Yahoo Finance market data & indicator updater and Market-Cap NIFTY sector builder.

Writes into existing BullRadar tables in market_data.db without altering any schema
or adding new indicator columns.
"""

from pathlib import Path
import sqlite3
from typing import Any, Dict, List, Optional, Sequence
import numpy as np
import pandas as pd

from config.settings import MARKET_DB_PATH
from engines.indicator_engine import compute_daily_indicators, compute_weekly_indicators_from_daily
from engines.progress import ProgressCallback, emit_progress


def _open_rw_market_db(market_db_path: Optional[Path] = None) -> sqlite3.Connection:
    path = Path(market_db_path or MARKET_DB_PATH)
    conn = sqlite3.connect(str(path), timeout=30.0)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=WAL")
    return conn


def build_market_cap_nifty_sector(
    sector_code: str = "NIFTY_MCAP50",
    top_n: int = 50,
    market_db_path: Optional[Path] = None,
) -> Dict[str, Any]:
    """Construct a market-cap-weighted NIFTY sector in sector_index_map & sector_name_mapping."""
    conn = _open_rw_market_db(market_db_path)
    try:
        latest_row = conn.execute(
            "SELECT MAX(milestone_date) AS max_d FROM funda_milestone_market_caps"
        ).fetchone()
        if not latest_row or not latest_row["max_d"]:
            raise ValueError("No market-cap records found in funda_milestone_market_caps.")
        latest_date = latest_row["max_d"]

        rows = conn.execute(
            """
            SELECT REPLACE(f.ticker, '.NS', '') AS symbol,
                   f.market_cap_cr
            FROM funda_milestone_market_caps f
            WHERE f.milestone_date = ?
              AND f.market_cap_cr IS NOT NULL
              AND f.market_cap_cr > 0
              AND EXISTS (
                  SELECT 1 FROM daily_price_history d
                  WHERE d.symbol = REPLACE(f.ticker, '.NS', '')
              )
            ORDER BY f.market_cap_cr DESC
            LIMIT ?
            """,
            (latest_date, int(top_n)),
        ).fetchall()
        if not rows:
            raise ValueError("No matching symbols with market-cap and daily OHLCV data.")

        total_mcap = sum(float(r["market_cap_cr"]) for r in rows)
        conn.execute("DELETE FROM sector_index_map WHERE sector = ?", (sector_code,))
        conn.executemany(
            """
            INSERT INTO sector_index_map (symbol, sector, exchange, weight, is_derivative, lot_size)
            VALUES (?, ?, 'NSE', ?, 0, 1.0)
            """,
            [
                (r["symbol"], sector_code, float(r["market_cap_cr"]) / total_mcap)
                for r in rows
            ],
        )
        conn.execute(
            """
            INSERT INTO sector_name_mapping (sector_symbol, sector_name, display_order, updated_at)
            VALUES (?, ?, 0, datetime('now'))
            ON CONFLICT(sector_symbol) DO UPDATE SET
                sector_name = excluded.sector_name,
                updated_at = datetime('now')
            """,
            (sector_code, f"NIFTY Top {int(top_n)} by Market Cap ({latest_date})"),
        )
        conn.commit()
        return {
            "sector_code": sector_code,
            "milestone_date": latest_date,
            "constituents": len(rows),
            "top_symbol": rows[0]["symbol"],
            "top_weight_pct": round(float(rows[0]["market_cap_cr"]) / total_mcap * 100.0, 2),
        }
    finally:
        conn.close()


def _resolve_yf_mapping(
    conn: sqlite3.Connection,
    symbols: Optional[Sequence[str]] = None,
    sector: Optional[str] = None,
) -> Dict[str, str]:
    """Return {nse_symbol: yf_symbol} mapping from security_master."""
    if symbols:
        syms = sorted({s.strip().upper() for s in symbols if s and s.strip()})
        ph = ",".join("?" for _ in syms)
        rows = conn.execute(
            f"""
            SELECT nse_symbol, COALESCE(NULLIF(yf_symbol, ''), nse_symbol || '.NS') AS yf_sym
            FROM security_master
            WHERE nse_symbol IN ({ph})
            """,
            syms,
        ).fetchall()
        found = {r["nse_symbol"]: r["yf_sym"] for r in rows}
        for s in syms:
            if s not in found:
                found[s] = f"{s}.NS"
        return found

    if sector:
        rows = conn.execute(
            """
            SELECT m.symbol AS nse_symbol,
                   COALESCE(NULLIF(sm.yf_symbol, ''), m.symbol || '.NS') AS yf_sym
            FROM sector_index_map m
            LEFT JOIN security_master sm ON m.symbol = sm.nse_symbol
            WHERE UPPER(m.sector) = UPPER(?)
            ORDER BY m.symbol
            """,
            (sector,),
        ).fetchall()
        return {r["nse_symbol"]: r["yf_sym"] for r in rows}

    rows = conn.execute(
        """
        SELECT nse_symbol, COALESCE(NULLIF(yf_symbol, ''), nse_symbol || '.NS') AS yf_sym
        FROM security_master
        WHERE is_active = 'Y' OR is_active = '1' OR is_active IS NULL
        ORDER BY nse_symbol
        """
    ).fetchall()
    return {r["nse_symbol"]: r["yf_sym"] for r in rows}


def update_market_data_from_yfinance(
    start_date: str,
    end_date: str,
    symbols: Optional[Sequence[str]] = None,
    sector: Optional[str] = None,
    update_indicators: bool = True,
    batch_size: int = 50,
    market_db_path: Optional[Path] = None,
    progress_cb: ProgressCallback = None,
) -> Dict[str, Any]:
    """Download OHLCV from Yahoo Finance and upsert into market_data.db tables."""
    import yfinance as yf

    emit_progress(progress_cb, 0.05, "Resolving NSE -> Yahoo Finance symbol mapping...")
    conn = _open_rw_market_db(market_db_path)
    try:
        sym_map = _resolve_yf_mapping(conn, symbols=symbols, sector=sector)
        if not sym_map:
            raise ValueError("No symbols resolved for Yahoo Finance update.")

        nse_by_yf = {v: k for k, v in sym_map.items()}
        yf_list = list(sym_map.values())
        end_exclusive = (pd.Timestamp(end_date) + pd.Timedelta(days=1)).strftime("%Y-%m-%d")

        daily_rows_written = 0
        updated_symbols: set[str] = set()
        total_batches = max(1, (len(yf_list) + batch_size - 1) // batch_size)

        for b_idx in range(total_batches):
            batch = yf_list[b_idx * batch_size : (b_idx + 1) * batch_size]
            emit_progress(
                progress_cb,
                0.08 + 0.50 * ((b_idx + 1) / total_batches),
                f"Downloading Yahoo Finance batch {b_idx + 1}/{total_batches} ({len(batch)} tickers)...",
            )
            data = yf.download(
                tickers=batch,
                start=start_date,
                end=end_exclusive,
                group_by="ticker",
                auto_adjust=False,
                threads=True,
                progress=False,
            )
            if data is None or data.empty:
                continue

            to_upsert: List[tuple] = []
            if len(batch) == 1 and not isinstance(data.columns, pd.MultiIndex):
                ticker = batch[0]
                nse_sym = nse_by_yf.get(ticker, ticker.replace(".NS", ""))
                sub = data.dropna(subset=["Close"]).reset_index()
                date_col = "Date" if "Date" in sub.columns else sub.columns[0]
                for r in sub.itertuples(index=False):
                    dt_str = pd.Timestamp(getattr(r, date_col)).strftime("%Y-%m-%d")
                    if dt_str < start_date or dt_str > end_date:
                        continue
                    to_upsert.append((
                        nse_sym,
                        dt_str,
                        float(r.Open) if pd.notna(r.Open) else float(r.Close),
                        float(r.High) if pd.notna(r.High) else float(r.Close),
                        float(r.Low) if pd.notna(r.Low) else float(r.Close),
                        float(r.Close),
                        int(r.Volume) if pd.notna(r.Volume) else 0,
                    ))
                    updated_symbols.add(nse_sym)
            else:
                avail_tickers = set(data.columns.get_level_values(0))
                for ticker in batch:
                    if ticker not in avail_tickers:
                        continue
                    sub = data[ticker].dropna(subset=["Close"]).reset_index()
                    if sub.empty:
                        continue
                    nse_sym = nse_by_yf.get(ticker, ticker.replace(".NS", ""))
                    date_col = "Date" if "Date" in sub.columns else sub.columns[0]
                    for r in sub.itertuples(index=False):
                        dt_str = pd.Timestamp(getattr(r, date_col)).strftime("%Y-%m-%d")
                        if dt_str < start_date or dt_str > end_date:
                            continue
                        to_upsert.append((
                            nse_sym,
                            dt_str,
                            float(r.Open) if pd.notna(r.Open) else float(r.Close),
                            float(r.High) if pd.notna(r.High) else float(r.Close),
                            float(r.Low) if pd.notna(r.Low) else float(r.Close),
                            float(r.Close),
                            int(r.Volume) if pd.notna(r.Volume) else 0,
                        ))
                        updated_symbols.add(nse_sym)

            if to_upsert:
                before = conn.total_changes
                conn.executemany(
                    """
                    INSERT INTO daily_price_history (symbol, trade_date, open, high, low, close, volume)
                    VALUES (?, ?, ?, ?, ?, ?, ?)
                    ON CONFLICT(symbol, trade_date) DO NOTHING
                    """,
                    to_upsert,
                )
                daily_rows_written += (conn.total_changes - before)
        conn.commit()

        weekly_rows_written = 0
        daily_ind_written = 0
        weekly_ind_written = 0

        if updated_symbols:
            sync_stats = _sync_weekly_and_indicators(
                conn=conn,
                sym_sorted=sorted(updated_symbols),
                start_date=start_date,
                end_date=end_date,
                include_weekly_ohlcv=True,
                update_indicators=update_indicators,
                progress_cb=progress_cb,
            )
            weekly_rows_written = sync_stats["weekly_rows_written"]
            daily_ind_written = sync_stats["daily_indicators_written"]
            weekly_ind_written = sync_stats["weekly_indicators_written"]

        emit_progress(progress_cb, 1.0, "Yahoo Finance data & indicator update complete!")
        return {
            "symbols_requested": len(sym_map),
            "symbols_updated": len(updated_symbols),
            "daily_rows_written": daily_rows_written,
            "weekly_rows_written": weekly_rows_written,
            "daily_indicators_written": daily_ind_written,
            "weekly_indicators_written": weekly_ind_written,
        }
    finally:
        conn.close()


def _sync_weekly_and_indicators(
    conn: sqlite3.Connection,
    sym_sorted: List[str],
    start_date: str,
    end_date: str,
    include_weekly_ohlcv: bool = True,
    update_indicators: bool = True,
    progress_cb: ProgressCallback = None,
) -> Dict[str, int]:
    """Compute & insert missing weekly OHLCV and daily/weekly indicators without overwriting existing rows."""
    weekly_rows_written = 0
    daily_ind_written = 0
    weekly_ind_written = 0

    emit_progress(progress_cb, 0.65, f"Loading OHLCV warm-up history for {len(sym_sorted)} symbols...")
    warmup_start = (pd.Timestamp(start_date) - pd.Timedelta(days=420)).strftime("%Y-%m-%d")
    ph_sym = ",".join("?" for _ in sym_sorted)

    hist_df = pd.read_sql_query(
        f"""
        SELECT d.symbol, d.trade_date, d.open, d.high, d.low, d.close, d.volume,
               COALESCE(s.sector, 'UNKNOWN') AS sector
        FROM daily_price_history d
        LEFT JOIN (
            SELECT symbol, MIN(sector) AS sector
            FROM sector_index_map
            GROUP BY symbol
        ) s ON d.symbol = s.symbol
        WHERE d.symbol IN ({ph_sym}) AND d.trade_date BETWEEN ? AND ?
        ORDER BY d.symbol ASC, d.trade_date ASC
        """,
        conn,
        params=(*sym_sorted, warmup_start, end_date),
    )
    if hist_df.empty:
        return {"weekly_rows_written": 0, "daily_indicators_written": 0, "weekly_indicators_written": 0}

    hist_df["trade_date"] = pd.to_datetime(hist_df["trade_date"])

    if include_weekly_ohlcv:
        weekly_upsert: List[tuple] = []
        for sym, grp in hist_df.groupby("symbol", sort=False):
            g = grp.set_index("trade_date").sort_index()
            wk = g.resample("W-FRI").agg({
                "open": "first",
                "high": "max",
                "low": "min",
                "close": "last",
                "volume": "sum",
            }).dropna(subset=["close"])
            wk = wk[wk.index >= pd.Timestamp(start_date) - pd.Timedelta(days=7)]
            for w_dt, wr in wk.iterrows():
                weekly_upsert.append((
                    sym,
                    w_dt.strftime("%Y-%m-%d"),
                    float(wr["open"]),
                    float(wr["high"]),
                    float(wr["low"]),
                    float(wr["close"]),
                    float(wr["close"]),
                    int(wr["volume"]),
                ))
        if weekly_upsert:
            before = conn.total_changes
            conn.executemany(
                """
                INSERT INTO price_history (symbol, week_date, open, high, low, close, adj_close, volume)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(symbol, week_date) DO NOTHING
                """,
                weekly_upsert,
            )
            weekly_rows_written = conn.total_changes - before
            conn.commit()

    if update_indicators:
        emit_progress(progress_cb, 0.78, "Computing & updating daily_stock_indicators...")
        d_ind = compute_daily_indicators(hist_df)
        d_ind["trade_date_str"] = pd.to_datetime(d_ind["trade_date"]).dt.strftime("%Y-%m-%d")
        d_ind = d_ind[(d_ind["trade_date_str"] >= start_date) & (d_ind["trade_date_str"] <= end_date)]

        daily_ind_cols = [r["name"] for r in conn.execute("PRAGMA table_info(daily_stock_indicators)").fetchall()]
        d_ind["vol_sma20"] = d_ind["volume"].groupby(d_ind["symbol"]).transform(
            lambda s: s.rolling(20, min_periods=20).mean()
        )
        d_ind["price_chg_pct"] = d_ind["close"].groupby(d_ind["symbol"]).pct_change() * 100.0
        d_ind["high_20d"] = d_ind["high"].groupby(d_ind["symbol"]).transform(lambda s: s.rolling(20, min_periods=20).max())
        d_ind["low_20d"] = d_ind["low"].groupby(d_ind["symbol"]).transform(lambda s: s.rolling(20, min_periods=20).min())
        d_ind["high_50d"] = d_ind["high"].groupby(d_ind["symbol"]).transform(lambda s: s.rolling(50, min_periods=50).max())
        d_ind["low_50d"] = d_ind["low"].groupby(d_ind["symbol"]).transform(lambda s: s.rolling(50, min_periods=50).min())
        d_ind["dist_high_20d"] = (d_ind["close"] / d_ind["high_20d"].replace(0, np.nan) - 1.0) * 100.0
        d_ind["dist_low_20d"] = (d_ind["close"] / d_ind["low_20d"].replace(0, np.nan) - 1.0) * 100.0
        d_ind["dist_high_50d"] = (d_ind["close"] / d_ind["high_50d"].replace(0, np.nan) - 1.0) * 100.0
        d_ind["dist_low_50d"] = (d_ind["close"] / d_ind["low_50d"].replace(0, np.nan) - 1.0) * 100.0
        d_ind["trade_date"] = d_ind["trade_date_str"]

        insert_d_cols = [c for c in daily_ind_cols if c in d_ind.columns and c != "created_at"]
        if "symbol" in insert_d_cols and "trade_date" in insert_d_cols:
            col_sql = ", ".join(insert_d_cols)
            ph_sql = ", ".join("?" for _ in insert_d_cols)
            d_rows = [
                tuple(None if pd.isna(v) else (int(v) if c in ("volume", "ha_green_2d") else v)
                      for c, v in zip(insert_d_cols, row))
                for row in d_ind[insert_d_cols].itertuples(index=False, name=None)
            ]
            before = conn.total_changes
            conn.executemany(
                f"""
                INSERT INTO daily_stock_indicators ({col_sql})
                VALUES ({ph_sql})
                ON CONFLICT(symbol, trade_date) DO NOTHING
                """,
                d_rows,
            )
            daily_ind_written = conn.total_changes - before
            conn.commit()

        emit_progress(progress_cb, 0.90, "Computing & updating weekly_stock_indicators...")
        w_ind = compute_weekly_indicators_from_daily(hist_df)
        if not w_ind.empty:
            w_ind["week_date"] = pd.to_datetime(w_ind["week_end"]).dt.strftime("%Y-%m-%d")
            w_ind = w_ind[w_ind["week_date"] >= (pd.Timestamp(start_date) - pd.Timedelta(days=7)).strftime("%Y-%m-%d")]
            rename_w = {
                "w_rsi14": "rsi14",
                "w_sma10_slope": "sma10_slope",
                "w_sma40_slope": "sma40_slope",
                "w_adx14": "adx14",
                "w_roc12": "roc12",
                "w_atr_pct": "atr_pct",
                "w_bb_width": "bb_width",
                "w_bb_position": "bb_position",
                "w_rel_volume": "rel_volume",
            }
            w_ind = w_ind.rename(columns=rename_w)
            sec_map = hist_df.groupby("symbol")["sector"].first().to_dict()
            w_ind["sector"] = w_ind["symbol"].map(sec_map)

            weekly_ind_cols = [r["name"] for r in conn.execute("PRAGMA table_info(weekly_stock_indicators)").fetchall()]
            insert_w_cols = [c for c in weekly_ind_cols if c in w_ind.columns and c not in ("id", "created_at")]
            if "symbol" in insert_w_cols and "week_date" in insert_w_cols:
                w_col_sql = ", ".join(insert_w_cols)
                w_ph_sql = ", ".join("?" for _ in insert_w_cols)
                w_rows = [
                    tuple(None if pd.isna(v) else v for v in row)
                    for row in w_ind[insert_w_cols].itertuples(index=False, name=None)
                ]
                before = conn.total_changes
                conn.executemany(
                    f"""
                    INSERT INTO weekly_stock_indicators ({w_col_sql})
                    VALUES ({w_ph_sql})
                    ON CONFLICT(symbol, week_date) DO NOTHING
                    """,
                    w_rows,
                )
                weekly_ind_written = conn.total_changes - before
                conn.commit()

    return {
        "weekly_rows_written": weekly_rows_written,
        "daily_indicators_written": daily_ind_written,
        "weekly_indicators_written": weekly_ind_written,
    }


def update_indicators_only(
    start_date: str,
    end_date: str,
    symbols: Optional[Sequence[str]] = None,
    sector: Optional[str] = None,
    market_db_path: Optional[Path] = None,
    progress_cb: ProgressCallback = None,
) -> Dict[str, Any]:
    """Compute and insert missing daily/weekly indicators from existing daily_price_history."""
    emit_progress(progress_cb, 0.10, "Resolving target symbols for indicator update...")
    conn = _open_rw_market_db(market_db_path)
    try:
        sym_map = _resolve_yf_mapping(conn, symbols=symbols, sector=sector)
        if not sym_map:
            raise ValueError("No symbols resolved for indicator update.")
        sym_sorted = sorted(sym_map.keys())
        stats = _sync_weekly_and_indicators(
            conn=conn,
            sym_sorted=sym_sorted,
            start_date=start_date,
            end_date=end_date,
            include_weekly_ohlcv=True,
            update_indicators=True,
            progress_cb=progress_cb,
        )
        emit_progress(progress_cb, 1.0, "Indicator-only update complete!")
        return {
            "symbols_processed": len(sym_sorted),
            **stats,
        }
    finally:
        conn.close()
