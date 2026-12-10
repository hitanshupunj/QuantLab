"""Data Sync & Quality — Yahoo Finance updates, Market-Cap NIFTY sector, NIFTY50_EW benchmark & quality flags."""

import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import pandas as pd
import plotly.express as px
import streamlit as st

from config.settings import (
    DEFAULT_BENCHMARK_SYMBOL,
    DEFAULT_MIN_HISTORY_DAYS,
    DEFAULT_SPIKE_THRESHOLD_PCT,
)
from database.connection import quantlab_db_session
from database.repositories.market_repo import get_market_data_summary, list_sectors
from database.schema import init_quantlab_db
from engines.data_loader import (
    build_and_store_nifty50_ew_benchmark,
    get_universe_symbols,
    scan_and_store_data_quality_flags,
)
from engines.progress import StreamlitProgressTracker
from engines.yahoo_sync import (
    build_market_cap_nifty_sector,
    update_indicators_only,
    update_market_data_from_yfinance,
)

st.set_page_config(page_title="Data Sync & Quality | Quant Model Lab", page_icon="🔄", layout="wide")
init_quantlab_db()
st.title("🔄 Data Sync & Quality")
st.caption(
    "Update OHLCV & indicators from Yahoo Finance, build a Market-Cap NIFTY sector, "
    "scan corporate-action spikes, and rebuild `NIFTY50_EW`."
)

summary = get_market_data_summary()
max_db_date = pd.to_datetime(summary["daily_max_date"]).date()
today_date = pd.Timestamp.today().date()

# --- Section 1: Yahoo Finance Market Data & Indicator Update ---
st.subheader("1. Update Market Data from Yahoo Finance / Indicators")
yf_c1, yf_c2, yf_c3 = st.columns([1.2, 1.0, 1.0])
sector_list = [s["sector"] for s in list_sectors()]
univ_options = ["NIFTY50"] + ([s for s in sector_list if s != "NIFTY50"][:15]) + ["ALL_ACTIVE", "CUSTOM"]
yf_scope = yf_c1.selectbox(
    "Target Universe / Sector",
    univ_options,
    format_func=lambda x: "All Active Universe (~1,491 stocks)" if x == "ALL_ACTIVE" else ("Custom Symbols" if x == "CUSTOM" else x),
)
default_yf_start = min(today_date, max_db_date + pd.Timedelta(days=1))
yf_start = yf_c2.date_input("Start Date", value=default_yf_start, max_value=today_date)
yf_end = yf_c3.date_input("End Date", value=today_date, max_value=today_date)

custom_yf_syms = []
if yf_scope == "CUSTOM":
    all_syms = get_universe_symbols(mode="full", min_history_days=100)
    custom_yf_syms = st.multiselect("Select Symbols to Update", all_syms, default=all_syms[:5] if len(all_syms) >= 5 else all_syms)

update_indicators = st.checkbox(
    "Also update indicators (`daily_stock_indicators` & `weekly_stock_indicators` — keeps BullRadar schema unchanged)",
    value=True,
)

b_col1, b_col2, _ = st.columns([1.2, 1.3, 2.0])
if b_col1.button("📥 Update from Yahoo Finance", type="primary"):
    if yf_start > yf_end:
        st.error("Start Date must be on or before End Date.")
    elif yf_scope == "CUSTOM" and not custom_yf_syms:
        st.error("Select at least one symbol.")
    else:
        tracker = StreamlitProgressTracker("Updating market_data.db from Yahoo Finance...")
        try:
            res = update_market_data_from_yfinance(
                start_date=yf_start.strftime("%Y-%m-%d"),
                end_date=yf_end.strftime("%Y-%m-%d"),
                symbols=custom_yf_syms if yf_scope == "CUSTOM" else None,
                sector=None if yf_scope in ("ALL_ACTIVE", "CUSTOM") else yf_scope,
                update_indicators=update_indicators,
                progress_cb=tracker.update,
            )
            tracker.complete(
                f"Yahoo Finance sync complete: {res['daily_rows_written']:,} new daily rows across {res['symbols_updated']} symbols."
            )
            st.success(
                f"Updated **{res['symbols_updated']}**/{res['symbols_requested']} symbols: "
                f"**{res['daily_rows_written']:,}** new daily OHLCV rows, "
                f"**{res['weekly_rows_written']:,}** new weekly OHLCV rows, "
                f"**{res['daily_indicators_written']:,}** new daily indicator rows, "
                f"**{res['weekly_indicators_written']:,}** new weekly indicator rows."
            )
        except Exception as exc:
            tracker.fail(str(exc))
            st.error(f"Yahoo Finance update failed: {exc}")

if b_col2.button("⚙️ Update Indicators Only"):
    if yf_start > yf_end:
        st.error("Start Date must be on or before End Date.")
    elif yf_scope == "CUSTOM" and not custom_yf_syms:
        st.error("Select at least one symbol.")
    else:
        tracker = StreamlitProgressTracker("Updating daily & weekly indicators from existing OHLCV...")
        try:
            res = update_indicators_only(
                start_date=yf_start.strftime("%Y-%m-%d"),
                end_date=yf_end.strftime("%Y-%m-%d"),
                symbols=custom_yf_syms if yf_scope == "CUSTOM" else None,
                sector=None if yf_scope in ("ALL_ACTIVE", "CUSTOM") else yf_scope,
                progress_cb=tracker.update,
            )
            tracker.complete(
                f"Indicator-only update complete across {res['symbols_processed']} symbols."
            )
            st.success(
                f"Processed **{res['symbols_processed']}** symbols: "
                f"**{res['weekly_rows_written']:,}** new weekly OHLCV rows, "
                f"**{res['daily_indicators_written']:,}** new daily indicator rows, "
                f"**{res['weekly_indicators_written']:,}** new weekly indicator rows."
            )
        except Exception as exc:
            tracker.fail(str(exc))
            st.error(f"Indicator update failed: {exc}")

st.markdown("---")

# --- Section 2: Construct Market-Cap Based NIFTY Sector ---
st.subheader("2. Construct Market-Cap Based NIFTY Sector")
mc1, mc2, mc3 = st.columns([1.2, 1.0, 1.0])
mcap_sector_code = mc1.text_input("Sector Code", value="NIFTY_MCAP50")
mcap_top_n = mc2.number_input("Top N Stocks by Market Cap", min_value=10, max_value=250, value=50, step=10)
mc3.write("")
mc3.write("")
if mc3.button("🏛️ Build Market-Cap NIFTY Sector"):
    try:
        m_res = build_market_cap_nifty_sector(sector_code=mcap_sector_code.strip().upper(), top_n=int(mcap_top_n))
        st.success(
            f"Built sector `{m_res['sector_code']}` with **{m_res['constituents']}** stocks "
            f"(as of `{m_res['milestone_date']}`). Top constituent: `{m_res['top_symbol']}` ({m_res['top_weight_pct']}%)."
        )
    except Exception as exc:
        st.error(f"Failed to build Market-Cap sector: {exc}")

st.markdown("---")

# --- Section 3: Scan Quality Flags & Rebuild NIFTY50_EW ---
st.subheader("3. Scan Corporate-Action Spikes & Rebuild `NIFTY50_EW` Benchmark")
col_a, col_b = st.columns(2)
spike_pct = col_a.slider("Corporate-Action Spike Threshold (%)", min_value=20, max_value=80, value=int(DEFAULT_SPIKE_THRESHOLD_PCT * 100), step=5)
min_hist = col_b.number_input("Minimum History Days", min_value=100, max_value=1000, value=DEFAULT_MIN_HISTORY_DAYS, step=50)

if st.button("Sync & Scan Market Data", type="primary"):
    tracker = StreamlitProgressTracker("Syncing & scanning market_data.db...")
    try:
        tracker.update(0.10, "Scanning market_data.db for corporate-action spikes & data quality...")
        flag_stats = scan_and_store_data_quality_flags(
            spike_threshold=spike_pct / 100.0,
            min_history_days=int(min_hist),
        )
        tracker.update(0.55, "Building equal-weighted NIFTY50_EW benchmark...")
        bench_stats = build_and_store_nifty50_ew_benchmark(
            spike_threshold=spike_pct / 100.0,
        )
        tracker.complete("Data sync & benchmark rebuild complete!")
        st.success(
            f"Sync complete! Detected {flag_stats['corporate_action_spikes']} corporate-action spikes, "
            f"{flag_stats['zero_volume_rows']} zero-volume rows, {flag_stats['short_history_symbols']} short-history stocks. "
            f"Built {DEFAULT_BENCHMARK_SYMBOL} ({bench_stats['rows_written']} trading days)."
        )
    except Exception as exc:
        tracker.fail(str(exc))
        st.error(f"Sync failed: {exc}")

with quantlab_db_session() as conn:
    flags_df = pd.read_sql_query(
        """
        SELECT symbol, trade_date, flag_type, ROUND(daily_return * 100, 2) AS return_pct,
               prev_close, close, details
        FROM data_quality_flags
        WHERE flag_type = 'CORPORATE_ACTION_SPIKE'
        ORDER BY trade_date DESC, symbol ASC
        """,
        conn,
    )
    bench_df = pd.read_sql_query(
        """
        SELECT trade_date, close, daily_return, constituents_used
        FROM benchmark_daily_ohlcv
        WHERE symbol = ?
        ORDER BY trade_date ASC
        """,
        conn,
        params=(DEFAULT_BENCHMARK_SYMBOL,),
    )

st.subheader("NIFTY50 Equal-Weighted Benchmark (`NIFTY50_EW`)")
if not bench_df.empty:
    fig = px.line(bench_df, x="trade_date", y="close", title="NIFTY50_EW Index (Base = 100)")
    st.plotly_chart(fig, use_container_width=True)
else:
    st.info("No benchmark data yet. Click **Sync & Scan Market Data** above.")

st.subheader("Flagged Corporate-Action Spikes")
if not flags_df.empty:
    st.dataframe(flags_df, use_container_width=True, hide_index=True)
else:
    st.info("No corporate-action flags recorded yet.")
