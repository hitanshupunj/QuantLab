"""Data Sync & Quality — Refresh NIFTY50_EW benchmark and corporate-action flags from market_data.db."""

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
from engines.data_loader import (
    build_and_store_nifty50_ew_benchmark,
    scan_and_store_data_quality_flags,
)

st.set_page_config(page_title="Data Sync & Quality | Quant Model Lab", page_icon="🔄", layout="wide")
st.title("🔄 Data Sync & Quality")
st.caption(
    "Run this one-click sync whenever `market_data.db` is updated from BullRadar. "
    "It scans corporate-action spikes and rebuilds the equal-weighted `NIFTY50_EW` benchmark in `bullradar_quantlab.db`."
)

col_a, col_b = st.columns(2)
spike_pct = col_a.slider("Corporate-Action Spike Threshold (%)", min_value=20, max_value=80, value=int(DEFAULT_SPIKE_THRESHOLD_PCT * 100), step=5)
min_hist = col_b.number_input("Minimum History Days", min_value=100, max_value=1000, value=DEFAULT_MIN_HISTORY_DAYS, step=50)

if st.button("Sync & Scan Market Data", type="primary"):
    with st.spinner("Scanning market_data.db for quality flags and building NIFTY50_EW benchmark..."):
        flag_stats = scan_and_store_data_quality_flags(
            spike_threshold=spike_pct / 100.0,
            min_history_days=int(min_hist),
        )
        bench_stats = build_and_store_nifty50_ew_benchmark(
            spike_threshold=spike_pct / 100.0,
        )
    st.success(
        f"Sync complete! Detected {flag_stats['corporate_action_spikes']} corporate-action spikes, "
        f"{flag_stats['zero_volume_rows']} zero-volume rows, {flag_stats['short_history_symbols']} short-history stocks. "
        f"Built {DEFAULT_BENCHMARK_SYMBOL} ({bench_stats['rows_written']} trading days)."
    )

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

st.subheader("Flagged Corporate-Action Spikes (Excluded ±5 Trading Days)")
if not flags_df.empty:
    st.dataframe(flags_df, use_container_width=True, hide_index=True)
else:
    st.info("No corporate-action flags recorded yet.")
