"""Dashboard — Market Data & Quant Lab Overview."""

import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import pandas as pd
import streamlit as st

from database.repositories.market_repo import get_market_data_summary, list_sectors
from database.repositories.model_repo import list_model_definitions, list_training_runs
from database.schema import init_quantlab_db
from engines.backtest_engine import list_backtest_runs
from engines.validation_engine import list_validation_runs

st.set_page_config(page_title="Dashboard | Quant Model Lab", page_icon="📊", layout="wide")
init_quantlab_db()
st.title("📊 Quant Lab Dashboard")

summary = get_market_data_summary()
models = list_model_definitions()
runs = list_training_runs()
vals = list_validation_runs()
bts_by_cagr = list_backtest_runs(order_by="cagr")

stage_counts: dict[str, int] = {}
for m in models:
    st_name = m.get("current_status", "Draft")
    stage_counts[st_name] = stage_counts.get(st_name, 0) + 1
active_count = stage_counts.get("Active", 0)

c1, c2, c3, c4, c5, c6 = st.columns(6)
c1.metric("Stocks (Daily OHLCV)", f"{summary['daily_symbols']:,}")
c2.metric("Registered (Active)", active_count)
c3.metric("All Models", len(models))
c4.metric("Training Runs", len(runs))
c5.metric("Validation Runs", len(vals))
c6.metric("Backtests", len(bts_by_cagr))

st.caption("Model Pipeline Stages")
s1, s2, s3, s4, s5, s6 = st.columns(6)
s1.metric("Trained / Val Pending", stage_counts.get("Trained", 0) + stage_counts.get("Validation Pending", 0))
s2.metric("Validation Passed", stage_counts.get("Validation Passed", 0))
s3.metric("Backtested", stage_counts.get("Backtested", 0))
s4.metric("Paper Trading", stage_counts.get("Paper Trading", 0))
s5.metric("Active (Trading)", active_count)
s6.metric("Rejected / Archived", stage_counts.get("Rejected", 0) + stage_counts.get("Archived", 0))

st.subheader("🏆 Backtest Strategy Leaderboard (Ordered by CAGR %)")
if bts_by_cagr:
    bt_df = pd.DataFrame(bts_by_cagr)
    for col in ("cagr_pct", "total_return_pct", "alpha_pct", "sharpe_ratio", "max_drawdown_pct", "win_rate_pct"):
        if col in bt_df.columns:
            bt_df[col] = bt_df[col].round(2)
    show_cols = [
        "backtest_id", "strategy_name", "combination", "exit_rule",
        "cagr_pct", "total_return_pct", "alpha_pct", "sharpe_ratio",
        "max_drawdown_pct", "win_rate_pct", "total_trades",
        "backtest_start_date", "backtest_end_date",
    ]
    st.dataframe(bt_df[[c for c in show_cols if c in bt_df.columns]], use_container_width=True, hide_index=True)
else:
    st.info("No backtests executed yet. Run strategies in **Strategy Backtester** to rank them here by CAGR.")

st.subheader("Recent Training Runs")
if runs:
    run_cols = ["run_id", "model_name", "model_role", "version_number", "objective", "algorithm", "status", "created_at"]
    r_df = pd.DataFrame(runs)
    st.dataframe(r_df[[c for c in run_cols if c in r_df.columns]].head(10), use_container_width=True, hide_index=True)
else:
    st.info("No training runs yet.")

st.subheader("Sector & Universe Breakdown")
sectors_df = pd.DataFrame(list_sectors())
if not sectors_df.empty:
    st.dataframe(sectors_df, use_container_width=True, hide_index=True)
