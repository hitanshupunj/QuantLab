"""BullRadar Quant Model Lab — Independent Quantitative Research & ML Application."""

import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import streamlit as st

from config.settings import MARKET_DB_PATH, QUANTLAB_DB_PATH
from database.repositories.market_repo import get_market_data_summary
from database.schema import init_quantlab_db, list_quantlab_tables

st.set_page_config(
    page_title="BullRadar Quant Model Lab",
    page_icon="🧪",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Ensure Quant Lab database schema is initialized
init_quantlab_db()

st.title("🧪 BullRadar Quant Model Lab")
st.caption("Independent Quantitative Research, ML Training, Validation & Strategy Backtesting Environment")

col1, col2 = st.columns(2)
with col1:
    st.subheader("Market Data Source (Read-Only)")
    st.code(str(MARKET_DB_PATH), language="text")
    try:
        summary = get_market_data_summary()
        m1, m2, m3 = st.columns(3)
        m1.metric("Active Universe", f"{summary['security_master_count']:,}")
        m2.metric("Daily OHLCV Rows", f"{summary['daily_rows']:,}")
        m3.metric("Daily Symbols", f"{summary['daily_symbols']:,}")
        st.info(
            f"Daily coverage: **{summary['daily_min_date']}** to **{summary['daily_max_date']}** | "
            f"Weekly coverage: **{summary['weekly_min_date']}** to **{summary['weekly_max_date']}** "
            f"({summary['sector_count']} sectors/universes)"
        )
    except Exception as exc:
        st.error(f"Failed to read market database: {exc}")

with col2:
    st.subheader("Quant Lab Database (Read-Write)")
    st.code(str(QUANTLAB_DB_PATH), language="text")
    tables = list_quantlab_tables()
    st.metric("Initialized Quant Lab Tables", len(tables))
    with st.expander("View Quant Lab Tables"):
        st.write(tables)

st.markdown("---")
st.markdown(
    "Use the sidebar to navigate across **Dashboard**, **Model Studio**, **Training History**, "
    "**Validation Lab**, **Strategy Backtester**, **Experiment Comparison**, and **Model Registry**."
)
