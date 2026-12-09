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

st.set_page_config(page_title="Dashboard | Quant Model Lab", page_icon="📊", layout="wide")
st.title("📊 Quant Lab Dashboard")

summary = get_market_data_summary()
models = list_model_definitions()
runs = list_training_runs()

c1, c2, c3, c4 = st.columns(4)
c1.metric("Stocks (Daily OHLCV)", f"{summary['daily_symbols']:,}")
c2.metric("Sectors / Universes", f"{summary['sector_count']:,}")
c3.metric("Registered Models", len(models))
c4.metric("Training Runs", len(runs))

st.subheader("Sector & Universe Breakdown")
sectors_df = pd.DataFrame(list_sectors())
if not sectors_df.empty:
    st.dataframe(sectors_df, use_container_width=True, hide_index=True)
