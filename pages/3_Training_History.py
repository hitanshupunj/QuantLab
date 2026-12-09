"""Training History — Inspect versioned training runs, metrics, and configurations."""

import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import pandas as pd
import streamlit as st

from database.repositories.model_repo import list_training_runs

st.set_page_config(page_title="Training History | Quant Model Lab", page_icon="📜", layout="wide")
st.title("📜 Training History")

runs = list_training_runs()
if runs:
    st.dataframe(pd.DataFrame(runs), use_container_width=True, hide_index=True)
else:
    st.info("No training runs recorded yet.")
