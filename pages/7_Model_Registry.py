"""Model Registry — Manage model lifecycle statuses and governance."""

import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import pandas as pd
import streamlit as st

from database.repositories.model_repo import list_model_definitions

st.set_page_config(page_title="Model Registry | Quant Model Lab", page_icon="🗂️", layout="wide")
st.title("🗂️ Model Registry")

models = list_model_definitions()
if models:
    st.dataframe(pd.DataFrame(models), use_container_width=True, hide_index=True)
else:
    st.info("No models registered yet.")
