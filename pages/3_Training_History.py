"""Training History — Inspect versioned training runs, metrics, feature importances, and configurations."""

import json
import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import pandas as pd
import plotly.express as px
import streamlit as st

from database.repositories.model_repo import (
    get_feature_config,
    get_model_artifact,
    get_training_metrics,
    list_training_runs,
)

st.set_page_config(page_title="Training History | Quant Model Lab", page_icon="📜", layout="wide")
st.title("📜 Training History")

runs = list_training_runs()
if not runs:
    st.info("No training runs recorded yet. Go to **Model Studio** to train your first model.")
    st.stop()

df = pd.DataFrame(runs)

f1, f2, f3 = st.columns(3)
sel_obj = f1.multiselect("Filter Objective", sorted(df["objective"].unique()), default=sorted(df["objective"].unique()))
sel_status = f2.multiselect("Filter Status", sorted(df["status"].unique()), default=sorted(df["status"].unique()))
sel_model = f3.multiselect("Filter Model", sorted(df["model_name"].unique()), default=sorted(df["model_name"].unique()))

filtered = df[
    df["objective"].isin(sel_obj)
    & df["status"].isin(sel_status)
    & df["model_name"].isin(sel_model)
]

display_cols = [
    "run_id", "model_name", "version_number", "objective", "algorithm", "target_name",
    "train_start_date", "train_end_date", "num_stocks", "num_observations",
    "num_features", "duration_seconds", "status", "model_status", "created_at",
]
st.dataframe(filtered[display_cols], use_container_width=True, hide_index=True)

st.markdown("---")
st.subheader("Inspect Training Run Details")
run_ids = filtered["run_id"].tolist()
if run_ids:
    selected_run_id = st.selectbox("Select Run ID", run_ids)
    run_row = filtered[filtered["run_id"] == selected_run_id].iloc[0].to_dict()

    c1, c2 = st.columns(2)
    with c1:
        st.markdown("**Metrics**")
        metrics = get_training_metrics(selected_run_id)
        if metrics:
            st.dataframe(pd.DataFrame(metrics), use_container_width=True, hide_index=True)
        else:
            st.info("No metrics recorded for this run.")

        st.markdown("**Hyperparameters & Universe**")
        st.json({
            "hyperparameters": json.loads(run_row["hyperparameters_json"]),
            "universe": json.loads(run_row["universe_config_json"]),
            "target_config": json.loads(run_row["target_config_json"]),
        })

    with c2:
        art = get_model_artifact(selected_run_id)
        if art and art.get("metadata_path") and Path(art["metadata_path"]).exists():
            meta = json.loads(Path(art["metadata_path"]).read_text(encoding="utf-8"))
            imps = meta.get("feature_importances", [])
            if imps:
                imp_df = pd.DataFrame(imps[:20])
                fig = px.bar(
                    imp_df.iloc[::-1],
                    x="importance_pct",
                    y="feature",
                    orientation="h",
                    title="Top 20 Feature Importances (%)",
                )
                st.plotly_chart(fig, use_container_width=True)
            st.caption(f"Artifact: `{art['artifact_path']}` ({art['file_size_bytes']:,} bytes)")
        fcfg = get_feature_config(run_row["feature_config_id"])
        if fcfg:
            with st.expander("Selected Features"):
                st.write(json.loads(fcfg["selected_features_json"]))
