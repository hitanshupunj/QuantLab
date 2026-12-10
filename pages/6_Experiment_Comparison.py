"""Experiment Comparison — Compare algorithms, feature sets, and backtest strategies side-by-side."""

import json
import sys
from pathlib import Path
import uuid

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from database.connection import quantlab_db_session
from database.repositories.model_repo import get_training_metrics, list_training_runs
from engines.backtest_engine import get_backtest_details, list_backtest_runs
from engines.validation_engine import get_validation_details, list_validation_runs

st.set_page_config(page_title="Experiment Comparison | Quant Model Lab", page_icon="⚖️", layout="wide")
st.title("⚖️ Experiment Comparison")
st.caption("Compare multiple model training runs, out-of-sample validations, and strategy equity curves side-by-side.")

runs = [r for r in list_training_runs() if r["status"] == "COMPLETED"]
bt_runs = list_backtest_runs()

if not runs and not bt_runs:
    st.info("No completed training runs or backtests yet. Train models in **Model Studio** and run backtests in **Strategy Backtester**.")
    st.stop()

st.subheader("1. Compare Training & Validation Runs")
if runs:
    run_labels = {f"{r['model_name']} v{r['version_number']} ({r['algorithm']} | {r['run_id']})": r["run_id"] for r in runs}
    sel_run_labels = st.multiselect("Select Training Runs to Compare", list(run_labels.keys()), default=list(run_labels.keys())[:3])
    sel_run_ids = [run_labels[lbl] for lbl in sel_run_labels]

    if sel_run_ids:
        rows = []
        for rid in sel_run_ids:
            r_info = next(r for r in runs if r["run_id"] == rid)
            tm = get_training_metrics(rid)
            train_m = {f"train_{m['metric_name']}": round(m["metric_value"], 4) for m in tm if m["split_name"] == "train" and m["metric_value"] is not None}
            cv_m = {f"cv_{m['metric_name']}": round(m["metric_value"], 4) for m in tm if m["split_name"] == "in_sample_cv" and m["metric_value"] is not None}
            vals = list_validation_runs(run_id=rid)
            val_m = {}
            if vals:
                v_det = get_validation_details(vals[0]["validation_id"])
                val_m = {
                    f"oos_{m['metric_name']}": round(m["metric_value"], 4)
                    for m in v_det["metrics"]
                    if m["segment_type"] == "overall" and m["metric_value"] is not None
                }
            rows.append({
                "run_id": rid,
                "model_name": r_info["model_name"],
                "version": r_info["version_number"],
                "algorithm": r_info["algorithm"],
                "objective": r_info["objective"],
                "target": r_info["target_name"],
                "obs": r_info["num_observations"],
                "features": r_info["num_features"],
                **train_m,
                **cv_m,
                **val_m,
            })
        st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)

st.markdown("---")
st.subheader("2. Compare Strategy Backtests")
if bt_runs:
    bt_labels = {f"{b['model_name']} | {b['strategy_name']} ({b['backtest_id']})": b["backtest_id"] for b in bt_runs}
    sel_bt_labels = st.multiselect("Select Backtests to Compare", list(bt_labels.keys()), default=list(bt_labels.keys())[:3])
    sel_bt_ids = [bt_labels[lbl] for lbl in sel_bt_labels]

    if sel_bt_ids:
        bt_rows = []
        fig = go.Figure()
        for bid in sel_bt_ids:
            det = get_backtest_details(bid)
            b_info = next(b for b in bt_runs if b["backtest_id"] == bid)
            bt_rows.append({
                "backtest_id": bid,
                "model_name": b_info["model_name"],
                "strategy_name": b_info["strategy_name"],
                "algorithm": b_info["algorithm"],
                **{k: round(v, 3) for k, v in det["metrics"].items()},
            })
            pdf = pd.DataFrame(det["portfolio"])
            if not pdf.empty:
                fig.add_trace(go.Scatter(x=pdf["trade_date"], y=pdf["total_equity"], name=f"{b_info['model_name']} ({bid})"))

        st.dataframe(pd.DataFrame(bt_rows), use_container_width=True, hide_index=True)
        fig.update_layout(title="Overlaid Strategy Equity Curves", xaxis_title="Date", yaxis_title="Equity (INR)")
        st.plotly_chart(fig, use_container_width=True)

        comp_name = st.text_input("Comparison Name", value="Experiment Comparison")
        if st.button("💾 Save Comparison Snapshot"):
            comp_id = f"CMP-{uuid.uuid4().hex[:10].upper()}"
            with quantlab_db_session() as conn:
                conn.execute(
                    """
                    INSERT INTO ml_experiment_comparisons (
                        comparison_id, comparison_name, description,
                        run_ids_json, backtest_ids_json, comparison_summary_json
                    ) VALUES (?, ?, ?, ?, ?, ?)
                    """,
                    (
                        comp_id,
                        comp_name,
                        "Saved from Experiment Comparison UI",
                        json.dumps(sel_run_ids if runs else []),
                        json.dumps(sel_bt_ids),
                        json.dumps(bt_rows),
                    ),
                )
            st.success(f"Saved comparison `{comp_id}`.")
else:
    st.info("No backtest runs available to compare yet.")
