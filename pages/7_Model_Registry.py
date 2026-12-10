"""Model Registry — Manage model roles, lifecycle statuses, governance, and deletion."""

import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import pandas as pd
import streamlit as st

from config.settings import MODEL_LIFECYCLE_STATUSES, MODEL_ROLES
from database.repositories.model_repo import (
    delete_model_definition,
    get_model_status_history,
    list_model_definitions,
    list_training_runs,
    update_model_role,
    update_model_status,
)
from database.schema import init_quantlab_db
from ml.trainer import get_run_state_labels, update_run_state_labels

st.set_page_config(page_title="Model Registry | Quant Model Lab", page_icon="🗂️", layout="wide")
init_quantlab_db()
st.title("🗂️ Model Registry")
st.caption("Edit model roles (`Primary`, `Confirmatory`, `Regime`), govern lifecycle transitions, or delete obsolete models.")

models = list_model_definitions()
if not models:
    st.info("No models registered yet. Train a model in **Model Studio** to register it.")
    st.stop()

df = pd.DataFrame(models)

st.subheader("Pipeline Stage Overview")
stage_counts = df["current_status"].value_counts().to_dict()
s_cols = st.columns(6)
s_cols[0].metric("Trained / Val Pending", stage_counts.get("Trained", 0) + stage_counts.get("Validation Pending", 0))
s_cols[1].metric("Validation Passed", stage_counts.get("Validation Passed", 0))
s_cols[2].metric("Backtested", stage_counts.get("Backtested", 0))
s_cols[3].metric("Paper Trading", stage_counts.get("Paper Trading", 0))
s_cols[4].metric("Active (Trading)", stage_counts.get("Active", 0))
s_cols[5].metric("Rejected / Archived", stage_counts.get("Rejected", 0) + stage_counts.get("Archived", 0))

f1, f2 = st.columns(2)
sel_stages = f1.multiselect("Filter by Stage", sorted(df["current_status"].unique()), default=sorted(df["current_status"].unique()))
sel_roles = f2.multiselect("Filter by Role", sorted(df["model_role"].fillna("Primary").unique()), default=sorted(df["model_role"].fillna("Primary").unique()))
filtered_df = df[df["current_status"].isin(sel_stages) & df["model_role"].fillna("Primary").isin(sel_roles)]
st.dataframe(filtered_df, use_container_width=True, hide_index=True)

st.markdown("---")
filtered_models = [m for m in models if m["current_status"] in sel_stages and (m.get("model_role") or "Primary") in sel_roles] or models
model_map = {f"{m['model_name']} [{m.get('model_role', 'Primary')} | {m['current_status']}] ({m['model_id']})": m for m in filtered_models}
selected_label = st.selectbox("Select Model to Manage", list(model_map.keys()))
sel_model = model_map[selected_label]

c_left, c_right = st.columns([1, 1.4])

with c_left:
    st.subheader("Edit Model Role")
    curr_role = sel_model.get("model_role", "Primary")
    role_idx = MODEL_ROLES.index(curr_role) if curr_role in MODEL_ROLES else 0
    ROLE_LABELS = {
        "Primary": "Primary (Model A - Entry Signal)",
        "Confirmatory": "Confirmatory (Model B - Ranking/Filter)",
        "Regime": "Regime (Model C - Market State)",
    }
    new_role = st.selectbox(
        "Model Role",
        MODEL_ROLES,
        index=role_idx,
        format_func=lambda r: ROLE_LABELS.get(r, r),
    )
    if st.button("Save Model Role"):
        if new_role == curr_role:
            st.info("Role is already set to this value.")
        else:
            update_model_role(model_id=sel_model["model_id"], new_role=new_role)
            st.success(f"Updated `{sel_model['model_name']}` role to `{new_role}`.")
            st.rerun()

    st.markdown("---")
    st.subheader("Transition Lifecycle Status")
    curr_idx = MODEL_LIFECYCLE_STATUSES.index(sel_model["current_status"]) if sel_model["current_status"] in MODEL_LIFECYCLE_STATUSES else 0

    new_status = st.selectbox("New Lifecycle Status", MODEL_LIFECYCLE_STATUSES, index=curr_idx)
    notes = st.text_area("Transition Notes", value="Reviewed validation & backtest metrics.")
    if st.button("Update Lifecycle Status", type="primary"):
        if new_status == sel_model["current_status"]:
            st.warning("Selected status is already the current status.")
        else:
            update_model_status(
                model_id=sel_model["model_id"],
                new_status=new_status,
                notes=notes,
            )
            st.success(f"Updated `{sel_model['model_name']}` from `{sel_model['current_status']}` to `{new_status}`.")
            st.rerun()

    model_runs = [
        r for r in list_training_runs()
        if r["model_id"] == sel_model["model_id"] and r["status"] == "COMPLETED"
    ]
    if model_runs:
        latest_run = model_runs[0]
        curr_labels = get_run_state_labels(latest_run["run_id"])
        if curr_labels:
            st.markdown("---")
            st.subheader(f"Edit Class / Regime Labels (v{latest_run['version_number']})")
            edited_labels = {}
            for k, v in sorted(curr_labels.items()):
                edited_labels[k] = st.text_input(f"ID {k}", value=v, key=f"lbl_{latest_run['run_id']}_{k}")
            if st.button("Save State Labels"):
                update_run_state_labels(latest_run["run_id"], edited_labels)
                st.success("Updated state/class labels.")
                st.rerun()

with c_right:
    st.subheader(f"Status Audit Trail — {sel_model['model_name']}")
    history = get_model_status_history(sel_model["model_id"])
    if history:
        st.dataframe(pd.DataFrame(history), use_container_width=True, hide_index=True)
    else:
        st.info("No status history recorded.")

    st.markdown("---")
    st.subheader("🗑️ Delete Model")
    st.warning(
        f"Permanently deletes **`{sel_model['model_name']}`** (`{sel_model['model_id']}`), all its training runs, "
        "validation runs, backtest runs, and saved `.joblib`/`.json` artifacts on disk."
    )
    confirm_del = st.checkbox(f"I confirm I want to permanently delete `{sel_model['model_name']}`")
    if st.button("Delete Selected Model", disabled=not confirm_del):
        res = delete_model_definition(sel_model["model_id"])
        st.success(
            f"Deleted `{sel_model['model_name']}` ({res['runs_deleted']} training runs and {res['files_deleted']} artifact files removed)."
        )
        st.rerun()
