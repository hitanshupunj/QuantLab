"""Validation Lab — Out-of-sample, walk-forward, and unseen-stock validation."""

import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import pandas as pd
import plotly.express as px
import streamlit as st

from database.repositories.market_repo import get_market_data_summary
from database.repositories.model_repo import list_training_runs
from engines.data_loader import get_universe_symbols
from engines.progress import StreamlitProgressTracker
from engines.validation_engine import (
    get_validation_details,
    get_validation_outcome_stats,
    list_validation_runs,
    run_out_of_sample_validation,
    run_unseen_stock_validation,
    run_walk_forward_validation,
)
from ml.trainer import get_run_state_labels

st.set_page_config(page_title="Validation Lab | Quant Model Lab", page_icon="🔬", layout="wide")
st.title("🔬 Validation Lab")
st.caption("Evaluate trained models with purged out-of-sample splits, expanding walk-forward folds, and unseen stocks.")
top_val_helper_placeholder = st.empty()

runs = [r for r in list_training_runs() if r["status"] == "COMPLETED"]
if not runs:
    st.info("No completed training runs found. Train a model in **Model Studio** first.")
    st.stop()

summary = get_market_data_summary()
min_dt = pd.to_datetime(summary["daily_min_date"]).date()
max_dt = pd.to_datetime(summary["daily_max_date"]).date()

run_map = {
    f"{r['model_name']} v{r['version_number']} ({r['algorithm']} | {r['run_id']})": r
    for r in runs
}
sel_label = st.selectbox("Select Trained Run", list(run_map.keys()))
sel_run = run_map[sel_label]

st.info(
    f"Training window: **{sel_run['train_start_date']}** to **{sel_run['train_end_date']}** | "
    f"Objective: **{sel_run['objective']}** | Target: **{sel_run['target_name']}** (Horizon: {sel_run['horizon_days']}d)"
)

val_mode = st.radio(
    "Validation Method",
    ["out_of_sample", "walk_forward", "unseen_stock"],
    horizontal=True,
)

c1, c2, c3 = st.columns(3)
default_val_start = min(max_dt, (pd.to_datetime(sel_run["train_end_date"]) + pd.Timedelta(days=10)).date())
if val_mode == "walk_forward":
    default_val_start = max(min_dt, pd.to_datetime(sel_run["train_start_date"]).date())

val_start = c1.date_input("Validation Start Date", value=default_val_start, min_value=min_dt, max_value=max_dt)
val_end = c2.date_input("Validation End Date", value=max_dt, min_value=min_dt, max_value=max_dt)
purge_days = c3.number_input("Purge Gap (Trading Days)", min_value=0, max_value=60, value=int(sel_run["horizon_days"]))

n_folds = 3
unseen_symbols = []
if val_mode == "walk_forward":
    n_folds = st.slider("Walk-Forward Folds", min_value=2, max_value=6, value=3)
elif val_mode == "unseen_stock":
    all_syms = get_universe_symbols(mode="full", min_history_days=100)
    unseen_symbols = st.multiselect("Select Held-Out Unseen Symbols", all_syms, default=all_syms[:5] if len(all_syms) >= 5 else all_syms)

# Dynamic validation plan banner rendered at the top of the page
obj_name = sel_run["objective"]
if obj_name == "classification":
    metric_focus = "**BUY vs AVOID win-rate & return spread**, **Precision**, and **ROC-AUC** (> 0.52–0.55 indicates edge)."
elif obj_name in ("regression", "ranking"):
    metric_focus = "**Spearman IC** (> +0.03) and **Q5 (Top 20%) vs Q1 (Bottom 20%) forward return spread**."
else:
    metric_focus = "the **state/cluster distribution** and how observations segment across market regimes."

if val_mode == "out_of_sample":
    overlap_note = (
        f" *(Note: `{val_start}` overlaps `train_end_date` `{sel_run['train_end_date']}`, so the first **{purge_days}** trading days after training will be purged automatically.)*"
        if str(val_start) <= str(sel_run["train_end_date"])
        else ""
    )
    val_what = (
        f"Freezes **`{sel_run['model_name']} v{sel_run['version_number']}`** (`{sel_run['algorithm']}`) and evaluates it on future dates "
        f"**`{val_start}`** to **`{val_end}`** with a **{purge_days}-day purge gap**.{overlap_note}"
    )
    val_why = "Tests whether the trained model actually generalizes to unseen future market sessions without overfitting."
elif val_mode == "walk_forward":
    val_what = (
        f"Splits **`{val_start}`** to **`{val_end}`** into **{n_folds} expanding chronological folds**, retraining `{sel_run['algorithm']}` "
        f"on each past window and testing on the next unseen window (with a **{purge_days}-day purge gap**)."
    )
    val_why = "Stress-tests whether this model design works consistently across different market cycles (bull, bear, sideways) rather than one lucky period."
else:
    sym_preview = ", ".join(unseen_symbols[:5]) + ("..." if len(unseen_symbols) > 5 else "") if unseen_symbols else "None selected"
    val_what = (
        f"Evaluates the frozen **`{sel_run['model_name']} v{sel_run['version_number']}`** model on **{len(unseen_symbols)} held-out symbols** "
        f"({sym_preview}) from **`{val_start}`** to **`{val_end}`**."
    )
    val_why = "Checks whether the model learned universal market patterns rather than memorizing the specific stocks in its training set."

with top_val_helper_placeholder.container():
    st.info(
        f"**Current Validation Plan (`{val_mode}` · `{sel_run['model_name']} v{sel_run['version_number']}`)**\n\n"
        f"- **What this will do with your data:** {val_what}\n"
        f"- **What this proves for trading:** {val_why}\n"
        f"- **What to check in results:** Look at {metric_focus} If it holds up across years & sectors, proceed to **Strategy Backtester** on `{val_start}`–`{val_end}`."
    )

if st.button("🧪 Run Validation", type="primary"):
    tracker = StreamlitProgressTracker(f"Running {val_mode} validation...")
    try:
        if val_mode == "out_of_sample":
            res = run_out_of_sample_validation(
                run_id=sel_run["run_id"],
                val_start_date=val_start.strftime("%Y-%m-%d"),
                val_end_date=val_end.strftime("%Y-%m-%d"),
                purge_days=int(purge_days),
                progress_cb=tracker.update,
            )
            tracker.complete(f"OOS validation `{res['validation_id']}` complete!")
            st.success(f"Validation `{res['validation_id']}` completed ({res['num_observations']:,} observations).")
        elif val_mode == "walk_forward":
            res_list = run_walk_forward_validation(
                run_id=sel_run["run_id"],
                wf_start_date=val_start.strftime("%Y-%m-%d"),
                wf_end_date=val_end.strftime("%Y-%m-%d"),
                n_folds=int(n_folds),
                purge_days=int(purge_days),
                progress_cb=tracker.update,
            )
            tracker.complete(f"Walk-forward complete ({len(res_list)} folds)!")
            st.success(f"Walk-forward validation completed across {len(res_list)} folds.")
        else:
            if not unseen_symbols:
                tracker.fail("No unseen symbols selected.")
                st.error("Select at least one unseen symbol.")
            else:
                res = run_unseen_stock_validation(
                    run_id=sel_run["run_id"],
                    unseen_symbols=unseen_symbols,
                    val_start_date=val_start.strftime("%Y-%m-%d"),
                    val_end_date=val_end.strftime("%Y-%m-%d"),
                    progress_cb=tracker.update,
                )
                tracker.complete(f"Unseen-stock validation `{res['validation_id']}` complete!")
                st.success(f"Unseen-stock validation `{res['validation_id']}` completed ({res['num_observations']:,} observations).")
    except Exception as exc:
        tracker.fail(str(exc))
        st.error(f"Validation failed: {exc}")

st.markdown("---")
st.subheader("Validation History & Diagnostics")
val_runs = list_validation_runs(run_id=sel_run["run_id"])
if not val_runs:
    st.info("No validation runs yet for this model run.")
else:
    st.dataframe(pd.DataFrame(val_runs), use_container_width=True, hide_index=True)
    sel_val_id = st.selectbox("Inspect Validation ID", [v["validation_id"] for v in val_runs])
    details = get_validation_details(sel_val_id)
    out_stats = get_validation_outcome_stats(sel_val_id)
    m_df = pd.DataFrame(details["metrics"])
    overall_map = (
        dict(zip(m_df[m_df["segment_type"] == "overall"]["metric_name"], m_df[m_df["segment_type"] == "overall"]["metric_value"]))
        if not m_df.empty
        else {}
    )

    st.markdown("### 📊 Validation Summary & Plain-English Verdict")
    if out_stats.get("total_predictions", 0) > 0:
        st.caption(
            f"Tested **{out_stats['total_predictions']:,}** stock-day predictions across "
            f"**{out_stats['unique_symbols']}** stocks and **{out_stats['unique_dates']}** trading days."
        )

    if overall_map:
        priority_order = [
            "accuracy", "mean_confidence", "high_conf_accuracy", "roc_auc", "precision",
            "spearman_ic", "directional_accuracy", "r2", "rmse", "n_states", "anomaly_rate",
        ]
        ordered_keys = [k for k in priority_order if k in overall_map] + [
            k for k in overall_map if k not in priority_order
        ]
        show_keys = ordered_keys[:5]
        kpi_cols = st.columns(len(show_keys))
        for idx, m_name in enumerate(show_keys):
            m_val = overall_map[m_name]
            if m_val is None:
                disp = "N/A"
            elif m_name in ("accuracy", "mean_confidence", "high_conf_accuracy", "precision", "recall", "directional_accuracy", "anomaly_rate"):
                disp = f"{m_val * 100:.2f}%"
            else:
                disp = f"{m_val:.4f}"
            kpi_cols[idx].metric(m_name.replace("_", " ").title(), disp)

    state_labels = get_run_state_labels(sel_run["run_id"])

    # Plain-English interpretation & visual outcome breakdown
    if "classification" in out_stats:
        cs = out_stats["classification"]
        lbl_1 = state_labels.get(1, "BUY (1)")
        lbl_0 = state_labels.get(0, "AVOID (0)")
        edge_msg = (
            "Model shows a **positive predictive edge** over the market baseline."
            if cs["buy_win_rate_pct"] > cs["baseline_win_rate_pct"] and cs["return_spread_pct"] > 0
            else "Model edge is weak or flat on this split — consider tuning features, target threshold, or regime filters."
        )
        st.info(
            f"**What this means for trading:** When the model predicted **`{lbl_1}`** ({cs['buy_count']:,} signals), "
            f"the stock actually finished positive **{cs['buy_win_rate_pct']:.1f}%** of the time (vs **{cs['baseline_win_rate_pct']:.1f}%** overall market baseline) "
            f"with an average forward return of **{cs['buy_avg_return_pct']:+.2f}%**. "
            f"When it predicted **`{lbl_0}`** ({cs['avoid_count']:,} signals), the average forward return was **{cs['avoid_avg_return_pct']:+.2f}%** "
            f"(a **spread of {cs['return_spread_pct']:+.2f}%**). {edge_msg}"
        )
        c_left, c_right = st.columns(2)
        with c_left:
            comp_df = pd.DataFrame([
                {"Signal": f"1: {lbl_1}", "Signals": cs["buy_count"], "Win Rate (%)": round(cs["buy_win_rate_pct"], 2), "Avg Forward Return (%)": round(cs["buy_avg_return_pct"], 3)},
                {"Signal": f"0: {lbl_0}", "Signals": cs["avoid_count"], "Win Rate (%)": round(cs["avoid_win_rate_pct"], 2), "Avg Forward Return (%)": round(cs["avoid_avg_return_pct"], 3)},
            ])
            st.markdown("**Predicted Class Outcome Breakdown**")
            st.dataframe(comp_df, use_container_width=True, hide_index=True)
        with c_right:
            cm_df = pd.DataFrame([
                {"Actual \\ Predicted": f"Actual 1 ({lbl_1})", lbl_1: cs["tp"], lbl_0: cs["fn"]},
                {"Actual \\ Predicted": f"Actual 0 ({lbl_0})", lbl_1: cs["fp"], lbl_0: cs["tn"]},
            ])
            st.markdown("**Confusion Matrix (Counts)**")
            st.dataframe(cm_df, use_container_width=True, hide_index=True)

    elif "quintiles" in out_stats:
        q_df = pd.DataFrame(out_stats["quintiles"])
        spread = out_stats.get("top_bottom_spread_pct", 0.0)
        ic_val = overall_map.get("spearman_ic", 0.0) or 0.0
        st.info(
            f"**What this means for trading:** The model's **Spearman IC is {ic_val:+.4f}**. "
            f"The **Top 20% (Q5 Highest)** ranked stocks delivered an average forward return of **{q_df.iloc[-1]['avg_actual_return_pct']:+.2f}%** "
            f"vs **{q_df.iloc[0]['avg_actual_return_pct']:+.2f}%** for the **Bottom 20% (Q1 Lowest)** "
            f"(a **Q5 − Q1 spread of {spread:+.2f}%**)."
        )
        c_left, c_right = st.columns(2)
        with c_left:
            st.dataframe(q_df, use_container_width=True, hide_index=True)
        with c_right:
            fig_q = px.bar(q_df, x="quintile", y="avg_actual_return_pct", title="Average Actual Forward Return (%) by Predicted Quintile")
            st.plotly_chart(fig_q, use_container_width=True)

    elif "states" in out_stats:
        st_df = pd.DataFrame(out_stats["states"])
        st_df["regime_label"] = st_df["state_or_cluster"].apply(lambda s: state_labels.get(int(s), f"State {s}"))
        st_df = st_df[["state_or_cluster", "regime_label", "count", "share_pct", "avg_confidence"]]
        st.info(
            f"**What this means:** This unsupervised `{out_stats.get('objective')}` model assigned the **{out_stats['total_predictions']:,}** "
            f"validation observations across **{len(st_df)}** distinct states/clusters."
        )
        st.dataframe(st_df, use_container_width=True, hide_index=True)

    if not m_df.empty:
        col_a, col_b = st.columns(2)
        with col_a:
            st.markdown("**Overall Metrics Table**")
            st.dataframe(m_df[m_df["segment_type"] == "overall"], use_container_width=True, hide_index=True)
            period_df = m_df[m_df["segment_type"] == "period"]
            if not period_df.empty:
                st.markdown("**Metrics by Year**")
                st.dataframe(period_df.pivot(index="segment_key", columns="metric_name", values="metric_value"), use_container_width=True)
        with col_b:
            sec_df = m_df[m_df["segment_type"] == "sector"]
            if not sec_df.empty:
                st.markdown("**Sector Breakdown**")
                piv = sec_df.pivot(index="segment_key", columns="metric_name", values="metric_value")
                st.dataframe(piv, use_container_width=True)
                first_metric = piv.columns[0]
                fig = px.bar(piv.reset_index(), x="segment_key", y=first_metric, title=f"Sector {first_metric}")
                st.plotly_chart(fig, use_container_width=True)

    if details["predictions"]:
        with st.expander("Sample Predictions vs Actual Outcomes (Latest 500)"):
            st.dataframe(pd.DataFrame(details["predictions"]), use_container_width=True, hide_index=True)

st.markdown("---")
with st.expander("📖 Guide: What Each Validation Method Tests & How to Read Results", expanded=False):
    st.markdown(
        f"""
### Currently Selected Validation Method: `{val_mode}`

#### 1. `out_of_sample` (Chronological Future Holdout)
- **What it does:** Takes your already-trained model (without retraining it) and runs predictions on **future dates** after `train_end_date` (`{sel_run['train_end_date']}`).
- **What we are validating:** *"Does this model actually generalize to new, unseen market data after the period it was trained on?"*
- **Why Purge Gap (`{purge_days}` days) matters:** If your model predicts a 5-day forward return, the last 5 days of training overlap with the first days of validation. The purge gap skips those overlapping sessions so zero future label information leaks across the boundary.

#### 2. `walk_forward` (Expanding-Window Multi-Period Stress Test)
- **What it does:** Simulates real-world periodic retraining. It splits the selected date range into `N` chronological folds (e.g., Fold 1 trains on 2020–2021 and tests on 2022; Fold 2 trains on 2020–2022 and tests on 2023, etc., always with a purge gap).
- **What we are validating:** *"Is this strategy/algorithm consistently profitable across different market cycles (bull, bear, sideways), or did it just get lucky in one specific year?"*

#### 3. `unseen_stock` (Cross-Stock Generalization)
- **What it does:** Evaluates your trained model on **stocks that were NOT in its training universe** (e.g., trained on `NIFTY50`, tested on `WIPRO`, `LT`, or mid-caps).
- **What we are validating:** *"Did the model learn universal price/volume/momentum patterns, or did it just memorize the quirks of the specific stocks it trained on?"*

---

### How to Interpret Validation Metrics Before Backtesting
- **Classification (`accuracy`, `precision`, `recall`, `f1`, `roc_auc`):**
  - `roc_auc > 0.52–0.55` on out-of-sample daily equity data is meaningful; `0.50` is random coin-flip.
  - High `precision` means fewer false-positive buy signals when filtering by probability.
- **Regression / Ranking (`spearman_ic`, `pearson_ic`, `rmse`, `directional_accuracy`):**
  - `spearman_ic` (Information Coefficient) measures how well your predicted scores rank actual future returns. An OOS `spearman_ic` of `+0.03` to `+0.08` across many stocks/days can power a strong `top_n` rotation strategy.
- **Sector & Yearly Breakdown:**
  - Always check **Metrics by Year** and **Sector Breakdown**—a good model should not rely on a single lucky year or a single sector.
"""
    )

