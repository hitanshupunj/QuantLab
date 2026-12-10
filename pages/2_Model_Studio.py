"""Model Studio — Configure datasets, features, targets, and train ML models."""

import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import pandas as pd
import plotly.express as px
import streamlit as st

from config.settings import DEFAULT_MIN_HISTORY_DAYS, DEFAULT_RANDOM_SEED, MODEL_ROLES
from database.repositories.market_repo import get_market_data_summary, list_sectors
from engines.data_loader import get_universe_symbols
from engines.feature_engine import FEATURE_GROUPS, get_available_feature_names
from engines.label_engine import TARGET_DEFINITIONS
from engines.progress import StreamlitProgressTracker
from ml.factory import get_default_hyperparameters, list_algorithms, list_objectives
from ml.trainer import default_class_labels, train_model_pipeline

st.set_page_config(page_title="Model Studio | Quant Model Lab", page_icon="🧠", layout="wide")
st.title("🧠 Model Studio")
st.caption("Configure universe, features, targets, and hyperparameters to train versioned ML models.")
top_helper_placeholder = st.empty()

summary = get_market_data_summary()
sectors_info = list_sectors()
sector_names = [s["sector"] for s in sectors_info]

c_left, c_right = st.columns([1.2, 1.0])

with c_left:
    st.subheader("1. Model & Objective")
    m_c1, m_c2 = st.columns([1.4, 1.0])
    model_name = m_c1.text_input("Model Name", value="nifty_momentum_xgb")
    objective = st.selectbox("ML Objective", list_objectives(), index=0)
    default_role_idx = (
        2 if objective in ("regime_detection", "clustering", "anomaly_detection")
        else (1 if objective == "ranking" else 0)
    )
    ROLE_LABELS = {
        "Primary": "Primary (Model A - Entry Signal)",
        "Confirmatory": "Confirmatory (Model B - Ranking/Filter)",
        "Regime": "Regime (Model C - Market State)",
    }
    model_role = m_c2.selectbox(
        "Model Role",
        MODEL_ROLES,
        index=default_role_idx,
        format_func=lambda r: ROLE_LABELS.get(r, r),
    )
    algorithms = list_algorithms(objective)
    algorithm = st.selectbox("Algorithm", algorithms, index=min(4, len(algorithms) - 1) if objective == "classification" else 0)
    description = st.text_area("Description (optional)", value="Multi-timeframe technical & relative-strength model", height=68)

    st.subheader("2. Universe & Date Range")
    u_col1, u_col2 = st.columns(2)
    universe_mode = u_col1.selectbox("Universe Mode", ["sector", "full", "individual"], index=0)
    min_hist = u_col2.number_input("Min History Days", min_value=100, max_value=1500, value=DEFAULT_MIN_HISTORY_DAYS, step=50)

    selected_sectors = []
    custom_symbols = []
    if universe_mode == "sector":
        default_sec = ["NIFTY50"] if "NIFTY50" in sector_names else sector_names[:1]
        selected_sectors = st.multiselect("Select Sectors / Universes", sector_names, default=default_sec)
    elif universe_mode == "individual":
        all_syms = get_universe_symbols(mode="full", min_history_days=100)
        custom_symbols = st.multiselect("Select Symbols", all_syms, default=all_syms[:5] if len(all_syms) >= 5 else all_syms)

    d_col1, d_col2 = st.columns(2)
    min_dt = pd.to_datetime(summary["daily_min_date"]).date()
    max_dt = pd.to_datetime(summary["daily_max_date"]).date()
    default_start = max(min_dt, pd.to_datetime("2019-01-01").date())
    default_end = min(max_dt, pd.to_datetime("2024-06-30").date())
    train_start = d_col1.date_input("Train Start Date", value=default_start, min_value=min_dt, max_value=max_dt)
    train_end = d_col2.date_input("Train End Date", value=default_end, min_value=min_dt, max_value=max_dt)

with c_right:
    st.subheader("3. Feature Engineering")
    group_choices = [g for g in FEATURE_GROUPS if g != "weekly"]
    selected_groups = st.multiselect("Feature Groups", group_choices, default=group_choices)
    include_weekly = st.checkbox("Include Multi-Timeframe Weekly Indicators (Zero Lookahead)", value=True)
    avail_features = get_available_feature_names(selected_groups, include_weekly=include_weekly)
    selected_features = st.multiselect("Individual Features (leave all or subset)", avail_features, default=avail_features)

    st.subheader("4. Target & Training Options")
    matching_targets = [
        k for k, v in TARGET_DEFINITIONS.items() if v.get("objective") == objective
    ] or list(TARGET_DEFINITIONS.keys())
    if objective in ("classification", "regression", "ranking"):
        target_name = st.selectbox("Target Definition", matching_targets)
        default_h = TARGET_DEFINITIONS[target_name].get("horizon_days", 5)
        default_th = TARGET_DEFINITIONS[target_name].get("threshold", 0.0)
        t_c1, t_c2 = st.columns(2)
        horizon_days = t_c1.number_input("Horizon (Trading Days)", min_value=1, max_value=60, value=int(default_h))
        threshold = t_c2.number_input("Return Threshold (e.g. 0.02 = 2%)", value=float(default_th), format="%.4f")
        class_labels_input = None
        if objective == "classification":
            def_lbls = default_class_labels(target_name, float(threshold))
            lc1, lc2 = st.columns(2)
            lbl_1 = lc1.text_input("Label for Class 1 (Positive)", value=def_lbls["1"])
            lbl_0 = lc2.text_input("Label for Class 0 (Negative)", value=def_lbls["0"])
            class_labels_input = {"0": lbl_0.strip() or def_lbls["0"], "1": lbl_1.strip() or def_lbls["1"]}
    else:
        target_name = objective
        horizon_days = 5
        threshold = 0.0
        class_labels_input = None
        st.info(f"Unsupervised objective `{objective}` uses feature matrix directly without forward target labels. States are auto-named after training.")

    defaults = get_default_hyperparameters(objective, algorithm)
    with st.expander("Hyperparameters & Tuning"):
        hp_overrides = {}
        for k, v in defaults.items():
            if isinstance(v, bool):
                hp_overrides[k] = st.checkbox(k, value=v)
            elif isinstance(v, int):
                hp_overrides[k] = st.number_input(k, value=v)
            elif isinstance(v, float):
                hp_overrides[k] = st.number_input(k, value=v, format="%.4f")
            else:
                hp_overrides[k] = st.text_input(k, value=str(v))

        opt_c1, opt_c2, opt_c3 = st.columns(3)
        use_optuna = opt_c1.checkbox("Tune with Optuna", value=False)
        optuna_trials = opt_c2.number_input("Optuna Trials", min_value=3, max_value=50, value=8)
        run_cv = opt_c3.checkbox("Run Purged CV", value=True)
        excl_corp = st.checkbox("Exclude Corporate-Action Spike Windows (±5d)", value=True)
        seed = st.number_input("Random Seed", value=DEFAULT_RANDOM_SEED, step=1)

# Dynamic helper banner rendered at the top of the page
if universe_mode == "sector":
    univ_desc = f"sectors **{', '.join(selected_sectors) if selected_sectors else 'None selected'}**"
elif universe_mode == "individual":
    univ_desc = f"**{len(custom_symbols)}** selected symbols"
else:
    univ_desc = "**all active stocks**"

feat_desc = f"**{len(selected_features)}** features ({'including' if include_weekly else 'excluding'} weekly indicators)"

if objective == "classification":
    what_it_does = (
        f"Trains **`{algorithm}`** on {univ_desc} from **`{train_start}`** to **`{train_end}`** using {feat_desc} "
        f"to predict the probability (`0` to `1`) of **`{target_name}`** (horizon: **{horizon_days}d**, threshold: **{threshold:.2%}**)."
    )
    how_it_helps = (
        "Separates high-probability bullish setups from weak setups, outputting a calibrated confidence score for every stock each day."
    )
    how_to_backtest = (
        f"In **Strategy Backtester**, select this trained run, set **Holding Days = {horizon_days}**, and use either "
        f"`top_n` (buy top 10 highest-probability stocks) or `min_prob` (e.g., `>= 0.55–0.65`) with `NIFTY50_EW` as your benchmark."
    )
elif objective == "regression":
    what_it_does = (
        f"Trains **`{algorithm}`** on {univ_desc} from **`{train_start}`** to **`{train_end}`** using {feat_desc} "
        f"to forecast the continuous value of **`{target_name}`** over a **{horizon_days}-day** horizon."
    )
    how_it_helps = (
        "Estimates expected return magnitude (or future volatility), letting you compare upside across stocks rather than just up/down."
    )
    how_to_backtest = (
        f"In **Strategy Backtester**, set **Holding Days = {horizon_days}** and use `top_n` (buy stocks with highest predicted return) "
        f"or `min_return` to only enter when expected upside exceeds your transaction costs."
    )
elif objective == "ranking":
    what_it_does = (
        f"Trains **`{algorithm}`** on {univ_desc} from **`{train_start}`** to **`{train_end}`** using {feat_desc} "
        f"to score and rank stocks cross-sectionally (`0.0` to `1.0`) for **`{target_name}`** over **{horizon_days}d**."
    )
    how_it_helps = (
        "Identifies relative outperformers on any given day, even when the broader market is flat or choppy."
    )
    how_to_backtest = (
        f"In **Strategy Backtester**, use **`top_n`** (e.g., Top 5 or Top 10 stocks) with **Holding Days = {horizon_days}** and compare Alpha vs `NIFTY50_EW`."
    )
elif objective == "regime_detection":
    what_it_does = (
        f"Fits an unsupervised **`{algorithm}`** on {univ_desc} from **`{train_start}`** to **`{train_end}`** using {feat_desc} "
        f"to discover hidden market regimes (e.g., Bull/Trending vs Sideways vs High-Vol Stress) without forward labels."
    )
    how_it_helps = (
        "Reveals what market environment each day belongs to so you know when trend/momentum strategies thrive vs when to reduce risk."
    )
    how_to_backtest = (
        "First inspect state distributions in **Validation Lab** to see which regime ID corresponds to Bull vs High-Vol Bear; "
        "in **Strategy Backtester**, treat this model as a regime/state explorer rather than a direct `top_n` stock picker."
    )
elif objective == "clustering":
    what_it_does = (
        f"Fits **`{algorithm}`** on {univ_desc} from **`{train_start}`** to **`{train_end}`** using {feat_desc} "
        f"to group stock-days into behavioral clusters based on similar technical profiles."
    )
    how_it_helps = (
        "Groups stocks into archetypes (e.g., oversold bounce vs momentum breakout) so you can study which setup behaves best."
    )
    how_to_backtest = (
        "Inspect cluster shares in **Validation Lab** first; use supervised (`classification`/`ranking`) models for direct `top_n` trade execution."
    )
else:  # anomaly_detection
    what_it_does = (
        f"Fits **`{algorithm}`** on {univ_desc} from **`{train_start}`** to **`{train_end}`** using {feat_desc} "
        f"to flag rare, out-of-distribution price/volume days (`1` = anomaly, `0` = normal)."
    )
    how_it_helps = (
        "Highlights unusual institutional volume spikes, gap shocks, or abnormal volatility regimes."
    )
    how_to_backtest = (
        "Inspect anomaly rates in **Validation Lab** to spot extreme market events; use it as a risk filter or event scanner."
    )

with top_helper_placeholder.container():
    st.info(
        f"**Current Selection Plan (`{objective}` · `{algorithm}`)**\n\n"
        f"- **What this will do with your data:** {what_it_does}\n"
        f"- **How this helps in the market:** {how_it_helps}\n"
        f"- **How to backtest the result:** {how_to_backtest}"
    )

st.markdown("---")
if st.button("🚀 Train Model", type="primary", use_container_width=True):
    if not model_name.strip():
        st.error("Please enter a valid Model Name.")
    elif train_start >= train_end:
        st.error("Train Start Date must be earlier than Train End Date.")
    else:
        tracker = StreamlitProgressTracker(f"Training {model_name.strip()} ({algorithm})...")
        try:
            result = train_model_pipeline(
                model_name=model_name.strip(),
                objective=objective,
                algorithm=algorithm,
                universe_mode=universe_mode,
                sectors=selected_sectors,
                custom_symbols=custom_symbols,
                min_history_days=int(min_hist),
                train_start_date=train_start.strftime("%Y-%m-%d"),
                train_end_date=train_end.strftime("%Y-%m-%d"),
                feature_groups=selected_groups,
                selected_features=selected_features,
                include_weekly=include_weekly,
                target_name=target_name,
                horizon_days=int(horizon_days),
                threshold=float(threshold),
                hyperparameters=hp_overrides,
                use_optuna=use_optuna,
                optuna_trials=int(optuna_trials),
                run_cv=run_cv,
                exclude_corporate_actions=excl_corp,
                random_seed=int(seed),
                description=description,
                model_role=model_role,
                class_labels=class_labels_input,
                progress_cb=tracker.update,
            )
            tracker.complete(
                f"Training completed! Run `{result['run_id']}` (v{result['version_number']}) in {result['duration_seconds']}s"
            )
            st.success(
                f"Training completed! Run ID: `{result['run_id']}` (Version {result['version_number']}) "
                f"in {result['duration_seconds']}s — {result['num_stocks']} stocks, "
                f"{result['num_observations']:,} observations, {result['num_features']} features."
            )
            if result.get("state_labels"):
                st.subheader("Discovered Class / Regime Labels")
                st.dataframe(
                    pd.DataFrame([{"ID": k, "Legible Label": v} for k, v in result["state_labels"].items()]),
                    use_container_width=True,
                    hide_index=True,
                )

            tm = result["train_metrics"]
            cm = result["cv_metrics"] or {}
            kpi_items = []
            if "accuracy" in tm:
                kpi_items.append(("Train Accuracy", f"{tm['accuracy'] * 100:.2f}%"))
            elif "directional_accuracy" in tm:
                kpi_items.append(("Train Dir. Accuracy", f"{tm['directional_accuracy'] * 100:.2f}%"))
            if "mean_confidence" in tm:
                kpi_items.append(("Train Mean Confidence", f"{tm['mean_confidence'] * 100:.2f}%"))
            if "high_conf_accuracy" in tm:
                kpi_items.append(("Train High-Conf Acc (≥60%)", f"{tm['high_conf_accuracy'] * 100:.2f}%"))
            if "accuracy" in cm:
                kpi_items.append(("CV Accuracy", f"{cm['accuracy'] * 100:.2f}%"))
            if "mean_confidence" in cm:
                kpi_items.append(("CV Mean Confidence", f"{cm['mean_confidence'] * 100:.2f}%"))
            if kpi_items:
                k_cols = st.columns(len(kpi_items))
                for i, (lbl, val) in enumerate(kpi_items):
                    k_cols[i].metric(lbl, val)

            m_col1, m_col2 = st.columns(2)
            with m_col1:
                st.subheader("Train Metrics")
                st.dataframe(
                    pd.DataFrame([{"metric": k, "value": round(v, 4)} for k, v in result["train_metrics"].items()]),
                    use_container_width=True,
                    hide_index=True,
                )
            with m_col2:
                st.subheader("In-Sample Purged CV Metrics")
                if result["cv_metrics"]:
                    st.dataframe(
                        pd.DataFrame([{"metric": k, "value": round(v, 4)} for k, v in result["cv_metrics"].items()]),
                        use_container_width=True,
                        hide_index=True,
                    )
                else:
                    st.info("CV skipped or insufficient folds.")

            if result["feature_importances"]:
                st.subheader("Top Feature Importances")
                imp_df = pd.DataFrame(result["feature_importances"][:20])
                fig = px.bar(
                    imp_df.iloc[::-1],
                    x="importance_pct",
                    y="feature",
                    orientation="h",
                    title="Top 20 Features (%)",
                )
                st.plotly_chart(fig, use_container_width=True)
        except Exception as exc:
            tracker.fail(str(exc))
            st.error(f"Training failed: {exc}")

st.markdown("---")
with st.expander("📖 Guide: What Each ML Objective & Option Does in the Market (with Trading Examples)", expanded=False):
    st.markdown(
        f"""
### Currently Selected Objective: `{objective}`

#### 1. `classification` — Predict Direction or Event Probability (`0` or `1`)
- **What the model learns:** Learns combinations of technical indicators, price action, and relative strength that precede a positive move (e.g., `positive_5d_return` = price closes higher 5 trading days after next-open entry, or `breakout_n_day` = stock hits +3% within N days).
- **Market Example:** *"Given RSI14, ADX14, relative volume, and weekly trend slope today, what is the probability (`0.0` to `1.0`) that RELIANCE or TCS will finish positive over the next 5 sessions?"*
- **How to use in trading:** In **Strategy Backtester**, set `min_prob` (e.g., `>= 0.60`) or `top_n` ranked by predicted probability to take high-conviction long entries.

#### 2. `regression` — Predict Magnitude of Future Return or Volatility
- **What the model learns:** Predicts a continuous number such as expected forward return (`expected_5d_return` = +0.025 means +2.5%) or expected volatility (`future_volatility`).
- **Market Example:** *"How much percentage return is each NIFTY50 stock expected to deliver over the next 10 trading days, or how volatile will it be?"*
- **How to use in trading:** Rank stocks by expected return to buy the highest-upside candidates, or use predicted volatility to size positions smaller in turbulent stocks.

#### 3. `ranking` — Cross-Sectional Relative Stock Ranking
- **What the model learns:** Instead of predicting exact return, it learns to rank all stocks in the universe against each other on each trading day (`forward_return_rank` from `0.0` to `1.0`).
- **Market Example:** *"Across all 50 NIFTY50 stocks today, which 5–10 stocks are most likely to outperform the rest of the pack over the next 5 days—even if the overall market is flat?"*
- **How to use in trading:** Ideal for `top_n` long-only rotation strategies (e.g., buy the top 10 highest-ranked stocks every 5 days).

#### 4. `regime_detection` — Discover Hidden Market States (`gaussian_hmm`, `gaussian_mixture`)
- **What the model learns:** Unsupervised model (no forward label needed) that groups market days into hidden regimes (e.g., **State 0: Low-Vol Uptrend / Bull**, **State 1: Sideways / Mean-Reverting**, **State 2: High-Vol Selloff / Bear**) based on volatility, trend, and momentum features.
- **Market Example:** *"Is the market currently in a calm trending regime where breakouts work, or a high-volatility stress regime where breakouts fail?"*
- **How to use in trading:** Use detected regimes as a **risk filter or meta-signal**—for example, deploy full capital in Bull regimes, tighten stop-losses in Sideways regimes, or stay in cash / reduce exposure during High-Vol Bear regimes.

#### 5. `clustering` — Group Similar Market/Stock Behaviors (`kmeans`, `gaussian_mixture`)
- **What the model learns:** Groups stock-days with similar indicator profiles into `n_clusters` clusters (e.g., *"Oversold high-volume reversals"*, *"Steady low-vol compounders"*, *"Overextended high-momentum leaders"*).
- **Market Example:** *"Which behavioral archetype does this stock belong to right now?"*
- **How to use in trading:** Discover which cluster historically produces the best risk-adjusted returns, and restrict your trades to favorable clusters.

#### 6. `anomaly_detection` — Flag Unusual Market Behavior (`isolation_forest`)
- **What the model learns:** Identifies rare, out-of-distribution combinations of volume, gap, range, and volatility (`1` = anomaly, `0` = normal).
- **Market Example:** *"Is today's price/volume action an abnormal institutional accumulation spike, earnings shock, or liquidity event?"*
- **How to use in trading:** Use as a **risk guard** (skip trades on anomalous days) or as a **breakout scanner** to inspect unusual volume/price events.

---

### Key Training Options Explained
- **Universe Mode (`sector` / `full` / `individual`):** Controls which stocks the model learns from. Training on `NIFTY50` learns large-cap behavior; `full` learns across all stocks meeting `Min History Days`.
- **Include Weekly Indicators (Zero Lookahead):** Attaches *only completed* prior-week indicators (RSI, SMA slopes, 20W/50W high distance) to each daily row so the model sees both short-term and higher-timeframe trend without any future leakage.
- **Exclude Corporate-Action Spike Windows (±5d):** Automatically removes ±5 trading days around ≥40% single-day jumps (splits/bonuses/unadjusted events) so the model never learns fake 50% drops/gains.
- **Run Purged CV:** Splits your training window into chronological expanding folds with a `horizon_days` gap between train and validation to measure stability before you even touch out-of-sample data.
- **Tune with Optuna:** Automatically searches hyperparameters on a chronological purged split inside your training window to maximize `ROC-AUC` (classification) or `Spearman IC` (regression/ranking).
"""
    )

