"""Strategy Backtester — Simulate historical trading strategies with realistic costs."""

import json
import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from config.settings import DEFAULT_BENCHMARK_SYMBOL, DEFAULT_INITIAL_CAPITAL
from database.repositories.market_repo import get_market_data_summary, list_sectors
from database.repositories.model_repo import get_training_run, list_training_runs, update_model_status
from database.schema import init_quantlab_db
from engines.backtest_engine import (
    DEFAULT_COSTS_CONFIG,
    create_strategy_definition,
    get_backtest_details,
    list_backtest_runs,
    run_backtest,
)
from engines.data_loader import get_universe_symbols
from engines.progress import StreamlitProgressTracker
from ml.trainer import get_run_state_labels

st.set_page_config(page_title="Strategy Backtester | Quant Model Lab", page_icon="📈", layout="wide")
init_quantlab_db()
st.title("📈 Strategy Backtester")
st.caption("Simulate daily-bar portfolio execution (`T` close signal → `T+1` open entry) with Indian equity costs & `NIFTY50_EW` benchmark.")

runs = [r for r in list_training_runs() if r["status"] == "COMPLETED"]
if not runs:
    st.info("No completed training runs found. Train a model in **Model Studio** first.")
    st.stop()

summary = get_market_data_summary()
min_dt = pd.to_datetime(summary["daily_min_date"]).date()
max_dt = pd.to_datetime(summary["daily_max_date"]).date()

run_map = {
    f"[{r.get('model_role', 'Primary')}] {r['model_name']} v{r['version_number']} ({r['algorithm']} | {r['run_id']})": r
    for r in runs
}

primary_keys = [lbl for lbl, r in run_map.items() if r.get("model_role", "Primary") == "Primary"]
confirmatory_keys = [lbl for lbl, r in run_map.items() if r.get("model_role") == "Confirmatory"]
regime_keys = [lbl for lbl, r in run_map.items() if r.get("model_role") == "Regime"]

c1, c2 = st.columns(2)
with c1:
    st.subheader("1. Primary Model & Backtest Window")
    if not primary_keys:
        st.warning("No models are currently tagged as `Primary`. Change a model's role in **Model Registry** or train one in **Model Studio**.")
        st.stop()
    sel_label = st.selectbox("Primary Trading Model (Model A)", primary_keys)
    sel_run = run_map[sel_label]
    default_bt_start = min(max_dt, (pd.to_datetime(sel_run["train_end_date"]) + pd.Timedelta(days=7)).date())
    bt_start = st.date_input("Backtest Start Date", value=default_bt_start, min_value=min_dt, max_value=max_dt)
    bt_end = st.date_input("Backtest End Date", value=max_dt, min_value=min_dt, max_value=max_dt)
    initial_cap = st.number_input("Initial Capital (INR)", min_value=100_000.0, value=DEFAULT_INITIAL_CAPITAL, step=100_000.0)

    with st.expander("🎯 Backtest Stock Set (Universe, Sectors, F&O, Cap Tiers)", expanded=False):
        bt_univ_choice = st.selectbox(
            "Base Stock Set",
            ["model_default", "full", "sector", "individual"],
            format_func=lambda x: {
                "model_default": "Same as Model A Training Universe",
                "full": "All Active Stocks",
                "sector": "Selected Sectors / Universes",
                "individual": "Custom Symbols",
            }[x],
        )
        bt_sectors = None
        bt_custom_syms = None
        if bt_univ_choice == "sector":
            all_sec_names = [s["sector"] for s in list_sectors()]
            def_s = ["NIFTY50"] if "NIFTY50" in all_sec_names else all_sec_names[:1]
            bt_sectors = st.multiselect("Select Sectors", all_sec_names, default=def_s)
        elif bt_univ_choice == "individual":
            all_sym_opts = get_universe_symbols(mode="full", min_history_days=100)
            bt_custom_syms = st.multiselect("Select Symbols", all_sym_opts, default=all_sym_opts[:10])

        uf1, uf2 = st.columns(2)
        bt_cap_tiers = uf1.multiselect("Market-Cap Tier Filter (optional)", ["Large Cap", "Mid Cap", "Small Cap"], default=[])
        bt_only_fno = uf2.checkbox("Only F&O (Futures) Stocks", value=False)

        # Preview matched count
        u_cfg_preview = json.loads(sel_run["universe_config_json"])
        prev_mode = u_cfg_preview.get("mode", "full") if bt_univ_choice == "model_default" else bt_univ_choice
        prev_secs = u_cfg_preview.get("sectors") if bt_univ_choice == "model_default" else bt_sectors
        prev_syms = u_cfg_preview.get("custom_symbols") if bt_univ_choice == "model_default" else bt_custom_syms
        matched_syms = get_universe_symbols(
            mode=prev_mode,
            sectors=prev_secs,
            custom_symbols=prev_syms,
            min_history_days=int(u_cfg_preview.get("min_history_days", 500)),
            only_fno=bt_only_fno,
            cap_tiers=bt_cap_tiers or None,
        )
        st.caption(f"Matched Backtest Universe: **{len(matched_syms):,}** stocks")

    with st.expander("🔗 Multi-Model Combination (Optional: Model B Confirmatory + Model C Regime)", expanded=False):
        sec_options = ["None"] + confirmatory_keys
        sel_sec_label = st.selectbox("Secondary Confirmatory / Ranking Model (Model B)", sec_options, index=0)
        mb_c1, mb_c2 = st.columns(2)
        combo_mode = mb_c1.selectbox(
            "Model B Combination Mode",
            ["rank_blend", "prob_gate"],
            format_func=lambda m: "Rank Blend (Weighted)" if m == "rank_blend" else "Probability / Score Gate",
            disabled=sel_sec_label == "None",
        )
        if combo_mode == "rank_blend":
            primary_weight = mb_c2.slider(
                "Primary Model Weight",
                min_value=0.1,
                max_value=0.9,
                value=0.5,
                step=0.1,
                disabled=sel_sec_label == "None",
            )
            min_confirm_score = 0.55
        else:
            min_confirm_score = mb_c2.number_input(
                "Min Model B Score / Prob",
                min_value=-1.0,
                max_value=1.0,
                value=0.55,
                step=0.05,
                disabled=sel_sec_label == "None",
            )
            primary_weight = 0.5

        reg_options = ["None"] + regime_keys
        sel_reg_label = st.selectbox("Regime / Risk Filter Model (Model C)", reg_options, index=0)
        rc1, rc2 = st.columns(2)
        regime_scope = rc1.selectbox(
            "Regime Scope",
            ["market_mode", "per_stock"],
            format_func=lambda x: "Market-Wide (Avg / Mode)" if x == "market_mode" else "Per-Stock",
            disabled=sel_reg_label == "None",
        )
        regime_action = rc2.selectbox(
            "Action on Disallowed Regime",
            ["skip_entries", "half_size", "exit_and_cash"],
            format_func=lambda x: {
                "skip_entries": "Skip New Entries (Stay in Cash)",
                "half_size": "Half Position Size (0.5x)",
                "exit_and_cash": "Exit Open & Stay in Cash",
            }[x],
            disabled=sel_reg_label == "None",
        )

        allowed_regimes = [0, 1]
        regime_prob_range = (0.50, 1.00)
        reg_labels: dict[int, str] = {}
        if sel_reg_label != "None":
            reg_run = run_map[sel_reg_label]
            if reg_run["objective"] in ("regime_detection", "clustering", "anomaly_detection"):
                reg_labels = get_run_state_labels(reg_run["run_id"])
                state_opts = sorted(reg_labels.keys()) if reg_labels else [0, 1, 2]
                default_allowed = state_opts[:2] if len(state_opts) > 1 else state_opts
                allowed_regimes = st.multiselect(
                    "Allowed Regimes / States",
                    options=state_opts,
                    default=default_allowed,
                    format_func=lambda k: reg_labels.get(k, f"State {k}"),
                )
            elif reg_run["objective"] == "classification":
                regime_prob_range = st.slider(
                    "Allowed Bullish Probability Range (Model C)",
                    min_value=0.0,
                    max_value=1.0,
                    value=(0.50, 1.00),
                    step=0.05,
                )
            else:
                pr1, pr2 = st.columns(2)
                r_min = pr1.number_input("Min Regime Score", value=0.0, format="%.4f")
                r_max = pr2.number_input("Max Regime Score", value=1.0, format="%.4f")
                regime_prob_range = (float(r_min), float(r_max))

with c2:
    st.subheader("2. Strategy & Risk Rules")
    strat_name = st.text_input("Strategy Name", value=f"{sel_run['model_name']}_top10_5d")
    s1, s2, s3 = st.columns(3)
    selection_method = s1.selectbox("Selection Method", ["top_n", "min_prob", "min_return"])
    top_n = s2.number_input("Top N Stocks", min_value=1, max_value=50, value=10)
    holding_days = s3.number_input("Holding / Max Days", min_value=1, max_value=250, value=int(sel_run["horizon_days"]))

    EXIT_LABELS = {
        "holding_period": "Holding Period Only",
        "rsi_daily_below": "Daily RSI(14) Crosses Below X",
        "rsi_weekly_below": "Weekly RSI(14) Crosses Below X",
        "price_below_sma50": "Price Crosses Below Daily SMA(50)",
    }
    e1, e2, e3 = st.columns(3)
    exit_mode = e1.selectbox("Exit Rule", list(EXIT_LABELS.keys()), format_func=lambda k: EXIT_LABELS[k])
    rsi_threshold = e2.number_input(
        "RSI Exit Threshold (X)",
        min_value=10.0,
        max_value=80.0,
        value=45.0,
        step=5.0,
        disabled=exit_mode not in ("rsi_daily_below", "rsi_weekly_below"),
    )
    enforce_max_hold = e3.checkbox(
        "Cap at Max Holding Days",
        value=True,
        disabled=exit_mode == "holding_period",
    )

    r1, r2, r3 = st.columns(3)
    min_prob = r1.number_input("Min Probability (if min_prob)", min_value=0.0, max_value=1.0, value=0.55, step=0.05)
    max_alloc_pct = r2.number_input("Max Position Weight", min_value=0.02, max_value=1.0, value=0.15, step=0.05)
    non_overlapping = r3.checkbox("Non-Overlapping Positions", value=True)

    ALLOC_LABELS = {
        "compounded_equal": "Compounded Equity (Dynamic %)",
        "fixed_initial": "Fixed Capital (Non-Compounded)",
        "score_weighted": "Signal-Score Weighted (Compounded)",
    }
    ENTRY_LABELS = {
        "next_open": "Every Trading Day (Next Open)",
        "weekly_open": "Weekly Rebalance (First Day of Week)",
    }
    a1, a2 = st.columns(2)
    allocation_method = a1.selectbox("Position Sizing", list(ALLOC_LABELS.keys()), format_func=lambda k: ALLOC_LABELS[k])
    entry_timing = a2.selectbox("Entry Schedule", list(ENTRY_LABELS.keys()), format_func=lambda k: ENTRY_LABELS[k])

    x1, x2, x3 = st.columns(3)
    use_sl = x1.checkbox("Stop Loss (%)", value=False)
    sl_val = x1.number_input("SL %", min_value=0.5, max_value=30.0, value=5.0, disabled=not use_sl)
    use_tp = x2.checkbox("Take Profit (%)", value=False)
    tp_val = x2.number_input("TP %", min_value=0.5, max_value=50.0, value=10.0, disabled=not use_tp)
    slippage_bps = x3.number_input("Slippage (bps)", min_value=0.0, max_value=50.0, value=5.0)

if st.button("▶️ Run Backtest", type="primary", use_container_width=True):
    if bt_start >= bt_end:
        st.error("Backtest Start Date must be earlier than End Date.")
    else:
        tracker = StreamlitProgressTracker(f"Backtesting {strat_name.strip()}...")
        try:
            costs = dict(DEFAULT_COSTS_CONFIG)
            costs["slippage_pct"] = slippage_bps / 10000.0
            exit_rules = {
                "mode": exit_mode,
                "rsi_threshold": float(rsi_threshold),
                "enforce_max_holding": bool(enforce_max_hold) if exit_mode != "holding_period" else True,
            }
            combo_config = {}
            if sel_sec_label != "None":
                combo_config["ranking_run_id"] = run_map[sel_sec_label]["run_id"]
                combo_config["combo_mode"] = combo_mode
                combo_config["primary_weight"] = float(primary_weight)
                combo_config["min_confirm_score"] = float(min_confirm_score)
            if sel_reg_label != "None":
                combo_config["regime_run_id"] = run_map[sel_reg_label]["run_id"]
                combo_config["regime_scope"] = regime_scope
                combo_config["regime_action"] = regime_action
                combo_config["allowed_regimes"] = [int(x) for x in allowed_regimes]
                combo_config["regime_prob_range"] = [float(regime_prob_range[0]), float(regime_prob_range[1])]

            sid = create_strategy_definition(
                strategy_name=strat_name.strip(),
                selection_method=selection_method,
                top_n=int(top_n),
                min_probability=float(min_prob) if selection_method == "min_prob" else None,
                allocation_method=allocation_method,
                max_allocation_pct=float(max_alloc_pct),
                holding_days=int(holding_days),
                entry_timing=entry_timing,
                stop_loss_pct=(sl_val / 100.0) if use_sl else None,
                take_profit_pct=(tp_val / 100.0) if use_tp else None,
                non_overlapping=non_overlapping,
                costs_config=costs,
                exit_rules=exit_rules,
                combo_config=combo_config or None,
            )
            bt_res = run_backtest(
                run_id=sel_run["run_id"],
                strategy_id=sid,
                backtest_start_date=bt_start.strftime("%Y-%m-%d"),
                backtest_end_date=bt_end.strftime("%Y-%m-%d"),
                initial_capital=float(initial_cap),
                benchmark_symbol=DEFAULT_BENCHMARK_SYMBOL,
                universe_mode=None if bt_univ_choice == "model_default" else bt_univ_choice,
                sectors=bt_sectors if bt_univ_choice == "sector" else None,
                custom_symbols=bt_custom_syms if bt_univ_choice == "individual" else None,
                only_fno=bt_only_fno,
                cap_tiers=bt_cap_tiers or None,
                progress_cb=tracker.update,
            )
            tracker.complete(f"Backtest `{bt_res['backtest_id']}` complete!")
            st.success(f"Backtest `{bt_res['backtest_id']}` completed!")
            reg_counts = bt_res.get("regime_day_counts") or {}
            reg_score_sum = bt_res.get("regime_score_summary") or {}
            if reg_counts:
                named_counts = {reg_labels.get(k, f"State {k}"): v for k, v in reg_counts.items()}
                st.info(f"Regime distribution during backtest: `{named_counts}`")
                if bt_res["metrics"].get("total_trades", 0) == 0:
                    st.warning(
                        f"0 trades were executed because your Regime Filter filtered out all signals. "
                        f"Include active regime(s) from `{named_counts}` or switch Regime Action to `Half Position Size (0.5x)`."
                    )
            elif reg_score_sum:
                st.info(
                    f"Continuous Regime Score summary — Min: `{reg_score_sum['min']:.3f}`, "
                    f"Mean: `{reg_score_sum['mean']:.3f}`, Max: `{reg_score_sum['max']:.3f}`, "
                    f"Allowed: `{reg_score_sum['pct_allowed']:.1f}%` of rows."
                )
        except Exception as exc:
            tracker.fail(str(exc))
            st.error(f"Backtest failed: {exc}")

st.markdown("---")
st.subheader("Backtest Results")
bt_runs = list_backtest_runs()
if not bt_runs:
    st.info("No backtest runs recorded yet.")
    st.stop()

st.dataframe(
    pd.DataFrame(bt_runs)[["backtest_id", "model_name", "strategy_name", "backtest_start_date", "backtest_end_date", "initial_capital", "created_at"]],
    use_container_width=True,
    hide_index=True,
)

sel_bt_id = st.selectbox("Inspect Backtest ID", [b["backtest_id"] for b in bt_runs])
details = get_backtest_details(sel_bt_id)
m = details["metrics"]

m1, m2, m3, m4, m5, m6 = st.columns(6)
m1.metric("Total Return", f"{m.get('total_return_pct', 0):.2f}%")
m2.metric("CAGR", f"{m.get('cagr_pct', 0):.2f}%")
m3.metric("Benchmark Return", f"{m.get('benchmark_return_pct', 0):.2f}%")
m4.metric("Alpha", f"{m.get('alpha_pct', 0):.2f}%")
m5.metric("Sharpe Ratio", f"{m.get('sharpe_ratio', 0):.2f}")
m6.metric("Max Drawdown", f"{m.get('max_drawdown_pct', 0):.2f}%")

n1, n2, n3, n4, n5, n6 = st.columns(6)
n1.metric("Win Rate", f"{m.get('win_rate_pct', 0):.1f}% ({int(m.get('total_trades', 0))} trades)")
n2.metric("Profit Factor", f"{m.get('profit_factor', 0):.2f}")
n3.metric("Avg Trade Return", f"{m.get('avg_trade_return_pct', 0):.2f}%")
n4.metric("Sortino Ratio", f"{m.get('sortino_ratio', 0):.2f}")
n5.metric("Calmar Ratio", f"{m.get('calmar_ratio', 0):.2f}")
n6.metric("Final Equity", f"₹{m.get('final_equity', 0):,.0f}")

bt_run_info = get_training_run(details["run"]["run_id"])
if bt_run_info:
    st.caption(f"Primary Model: **{bt_run_info['model_name']}** | Current Stage: **`{bt_run_info['model_status']}`**")
    p1, p2, p3, _ = st.columns([1.2, 1.3, 1.0, 2.5])
    if p1.button("📝 Move to Paper Trading"):
        update_model_status(bt_run_info["model_id"], "Paper Trading", run_id=bt_run_info["run_id"], notes=f"Promoted after backtest {sel_bt_id}")
        st.success(f"`{bt_run_info['model_name']}` moved to **Paper Trading**.")
        st.rerun()
    if p2.button("✅ Confirm for Trading (Active)", type="primary"):
        update_model_status(bt_run_info["model_id"], "Active", run_id=bt_run_info["run_id"], notes=f"Confirmed for trading after backtest {sel_bt_id}")
        st.success(f"`{bt_run_info['model_name']}` is now **Active** for trading!")
        st.rerun()
    if p3.button("❌ Reject Model"):
        update_model_status(bt_run_info["model_id"], "Rejected", run_id=bt_run_info["run_id"], notes=f"Rejected after backtest {sel_bt_id}")
        st.warning(f"`{bt_run_info['model_name']}` marked as **Rejected**.")
        st.rerun()

port_df = pd.DataFrame(details["portfolio"])
bench_df = pd.DataFrame(details["benchmark"])

if not port_df.empty:
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=port_df["trade_date"], y=port_df["total_equity"], name="Strategy Equity", line=dict(width=2.5)))
    if not bench_df.empty:
        fig.add_trace(go.Scatter(x=bench_df["trade_date"], y=bench_df["benchmark_equity"], name=DEFAULT_BENCHMARK_SYMBOL, line=dict(dash="dash")))
    fig.update_layout(title="Portfolio Equity Curve vs Benchmark", xaxis_title="Date", yaxis_title="Equity (INR)")
    st.plotly_chart(fig, use_container_width=True)

    dd_fig = go.Figure()
    dd_fig.add_trace(go.Scatter(x=port_df["trade_date"], y=port_df["drawdown_pct"], fill="tozeroy", name="Drawdown %", line=dict(color="crimson")))
    dd_fig.update_layout(title="Strategy Drawdown (%)", xaxis_title="Date", yaxis_title="Drawdown %")
    st.plotly_chart(dd_fig, use_container_width=True)

if details["trades"]:
    with st.expander(f"Completed Trades ({len(details['trades'])})"):
        st.dataframe(pd.DataFrame(details["trades"]), use_container_width=True, hide_index=True)
