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
    delete_master_strategy,
    get_backtest_details,
    list_backtest_runs,
    list_master_strategies,
    replay_master_strategy,
    run_backtest,
    save_master_strategy_from_backtest,
    update_master_strategy,
)
from engines.data_loader import get_universe_symbols
from engines.progress import StreamlitProgressTracker
from ml.trainer import get_run_state_labels

st.set_page_config(page_title="Strategy Backtester | Quant Model Lab", page_icon="📈", layout="wide")
init_quantlab_db()
st.title("📈 Strategy Backtester")
st.caption("Simulate daily-bar portfolio execution (`T` close signal → `T+1` open entry) with Indian equity costs, sector benchmarks, and Master Strategies.")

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
    all_sector_names = [s["sector"] for s in list_sectors()]
    benchmark_options = [DEFAULT_BENCHMARK_SYMBOL] + [s for s in all_sector_names if s != DEFAULT_BENCHMARK_SYMBOL]
    benchmark_symbol = st.selectbox(
        "Benchmark (Sector / Index for Equity Curve & Alpha)",
        benchmark_options,
        index=0,
        format_func=lambda b: f"{b} (Equal-Weighted NIFTY50)" if b == DEFAULT_BENCHMARK_SYMBOL else f"Sector: {b} (Equal-Weighted)",
    )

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
                benchmark_symbol=benchmark_symbol,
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
st.subheader("⭐ Master Strategies Library")
mst_search = st.text_input("🔍 Search Master Strategies (by name, model, notes, or benchmark)", placeholder="Type to filter saved strategies...")
master_list = list_master_strategies(search_query=mst_search)
if not master_list:
    st.info("No saved Master Strategies match your filter. Run a backtest below and click **⭐ Save as Master Strategy**.")
else:
    mst_df = pd.DataFrame(master_list)[[
        "master_id", "master_name", "primary_model", "ranking_model", "regime_model",
        "benchmark_symbol", "last_cagr_pct", "last_alpha_pct", "last_sharpe_ratio", "updated_at",
    ]]
    st.dataframe(mst_df, use_container_width=True, hide_index=True)

    mst_map = {f"{item['master_name']} ({item['master_id']})": item for item in master_list}
    sel_mst_label = st.selectbox("Select Master Strategy", list(mst_map.keys()))
    sel_mst = mst_map[sel_mst_label]

    rp1, rp2, rp3 = st.columns([1.0, 1.0, 1.5])
    rep_start = rp1.date_input("Replay Start Date", value=bt_start, min_value=min_dt, max_value=max_dt, key=f"rep_s_{sel_mst['master_id']}")
    rep_end = rp2.date_input("Replay End Date", value=bt_end, min_value=min_dt, max_value=max_dt, key=f"rep_e_{sel_mst['master_id']}")
    rp3.write("")
    if rp3.button("▶️ Replay Master Strategy", type="primary", use_container_width=True, key=f"rep_btn_{sel_mst['master_id']}"):
        if rep_start >= rep_end:
            st.error("Replay Start Date must be earlier than End Date.")
        else:
            tracker = StreamlitProgressTracker(f"Replaying Master Strategy '{sel_mst['master_name']}'...")
            try:
                rep_res = replay_master_strategy(
                    master_id=sel_mst["master_id"],
                    backtest_start_date=rep_start.strftime("%Y-%m-%d"),
                    backtest_end_date=rep_end.strftime("%Y-%m-%d"),
                    progress_cb=tracker.update,
                )
                tracker.complete(f"Replay complete! Backtest `{rep_res['backtest_id']}`")
                st.success(f"Replayed `{sel_mst['master_name']}` → Backtest `{rep_res['backtest_id']}` (CAGR: {rep_res['metrics'].get('cagr_pct', 0):.2f}%)")
                st.rerun()
            except Exception as exc:
                tracker.fail(str(exc))
                st.error(f"Replay failed: {exc}")

    ed_col, del_col = st.columns([3.0, 1.0])
    with ed_col.expander("✏️ Edit Master Strategy Parameters"):
        sc = sel_mst["strategy_config"]
        uc = sel_mst["universe_config"]
        er = sc.get("exit_rules") or {}

        e_name = st.text_input("Master Strategy Name", value=sel_mst["master_name"], key=f"ed_name_{sel_mst['master_id']}")
        e_notes = st.text_input("Notes", value=sel_mst.get("notes") or "", key=f"ed_notes_{sel_mst['master_id']}")
        ec1, ec2, ec3 = st.columns(3)
        bench_idx = benchmark_options.index(sel_mst["benchmark_symbol"]) if sel_mst["benchmark_symbol"] in benchmark_options else 0
        e_bench = ec1.selectbox("Benchmark", benchmark_options, index=bench_idx, key=f"ed_bench_{sel_mst['master_id']}")
        e_cap = ec2.number_input("Initial Capital (INR)", min_value=100_000.0, value=float(sel_mst["initial_capital"]), step=100_000.0, key=f"ed_cap_{sel_mst['master_id']}")
        e_topn = ec3.number_input("Top N Stocks", min_value=1, max_value=50, value=int(sc.get("top_n", 10)), key=f"ed_topn_{sel_mst['master_id']}")

        ec4, ec5, ec6 = st.columns(3)
        e_hold = ec4.number_input("Holding / Max Days", min_value=1, max_value=250, value=int(sc.get("holding_days", 5)), key=f"ed_hold_{sel_mst['master_id']}")
        e_max_w = ec5.number_input("Max Position Weight", min_value=0.02, max_value=1.0, value=float(sc.get("max_allocation_pct", 0.15)), step=0.05, key=f"ed_maxw_{sel_mst['master_id']}")
        e_slip = ec6.number_input("Slippage (bps)", min_value=0.0, max_value=50.0, value=float(sc.get("slippage_bps", 5.0)), key=f"ed_slip_{sel_mst['master_id']}")

        ec7, ec8, ec9 = st.columns(3)
        alloc_keys = list(ALLOC_LABELS.keys())
        alloc_idx = alloc_keys.index(sc.get("allocation_method", "compounded_equal")) if sc.get("allocation_method") in alloc_keys else 0
        e_alloc = ec7.selectbox("Position Sizing", alloc_keys, index=alloc_idx, format_func=lambda k: ALLOC_LABELS[k], key=f"ed_alloc_{sel_mst['master_id']}")
        exit_keys = list(EXIT_LABELS.keys())
        exit_idx = exit_keys.index(er.get("mode", "holding_period")) if er.get("mode") in exit_keys else 0
        e_exit = ec8.selectbox("Exit Rule", exit_keys, index=exit_idx, format_func=lambda k: EXIT_LABELS[k], key=f"ed_exit_{sel_mst['master_id']}")
        e_rsi = ec9.number_input("RSI Threshold", min_value=10.0, max_value=80.0, value=float(er.get("rsi_threshold", 45.0)), step=5.0, key=f"ed_rsi_{sel_mst['master_id']}")

        ec10, ec11, ec12 = st.columns(3)
        e_sl_on = ec10.checkbox("Enable SL %", value=sc.get("stop_loss_pct") is not None, key=f"ed_slon_{sel_mst['master_id']}")
        e_sl = ec10.number_input("SL %", min_value=0.5, max_value=30.0, value=float((sc.get("stop_loss_pct") or 0.05) * 100.0), key=f"ed_sl_{sel_mst['master_id']}")
        e_tp_on = ec11.checkbox("Enable TP %", value=sc.get("take_profit_pct") is not None, key=f"ed_tpon_{sel_mst['master_id']}")
        e_tp = ec11.number_input("TP %", min_value=0.5, max_value=50.0, value=float((sc.get("take_profit_pct") or 0.10) * 100.0), key=f"ed_tp_{sel_mst['master_id']}")
        e_fno = ec12.checkbox("Only F&O Stocks", value=bool(uc.get("only_fno", False)), key=f"ed_fno_{sel_mst['master_id']}")

        if st.button("💾 Save Parameter Changes", key=f"save_ed_{sel_mst['master_id']}"):
            new_sc = {
                **sc,
                "top_n": int(e_topn),
                "holding_days": int(e_hold),
                "max_allocation_pct": float(e_max_w),
                "slippage_bps": float(e_slip),
                "allocation_method": e_alloc,
                "stop_loss_pct": (e_sl / 100.0) if e_sl_on else None,
                "take_profit_pct": (e_tp / 100.0) if e_tp_on else None,
                "exit_rules": {
                    **er,
                    "mode": e_exit,
                    "rsi_threshold": float(e_rsi),
                },
            }
            new_uc = {**uc, "only_fno": bool(e_fno)}
            update_master_strategy(
                master_id=sel_mst["master_id"],
                master_name=e_name,
                notes=e_notes or None,
                benchmark_symbol=e_bench,
                initial_capital=float(e_cap),
                strategy_config=new_sc,
                universe_config=new_uc,
            )
            st.success(f"Updated Master Strategy `{e_name}`.")
            st.rerun()

    if del_col.button("🗑️ Delete Master Strategy", key=f"del_mst_{sel_mst['master_id']}", use_container_width=True):
        delete_master_strategy(sel_mst["master_id"])
        st.warning(f"Deleted Master Strategy `{sel_mst['master_name']}`.")
        st.rerun()

st.markdown("---")
st.subheader("Backtest Results")
bt_runs = list_backtest_runs()
if not bt_runs:
    st.info("No backtest runs recorded yet.")
    st.stop()

st.dataframe(
    pd.DataFrame(bt_runs)[["backtest_id", "model_name", "strategy_name", "benchmark_symbol", "backtest_start_date", "backtest_end_date", "initial_capital", "created_at"]],
    use_container_width=True,
    hide_index=True,
)

sel_bt_id = st.selectbox("Inspect Backtest ID", [b["backtest_id"] for b in bt_runs])
details = get_backtest_details(sel_bt_id)
m = details["metrics"]
bench_label = details["run"].get("benchmark_symbol", DEFAULT_BENCHMARK_SYMBOL)
bt_strat_name = next((b["strategy_name"] for b in bt_runs if b["backtest_id"] == sel_bt_id), sel_bt_id)

m1, m2, m3, m4, m5, m6 = st.columns(6)
m1.metric("Total Return", f"{m.get('total_return_pct', 0):.2f}%")
m2.metric("CAGR", f"{m.get('cagr_pct', 0):.2f}%")
m3.metric(f"Benchmark ({bench_label})", f"{m.get('benchmark_return_pct', 0):.2f}%")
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

with st.expander("⭐ Save This Backtest as a Master Strategy", expanded=False):
    sm1, sm2, sm3 = st.columns([1.5, 2.0, 1.2])
    mst_name_in = sm1.text_input("Master Strategy Name", value=bt_strat_name, key=f"mst_name_{sel_bt_id}")
    mst_notes_in = sm2.text_input("Notes (optional)", value="", key=f"mst_notes_{sel_bt_id}")
    sm3.write("")
    if sm3.button("⭐ Save Master Strategy", type="primary", use_container_width=True, key=f"save_mst_{sel_bt_id}"):
        try:
            new_mst_id = save_master_strategy_from_backtest(
                backtest_id=sel_bt_id,
                master_name=mst_name_in,
                notes=mst_notes_in or None,
            )
            st.success(f"Saved Master Strategy `{mst_name_in}` (`{new_mst_id}`)!")
            st.rerun()
        except Exception as exc:
            st.error(f"Could not save Master Strategy: {exc}")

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
holdings = details.get("current_holdings", [])

if not port_df.empty:
    tab_curve, tab_monthly, tab_holdings = st.tabs([
        "📈 Portfolio Curve & Drawdown",
        "📅 Monthly Returns",
        f"💼 Current Holdings ({len(holdings)})",
    ])

    with tab_curve:
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=port_df["trade_date"], y=port_df["total_equity"], name="Strategy Equity", line=dict(width=2.5)))
        if not bench_df.empty:
            fig.add_trace(go.Scatter(x=bench_df["trade_date"], y=bench_df["benchmark_equity"], name=bench_label, line=dict(dash="dash")))
        fig.update_layout(title=f"Portfolio Equity Curve vs {bench_label}", xaxis_title="Date", yaxis_title="Equity (INR)")
        st.plotly_chart(fig, use_container_width=True)

        dd_fig = go.Figure()
        dd_fig.add_trace(go.Scatter(x=port_df["trade_date"], y=port_df["drawdown_pct"], fill="tozeroy", name="Drawdown %", line=dict(color="crimson")))
        dd_fig.update_layout(title="Strategy Drawdown (%)", xaxis_title="Date", yaxis_title="Drawdown %")
        st.plotly_chart(dd_fig, use_container_width=True)

    with tab_monthly:
        p_tmp = port_df.copy()
        p_tmp["dt"] = pd.to_datetime(p_tmp["trade_date"])
        p_tmp["ym"] = p_tmp["dt"].dt.to_period("M")
        p_tmp["year"] = p_tmp["dt"].dt.year
        p_tmp["month"] = p_tmp["dt"].dt.month
        m_strat = (
            p_tmp.groupby("ym", as_index=False)["daily_return"]
            .apply(lambda s: ((1.0 + s.fillna(0.0)).prod() - 1.0) * 100.0)
            .rename(columns={"daily_return": "Strategy %"})
        )
        m_strat["Month"] = m_strat["ym"].astype(str)
        m_strat["Year"] = m_strat["ym"].dt.year
        m_strat["M"] = m_strat["ym"].dt.month

        if not bench_df.empty and "daily_return" in bench_df.columns:
            b_tmp = bench_df.copy()
            b_tmp["ym"] = pd.to_datetime(b_tmp["trade_date"]).dt.to_period("M")
            m_bench = (
                b_tmp.groupby("ym", as_index=False)["daily_return"]
                .apply(lambda s: ((1.0 + s.fillna(0.0)).prod() - 1.0) * 100.0)
                .rename(columns={"daily_return": f"{bench_label} %"})
            )
            m_merged = m_strat.merge(m_bench, on="ym", how="left")
        else:
            m_merged = m_strat

        # Bar chart from start month to end month (green >= 0, red < 0)
        strat_colors = ["#16a34a" if v >= 0 else "#dc2626" for v in m_merged["Strategy %"].fillna(0.0)]
        m_fig = go.Figure()
        m_fig.add_trace(go.Bar(
            x=m_merged["Month"],
            y=m_merged["Strategy %"],
            name="Strategy %",
            marker_color=strat_colors,
        ))
        if f"{bench_label} %" in m_merged.columns:
            m_fig.add_trace(go.Bar(
                x=m_merged["Month"],
                y=m_merged[f"{bench_label} %"],
                name=f"{bench_label} %",
                marker_color="#64748b",
                opacity=0.65,
            ))
        m_fig.update_layout(
            title=f"Monthly Returns ({m_merged['Month'].iloc[0]} to {m_merged['Month'].iloc[-1]})",
            xaxis_title="Month",
            yaxis_title="Return (%)",
            barmode="group",
        )
        st.plotly_chart(m_fig, use_container_width=True)

        # Year x Month matrix table
        month_names = {1: "Jan", 2: "Feb", 3: "Mar", 4: "Apr", 5: "May", 6: "Jun",
                       7: "Jul", 8: "Aug", 9: "Sep", 10: "Oct", 11: "Nov", 12: "Dec"}
        piv = m_merged.pivot(index="Year", columns="M", values="Strategy %").rename(columns=month_names)
        for col in month_names.values():
            if col not in piv.columns:
                piv[col] = None
        piv = piv[list(month_names.values())]
        yr_ret = (
            p_tmp.groupby("year")["daily_return"]
            .apply(lambda s: ((1.0 + s.fillna(0.0)).prod() - 1.0) * 100.0)
        )
        piv["Year Total %"] = yr_ret
        piv_num = piv.apply(pd.to_numeric, errors="coerce").round(2)

        def _color_ret(val: float) -> str:
            if pd.isna(val):
                return ""
            if val > 0:
                return "background-color: rgba(22, 163, 74, 0.22); color: #16a34a; font-weight: 600;"
            if val < 0:
                return "background-color: rgba(220, 38, 38, 0.22); color: #dc2626; font-weight: 600;"
            return ""

        styler = piv_num.style.format(lambda v: "-" if pd.isna(v) else f"{v:.2f}%")
        styler = styler.map(_color_ret) if hasattr(styler, "map") else styler.applymap(_color_ret)
        st.caption("Monthly Strategy Returns Matrix (%)")
        st.dataframe(styler, use_container_width=True)

    with tab_holdings:
        last_row = port_df.iloc[-1]
        h1, h2, h3, h4 = st.columns(4)
        h1.metric("As of Date", str(last_row["trade_date"]))
        h2.metric("Total Equity", f"₹{float(last_row['total_equity']):,.0f}")
        h3.metric("Invested Value", f"₹{float(last_row['invested_value']):,.0f}")
        h4.metric("Cash Balance", f"₹{float(last_row['cash']):,.0f}")

        if not holdings:
            st.info("No open positions held at the end of the backtest (100% Cash).")
        else:
            hdf = pd.DataFrame(holdings)
            tot_eq = float(last_row["total_equity"]) or 1.0
            hdf["unrealized_pnl_pct"] = ((hdf["market_price"] / hdf["entry_price"]) - 1.0) * 100.0
            hdf["weight_pct"] = (hdf["market_value"] / tot_eq) * 100.0
            disp_cols = [
                "symbol", "quantity", "entry_price", "market_price",
                "market_value", "weight_pct", "unrealized_pnl", "unrealized_pnl_pct",
            ]
            st.dataframe(
                hdf[disp_cols].round({"entry_price": 2, "market_price": 2, "market_value": 2, "weight_pct": 2, "unrealized_pnl": 2, "unrealized_pnl_pct": 2}),
                use_container_width=True,
                hide_index=True,
            )

if details["trades"]:
    with st.expander(f"Completed Trades ({len(details['trades'])})"):
        st.dataframe(pd.DataFrame(details["trades"]), use_container_width=True, hide_index=True)
