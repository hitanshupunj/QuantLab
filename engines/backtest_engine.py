"""Realistic daily-bar strategy backtesting engine with Indian equity cost model."""

import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence
import uuid
import numpy as np
import pandas as pd

from config.settings import (
    DEFAULT_BENCHMARK_SYMBOL,
    DEFAULT_INITIAL_CAPITAL,
    DEFAULT_MIN_HISTORY_DAYS,
    DEFAULT_WARMUP_DAYS,
)
from database.connection import market_db_session, quantlab_db_session
from database.repositories.model_repo import get_training_run, update_model_status
from engines.data_loader import get_universe_symbols, load_daily_ohlcv
from engines.feature_engine import build_feature_matrix
from engines.progress import ProgressCallback, emit_progress
from ml.trainer import load_trained_artifact, predict_with_estimator


DEFAULT_COSTS_CONFIG: Dict[str, float] = {
    "brokerage_pct": 0.0003,
    "stt_pct": 0.001,
    "exchange_txn_pct": 0.0000345,
    "sebi_pct": 0.000001,
    "stamp_duty_pct": 0.00015,
    "slippage_pct": 0.0005,
}


def create_strategy_definition(
    strategy_name: str,
    selection_method: str = "top_n",
    top_n: int = 10,
    min_probability: Optional[float] = 0.55,
    min_expected_return: Optional[float] = None,
    allocation_method: str = "equal_weight",
    max_allocation_pct: float = 0.15,
    holding_days: int = 5,
    entry_timing: str = "next_open",
    exit_timing: str = "close_after_n",
    stop_loss_pct: Optional[float] = None,
    take_profit_pct: Optional[float] = None,
    trailing_stop_pct: Optional[float] = None,
    non_overlapping: bool = True,
    costs_config: Optional[Dict[str, float]] = None,
    exit_rules: Optional[Dict[str, Any]] = None,
    combo_config: Optional[Dict[str, Any]] = None,
    db_path: Optional[Path] = None,
) -> str:
    """Create or update a strategy definition and return strategy_id."""
    costs: Dict[str, Any] = {**DEFAULT_COSTS_CONFIG, **(costs_config or {})}
    if exit_rules is not None:
        costs["exit_rules"] = exit_rules
        exit_timing = str(exit_rules.get("mode", exit_timing))
    if combo_config is not None:
        costs["combo_config"] = combo_config
    with quantlab_db_session(db_path) as conn:
        existing = conn.execute(
            "SELECT strategy_id FROM ml_strategy_definitions WHERE strategy_name = ?",
            (strategy_name,),
        ).fetchone()
        if existing:
            sid = existing["strategy_id"]
            conn.execute(
                """
                UPDATE ml_strategy_definitions
                SET selection_method = ?, top_n = ?, min_probability = ?, min_expected_return = ?,
                    allocation_method = ?, max_allocation_pct = ?, holding_days = ?,
                    entry_timing = ?, exit_timing = ?, stop_loss_pct = ?, take_profit_pct = ?,
                    trailing_stop_pct = ?, non_overlapping = ?, costs_config_json = ?
                WHERE strategy_id = ?
                """,
                (
                    selection_method, int(top_n), min_probability, min_expected_return,
                    allocation_method, float(max_allocation_pct), int(holding_days),
                    entry_timing, exit_timing, stop_loss_pct, take_profit_pct,
                    trailing_stop_pct, 1 if non_overlapping else 0, json.dumps(costs), sid,
                ),
            )
            return sid

        sid = f"STR-{uuid.uuid4().hex[:10].upper()}"
        conn.execute(
            """
            INSERT INTO ml_strategy_definitions (
                strategy_id, strategy_name, selection_method, top_n, min_probability,
                min_expected_return, allocation_method, max_allocation_pct, holding_days,
                entry_timing, exit_timing, stop_loss_pct, take_profit_pct, trailing_stop_pct,
                non_overlapping, costs_config_json
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                sid, strategy_name, selection_method, int(top_n), min_probability,
                min_expected_return, allocation_method, float(max_allocation_pct), int(holding_days),
                entry_timing, exit_timing, stop_loss_pct, take_profit_pct, trailing_stop_pct,
                1 if non_overlapping else 0, json.dumps(costs),
            ),
        )
        return sid


def _calc_buy_cost(notional: float, costs: Dict[str, float]) -> float:
    rate = (
        costs.get("brokerage_pct", 0.0)
        + costs.get("stt_pct", 0.0) * 0.5
        + costs.get("exchange_txn_pct", 0.0)
        + costs.get("sebi_pct", 0.0)
        + costs.get("stamp_duty_pct", 0.0)
    )
    return float(notional * rate)


def _calc_sell_cost(notional: float, costs: Dict[str, float]) -> float:
    rate = (
        costs.get("brokerage_pct", 0.0)
        + costs.get("stt_pct", 0.0) * 0.5
        + costs.get("exchange_txn_pct", 0.0)
        + costs.get("sebi_pct", 0.0)
    )
    return float(notional * rate)


def _load_benchmark_series(
    benchmark_symbol: str,
    start_date: str,
    end_date: str,
    market_db_path: Optional[Path] = None,
    quantlab_db_path: Optional[Path] = None,
) -> pd.DataFrame:
    """Load precomputed benchmark series or build an equal-weighted sector index on the fly."""
    with quantlab_db_session(quantlab_db_path) as conn:
        bench_df = pd.read_sql_query(
            """
            SELECT trade_date, close, daily_return
            FROM benchmark_daily_ohlcv
            WHERE symbol = ? AND trade_date BETWEEN ? AND ?
            ORDER BY trade_date ASC
            """,
            conn,
            params=(benchmark_symbol, start_date, end_date),
        )
    if not bench_df.empty:
        first_b = pd.Timestamp(bench_df["trade_date"].iloc[0])
        if first_b <= pd.Timestamp(start_date) + pd.Timedelta(days=14):
            return bench_df

    sector_key = "NIFTY50" if benchmark_symbol == DEFAULT_BENCHMARK_SYMBOL else benchmark_symbol
    with market_db_session(market_db_path) as mconn:
        sec_df = pd.read_sql_query(
            """
            SELECT d.symbol, d.trade_date, d.close
            FROM daily_price_history d
            JOIN sector_index_map s ON d.symbol = s.symbol
            WHERE s.sector = ? AND d.trade_date BETWEEN ? AND ?
            ORDER BY d.symbol ASC, d.trade_date ASC
            """,
            mconn,
            params=(sector_key, start_date, end_date),
        )
    if sec_df.empty:
        return bench_df if not bench_df.empty else pd.DataFrame(columns=["trade_date", "close", "daily_return"])

    sec_df["ret"] = sec_df.groupby("symbol")["close"].pct_change()
    daily_agg = (
        sec_df.groupby("trade_date", as_index=False)["ret"]
        .mean()
        .sort_values("trade_date")
        .reset_index(drop=True)
    )
    daily_agg["daily_return"] = daily_agg["ret"].fillna(0.0)
    daily_agg["close"] = 100.0 * (1.0 + daily_agg["daily_return"]).cumprod()
    return daily_agg[["trade_date", "close", "daily_return"]]


def run_backtest(
    run_id: str,
    strategy_id: str,
    backtest_start_date: str,
    backtest_end_date: str,
    initial_capital: float = DEFAULT_INITIAL_CAPITAL,
    benchmark_symbol: str = DEFAULT_BENCHMARK_SYMBOL,
    universe_mode: Optional[str] = None,
    sectors: Optional[Sequence[str]] = None,
    custom_symbols: Optional[Sequence[str]] = None,
    only_fno: bool = False,
    cap_tiers: Optional[Sequence[str]] = None,
    market_db_path: Optional[Path] = None,
    quantlab_db_path: Optional[Path] = None,
    progress_cb: ProgressCallback = None,
) -> Dict[str, Any]:
    """Simulate a historical trading strategy driven by a trained ML model."""
    emit_progress(progress_cb, 0.05, "Loading trained model & strategy configuration...")
    run = get_training_run(run_id, db_path=quantlab_db_path)
    if not run:
        raise ValueError(f"Training run not found: {run_id}")

    with quantlab_db_session(quantlab_db_path) as conn:
        strat_row = conn.execute(
            "SELECT * FROM ml_strategy_definitions WHERE strategy_id = ?",
            (strategy_id,),
        ).fetchone()
    if not strat_row:
        raise ValueError(f"Strategy not found: {strategy_id}")
    strat = dict(strat_row)
    raw_costs = json.loads(strat["costs_config_json"])
    exit_rules: Dict[str, Any] = raw_costs.get("exit_rules") or {
        "mode": strat.get("exit_timing", "close_after_n"),
        "enforce_max_holding": True,
    }
    combo_config: Dict[str, Any] = raw_costs.get("combo_config") or {}
    costs = {
        **DEFAULT_COSTS_CONFIG,
        **{k: v for k, v in raw_costs.items() if k not in ("exit_rules", "combo_config")},
    }

    estimator, cfg = load_trained_artifact(run_id, db_path=quantlab_db_path)
    feature_cols = cfg.get("feature_columns", [])

    ranking_run_id = combo_config.get("ranking_run_id")
    regime_run_id = combo_config.get("regime_run_id")
    sec_estimator = sec_cfg = sec_run = None
    reg_estimator = reg_cfg = reg_run = None
    if ranking_run_id:
        sec_run = get_training_run(ranking_run_id, db_path=quantlab_db_path)
        if not sec_run:
            raise ValueError(f"Secondary ranking run not found: {ranking_run_id}")
        sec_estimator, sec_cfg = load_trained_artifact(ranking_run_id, db_path=quantlab_db_path)
    if regime_run_id:
        reg_run = get_training_run(regime_run_id, db_path=quantlab_db_path)
        if not reg_run:
            raise ValueError(f"Regime detection run not found: {regime_run_id}")
        reg_estimator, reg_cfg = load_trained_artifact(regime_run_id, db_path=quantlab_db_path)

    u_cfg = json.loads(run["universe_config_json"])
    eff_mode = universe_mode or u_cfg.get("mode", "full")
    eff_sectors = sectors if sectors is not None else u_cfg.get("sectors")
    eff_symbols = custom_symbols if custom_symbols is not None else u_cfg.get("custom_symbols")
    min_hist = int(u_cfg.get("min_history_days", DEFAULT_MIN_HISTORY_DAYS))

    emit_progress(progress_cb, 0.15, "Loading universe OHLCV data...")
    symbols = get_universe_symbols(
        mode=eff_mode,
        sectors=eff_sectors,
        custom_symbols=eff_symbols,
        min_history_days=min_hist,
        only_fno=only_fno,
        cap_tiers=cap_tiers,
        market_db_path=market_db_path,
    )
    if not symbols:
        raise ValueError("No symbols matched the selected backtest universe filters.")
    raw = load_daily_ohlcv(
        symbols=symbols,
        start_date=backtest_start_date,
        end_date=backtest_end_date,
        warmup_days=DEFAULT_WARMUP_DAYS,
        include_sector=True,
        market_db_path=market_db_path,
    )
    if raw.empty:
        raise ValueError("No OHLCV data available for backtest period.")

    emit_progress(progress_cb, 0.30, f"Computing features for {len(symbols)} stocks...")
    need_weekly = bool(
        cfg.get("include_weekly", True)
        or exit_rules.get("mode") == "rsi_weekly_below"
        or (sec_cfg and sec_cfg.get("include_weekly", False))
        or (reg_cfg and reg_cfg.get("include_weekly", False))
    )
    all_needed_features = list(dict.fromkeys(
        list(feature_cols)
        + (list(sec_cfg.get("feature_columns", [])) if sec_cfg else [])
        + (list(reg_cfg.get("feature_columns", [])) if reg_cfg else [])
    ))
    feat_df, _ = build_feature_matrix(
        raw,
        feature_groups=cfg.get("feature_groups"),
        selected_features=all_needed_features,
        include_weekly=need_weekly,
        start_date=backtest_start_date,
        end_date=backtest_end_date,
        quantlab_db_path=quantlab_db_path,
    )
    bt_df = feat_df[
        (feat_df["trade_date"] >= pd.Timestamp(backtest_start_date))
        & (feat_df["trade_date"] <= pd.Timestamp(backtest_end_date))
    ].sort_values(["trade_date", "symbol"]).reset_index(drop=True)

    if bt_df.empty:
        raise ValueError("No feature rows in backtest date window.")

    emit_progress(progress_cb, 0.45, f"Generating ML signals across {len(bt_df):,} rows...")
    y_pred, y_prob = predict_with_estimator(estimator, run["objective"], bt_df[feature_cols])
    bt_df["signal_score"] = y_prob if y_prob is not None else y_pred
    bt_df["predicted_prob"] = y_prob if y_prob is not None else np.nan
    bt_df["date_str"] = pd.to_datetime(bt_df["trade_date"]).dt.strftime("%Y-%m-%d")

    bt_df["confirm_ok"] = True
    if sec_estimator is not None and sec_cfg is not None and sec_run is not None:
        emit_progress(progress_cb, 0.47, "Evaluating secondary confirmatory/ranking model...")
        s_pred, s_prob = predict_with_estimator(sec_estimator, sec_run["objective"], bt_df[sec_cfg["feature_columns"]])
        bt_df["secondary_score"] = s_prob if s_prob is not None else s_pred
        combo_mode = str(combo_config.get("combo_mode", "rank_blend"))
        if combo_mode == "prob_gate":
            min_conf = float(combo_config.get("min_confirm_score", 0.55))
            bt_df["confirm_ok"] = bt_df["secondary_score"] >= min_conf
        else:
            w_prim = float(combo_config.get("primary_weight", 0.5))
            r1 = bt_df.groupby("date_str")["signal_score"].rank(pct=True)
            r2 = bt_df.groupby("date_str")["secondary_score"].rank(pct=True)
            bt_df["signal_score"] = w_prim * r1 + (1.0 - w_prim) * r2

    regime_day_counts: Dict[int, int] = {}
    regime_score_summary: Dict[str, float] = {}
    if reg_estimator is not None and reg_cfg is not None and reg_run is not None:
        emit_progress(progress_cb, 0.49, "Evaluating market regime filter model...")
        reg_cols = reg_cfg["feature_columns"]
        is_discrete_reg = reg_run["objective"] in ("regime_detection", "clustering", "anomaly_detection")

        if is_discrete_reg:
            if reg_run.get("algorithm") == "gaussian_hmm":
                bt_df["regime_state"] = 0
                for _, sym_idx in bt_df.groupby("symbol", sort=False).groups.items():
                    sub = bt_df.loc[sym_idx].sort_values("trade_date")
                    s_pred, _ = predict_with_estimator(reg_estimator, reg_run["objective"], sub[reg_cols])
                    bt_df.loc[sub.index, "regime_state"] = np.asarray(s_pred, dtype=int)
            else:
                r_state, _ = predict_with_estimator(reg_estimator, reg_run["objective"], bt_df[reg_cols])
                bt_df["regime_state"] = np.asarray(r_state, dtype=int)

            if combo_config.get("regime_scope", "market_mode") == "market_mode":
                bt_df["effective_regime"] = bt_df.groupby("date_str")["regime_state"].transform(
                    lambda s: int(s.mode().iloc[0]) if not s.empty else 0
                )
                daily_reg = bt_df.groupby("date_str")["effective_regime"].first()
                regime_day_counts = {int(k): int(v) for k, v in daily_reg.value_counts().items()}
            else:
                bt_df["effective_regime"] = bt_df["regime_state"]
                regime_day_counts = {int(k): int(v) for k, v in bt_df["effective_regime"].value_counts().items()}

            allowed_set = set(int(x) for x in combo_config.get("allowed_regimes", [0, 1]))
            bt_df["regime_allowed"] = bt_df["effective_regime"].isin(allowed_set)
        else:
            # Continuous / probability regime model (classification, regression, ranking)
            r_pred, r_prob = predict_with_estimator(reg_estimator, reg_run["objective"], bt_df[reg_cols])
            bt_df["regime_score"] = r_prob if r_prob is not None else r_pred
            if combo_config.get("regime_scope", "market_mode") == "market_mode":
                bt_df["effective_regime_score"] = bt_df.groupby("date_str")["regime_score"].transform("mean")
            else:
                bt_df["effective_regime_score"] = bt_df["regime_score"]

            prob_range = combo_config.get("regime_prob_range", [0.50, 1.00])
            r_min, r_max = float(prob_range[0]), float(prob_range[1])
            bt_df["regime_allowed"] = (bt_df["effective_regime_score"] >= r_min) & (bt_df["effective_regime_score"] <= r_max)
            bt_df["effective_regime"] = bt_df["regime_allowed"].astype(int)
            regime_score_summary = {
                "min": float(bt_df["effective_regime_score"].min()),
                "mean": float(bt_df["effective_regime_score"].mean()),
                "max": float(bt_df["effective_regime_score"].max()),
                "pct_allowed": float(bt_df["regime_allowed"].mean() * 100.0),
            }
    else:
        bt_df["effective_regime"] = 0
        bt_df["regime_allowed"] = True

    dates = sorted(bt_df["date_str"].unique())
    by_date = {d: grp for d, grp in bt_df.groupby("date_str")}

    backtest_id = f"BT-{uuid.uuid4().hex[:10].upper()}"
    cash = float(initial_capital)
    peak_equity = float(initial_capital)
    prev_equity = float(initial_capital)
    open_positions: Dict[str, Dict[str, Any]] = {}
    pending_entries: List[Dict[str, Any]] = []

    signal_rows: List[tuple] = []
    order_rows: List[tuple] = []
    trade_rows: List[tuple] = []
    position_rows: List[tuple] = []
    daily_rows: List[tuple] = []

    slippage = float(costs.get("slippage_pct", 0.0005))
    holding_days = int(strat["holding_days"])
    top_n = int(strat["top_n"])
    max_alloc = float(strat["max_allocation_pct"] or 0.15)
    sl_pct = strat["stop_loss_pct"]
    tp_pct = strat["take_profit_pct"]
    tsl_pct = strat["trailing_stop_pct"]
    non_overlapping = bool(strat["non_overlapping"])
    exit_mode = str(exit_rules.get("mode", "holding_period"))
    rsi_thresh = float(exit_rules.get("rsi_threshold", 45.0))
    enforce_max_hold = bool(exit_rules.get("enforce_max_holding", True))
    regime_active = reg_estimator is not None
    allowed_regimes = set(int(x) for x in combo_config.get("allowed_regimes", [0, 1]))
    regime_action = str(combo_config.get("regime_action", "skip_entries"))
    prev_bars: Dict[str, Dict[str, Any]] = {}

    bar_cols = ["open", "high", "low", "close", "sector", "effective_regime", "regime_allowed"]
    for extra_col in ("rsi14", "w_rsi14", "sma50"):
        if extra_col in bt_df.columns:
            bar_cols.append(extra_col)

    total_dates = max(1, len(dates))
    with quantlab_db_session(quantlab_db_path) as conn:
        ca_rows = conn.execute(
            "SELECT symbol, trade_date FROM data_quality_flags WHERE flag_type = 'CORPORATE_ACTION_SPIKE'"
        ).fetchall()
    ca_spikes_by_sym: Dict[str, List[str]] = {}
    for cr in ca_rows:
        ca_spikes_by_sym.setdefault(str(cr["symbol"]), []).append(str(cr["trade_date"]))

    step_interval = max(1, total_dates // 12)
    for day_idx, date_str in enumerate(dates):
        if day_idx % step_interval == 0 or day_idx == total_dates - 1:
            emit_progress(
                progress_cb,
                0.50 + 0.38 * ((day_idx + 1) / total_dates),
                f"Simulating trading day {day_idx + 1}/{total_dates} ({date_str})...",
            )
        day_df = by_date[date_str]
        price_map = day_df.set_index("symbol")[bar_cols].to_dict("index")

        # 1. Check exits on open positions
        to_close: List[tuple[str, float, str]] = []
        for sym, pos in open_positions.items():
            bar = price_map.get(sym)
            if not bar:
                continue
            prev_bar = prev_bars.get(sym)
            pos["days_held"] += 1
            pos["peak_price"] = max(pos["peak_price"], float(bar["high"]))

            exit_price = None
            exit_reason = None

            if date_str in ca_spikes_by_sym.get(sym, ()):
                exit_price = float(prev_bar["close"]) if prev_bar else float(pos["last_price"])
                exit_reason = "CORPORATE_ACTION_EXIT"

            if exit_price is None and sl_pct is not None:
                stop_lvl = pos["entry_price"] * (1.0 - float(sl_pct))
                if float(bar["low"]) <= stop_lvl:
                    exit_price = min(float(bar["open"]), stop_lvl)
                    exit_reason = "STOP_LOSS"

            if exit_price is None and tp_pct is not None:
                tp_lvl = pos["entry_price"] * (1.0 + float(tp_pct))
                if float(bar["high"]) >= tp_lvl:
                    exit_price = max(float(bar["open"]), tp_lvl)
                    exit_reason = "TAKE_PROFIT"

            if exit_price is None and tsl_pct is not None:
                tsl_lvl = pos["peak_price"] * (1.0 - float(tsl_pct))
                if float(bar["low"]) <= tsl_lvl:
                    exit_price = min(float(bar["open"]), tsl_lvl)
                    exit_reason = "TRAILING_STOP"

            if exit_price is None and exit_mode == "rsi_daily_below":
                curr_rsi = bar.get("rsi14")
                prev_rsi = prev_bar.get("rsi14") if prev_bar else None
                if curr_rsi is not None and not pd.isna(curr_rsi):
                    crossed = (prev_rsi >= rsi_thresh and curr_rsi < rsi_thresh) if (prev_rsi is not None and not pd.isna(prev_rsi)) else (curr_rsi < rsi_thresh)
                    if crossed:
                        exit_price = float(bar["close"])
                        exit_reason = f"RSI_DAILY_BELOW_{rsi_thresh:g}"

            if exit_price is None and exit_mode == "rsi_weekly_below":
                curr_wrsi = bar.get("w_rsi14")
                prev_wrsi = prev_bar.get("w_rsi14") if prev_bar else None
                if curr_wrsi is not None and not pd.isna(curr_wrsi):
                    crossed = (prev_wrsi >= rsi_thresh and curr_wrsi < rsi_thresh) if (prev_wrsi is not None and not pd.isna(prev_wrsi)) else (curr_wrsi < rsi_thresh)
                    if crossed:
                        exit_price = float(bar["close"])
                        exit_reason = f"RSI_WEEKLY_BELOW_{rsi_thresh:g}"

            if exit_price is None and exit_mode == "price_below_sma50":
                curr_sma = bar.get("sma50")
                curr_cls = float(bar["close"])
                prev_sma = prev_bar.get("sma50") if prev_bar else None
                prev_cls = float(prev_bar["close"]) if prev_bar else None
                if curr_sma is not None and not pd.isna(curr_sma):
                    crossed = (
                        (prev_cls >= float(prev_sma) and curr_cls < float(curr_sma))
                        if (prev_sma is not None and not pd.isna(prev_sma) and prev_cls is not None)
                        else (curr_cls < float(curr_sma))
                    )
                    if crossed:
                        exit_price = curr_cls
                        exit_reason = "PRICE_BELOW_SMA50"

            if exit_price is None and regime_active and regime_action == "exit_and_cash":
                if not bool(bar["regime_allowed"]):
                    exit_price = float(bar["close"])
                    exit_reason = f"REGIME_EXIT_{int(bar['effective_regime'])}"

            if exit_price is None and (exit_mode in ("holding_period", "close_after_n") or enforce_max_hold):
                if pos["days_held"] >= holding_days:
                    exit_price = float(bar["close"])
                    exit_reason = "HOLDING_PERIOD" if exit_mode in ("holding_period", "close_after_n") else "MAX_HOLDING_PERIOD"

            if exit_price is not None and exit_reason is not None:
                to_close.append((sym, exit_price, exit_reason))

        prev_bars.update(price_map)

        for sym, raw_exit_px, reason in to_close:
            pos = open_positions.pop(sym)
            exec_px = raw_exit_px * (1.0 - slippage)
            notional = exec_px * pos["quantity"]
            sell_cost = _calc_sell_cost(notional, costs)
            cash += notional - sell_cost

            order_id = f"ORD-{uuid.uuid4().hex[:10].upper()}"
            order_rows.append((
                order_id, backtest_id, pos["signal_date"], date_str, sym, "SELL",
                pos["quantity"], raw_exit_px, exec_px, sell_cost, "FILLED", reason,
            ))

            gross_pnl = (exec_px - pos["entry_price"]) * pos["quantity"]
            total_costs = pos["entry_cost"] + sell_cost
            net_pnl = gross_pnl - total_costs
            cost_basis = pos["entry_price"] * pos["quantity"]
            ret_pct = (net_pnl / cost_basis * 100.0) if cost_basis > 0 else 0.0
            trade_id = f"TRD-{uuid.uuid4().hex[:10].upper()}"
            trade_rows.append((
                trade_id, backtest_id, sym, pos.get("sector"), pos["entry_date"], date_str,
                pos["quantity"], pos["entry_price"], exec_px, gross_pnl, total_costs,
                net_pnl, ret_pct, pos["days_held"], reason,
            ))

        # 2. Execute pending entries from previous day's close signals at today's open
        if pending_entries:
            slots = max(0, top_n - len(open_positions)) if non_overlapping else len(pending_entries)
            candidates = pending_entries[:slots] if non_overlapping else pending_entries
            invested_now = sum(p["quantity"] * p["last_price"] for p in open_positions.values())
            curr_equity = cash + invested_now
            alloc_method = str(strat.get("allocation_method", "compounded_equal"))
            pos_scores = [max(float(c.get("score", 0.0)), 0.01) for c in candidates]
            score_sum = sum(pos_scores) or 1.0

            for cand_idx, cand in enumerate(candidates):
                sym = cand["symbol"]
                if non_overlapping and sym in open_positions:
                    continue
                bar = price_map.get(sym)
                if not bar or float(bar["open"]) <= 0:
                    continue
                raw_open = float(bar["open"])
                exec_px = raw_open * (1.0 + slippage)
                size_mult = float(cand.get("size_mult", 1.0))
                if alloc_method == "fixed_initial":
                    target_alloc = min(float(initial_capital) * max_alloc, cash / max(1, len(candidates))) * size_mult
                elif alloc_method == "score_weighted":
                    w_i = pos_scores[cand_idx] / score_sum
                    target_alloc = min(curr_equity * max_alloc, cash * w_i) * size_mult
                else:
                    target_alloc = min(curr_equity * max_alloc, cash / max(1, len(candidates))) * size_mult
                qty = int(target_alloc // (exec_px * 1.002))
                if qty <= 0:
                    continue
                notional = exec_px * qty
                buy_cost = _calc_buy_cost(notional, costs)
                if notional + buy_cost > cash:
                    continue
                cash -= (notional + buy_cost)

                order_id = f"ORD-{uuid.uuid4().hex[:10].upper()}"
                order_rows.append((
                    order_id, backtest_id, cand["signal_date"], date_str, sym, "BUY",
                    qty, raw_open, exec_px, buy_cost, "FILLED", "SIGNAL_ENTRY",
                ))
                open_positions[sym] = {
                    "symbol": sym,
                    "sector": bar.get("sector"),
                    "signal_date": cand["signal_date"],
                    "entry_date": date_str,
                    "quantity": qty,
                    "entry_price": exec_px,
                    "entry_cost": buy_cost,
                    "peak_price": float(bar["high"]),
                    "last_price": float(bar["close"]),
                    "days_held": 0,
                }
            pending_entries = []

        # 3. Mark-to-market open positions
        invested_val = 0.0
        for sym, pos in open_positions.items():
            bar = price_map.get(sym)
            mkt_px = float(bar["close"]) if bar else pos["last_price"]
            pos["last_price"] = mkt_px
            mkt_val = mkt_px * pos["quantity"]
            unrealized = (mkt_px - pos["entry_price"]) * pos["quantity"]
            invested_val += mkt_val
            position_rows.append((
                backtest_id, date_str, sym, pos["quantity"], pos["entry_price"], mkt_px, mkt_val, unrealized
            ))

        total_equity = cash + invested_val
        daily_ret = (total_equity / prev_equity - 1.0) if prev_equity > 0 else 0.0
        peak_equity = max(peak_equity, total_equity)
        dd_pct = ((total_equity / peak_equity) - 1.0) * 100.0 if peak_equity > 0 else 0.0
        daily_rows.append((
            backtest_id, date_str, cash, invested_val, total_equity, daily_ret, dd_pct, len(open_positions)
        ))
        prev_equity = total_equity

        # 4. Generate end-of-day signals for next session
        entry_timing = str(strat.get("entry_timing", "next_open"))
        is_entry_signal_day = True
        if entry_timing == "weekly_open":
            if day_idx + 1 < total_dates:
                curr_wk = pd.Timestamp(date_str).isocalendar()[:2]
                next_wk = pd.Timestamp(dates[day_idx + 1]).isocalendar()[:2]
                is_entry_signal_day = (curr_wk != next_wk)
            else:
                is_entry_signal_day = False

        ranked = day_df.sort_values("signal_score", ascending=False).reset_index(drop=True)
        ranked["rank_order"] = np.arange(1, len(ranked) + 1)
        ca_window_end = dates[min(day_idx + holding_days, total_dates - 1)]

        selected_count = 0
        for row in ranked.itertuples(index=False):
            excl_reason = None
            is_sel = False
            if not is_entry_signal_day:
                excl_reason = "WEEKLY_SCHEDULE_SKIP"
            elif any(date_str <= sd <= ca_window_end for sd in ca_spikes_by_sym.get(row.symbol, ())):
                excl_reason = "CORPORATE_ACTION_IN_WINDOW"
            else:
                reg_ok = (not regime_active) or bool(row.regime_allowed)
                size_mult = 1.0
                if regime_active and not reg_ok:
                    if regime_action in ("skip_entries", "exit_and_cash"):
                        excl_reason = f"REGIME_FILTER_{int(row.effective_regime)}"
                    elif regime_action == "half_size":
                        size_mult = 0.5

                if excl_reason is None and not bool(row.confirm_ok):
                    excl_reason = "CONFIRMATORY_GATE"

                if excl_reason is None:
                    if non_overlapping and row.symbol in open_positions:
                        excl_reason = "ALREADY_HELD"
                    elif strat["selection_method"] == "min_prob" and strat["min_probability"] is not None:
                        prob_val = row.predicted_prob if not pd.isna(row.predicted_prob) else row.signal_score
                        if prob_val >= float(strat["min_probability"]) and selected_count < top_n:
                            is_sel = True
                        else:
                            excl_reason = "BELOW_MIN_PROB"
                    elif strat["selection_method"] == "min_return" and strat["min_expected_return"] is not None:
                        if row.signal_score >= float(strat["min_expected_return"]) and selected_count < top_n:
                            is_sel = True
                        else:
                            excl_reason = "BELOW_MIN_RETURN"
                    else:
                        if selected_count < top_n:
                            is_sel = True
                        else:
                            excl_reason = "RANK_CUTOFF"

            if is_sel:
                selected_count += 1
                pending_entries.append({
                    "symbol": row.symbol,
                    "signal_date": date_str,
                    "score": float(row.signal_score),
                    "size_mult": size_mult,
                })

            signal_rows.append((
                backtest_id,
                date_str,
                row.symbol,
                float(row.signal_score),
                None if pd.isna(row.predicted_prob) else float(row.predicted_prob),
                int(row.rank_order),
                1 if is_sel else 0,
                excl_reason,
            ))

    # Align benchmark series (precomputed benchmark_daily_ohlcv or equal-weighted sector index)
    emit_progress(progress_cb, 0.90, f"Aligning {benchmark_symbol} benchmark & computing metrics...")
    bench_df = _load_benchmark_series(
        benchmark_symbol=benchmark_symbol,
        start_date=dates[0],
        end_date=dates[-1],
        market_db_path=market_db_path,
        quantlab_db_path=quantlab_db_path,
    )

    bench_rows: List[tuple] = []
    bench_total_ret = 0.0
    if not bench_df.empty:
        base_close = float(bench_df["close"].iloc[0])
        for r in bench_df.itertuples(index=False):
            b_eq = (float(r.close) / base_close) * initial_capital if base_close > 0 else initial_capital
            b_ret = 0.0 if pd.isna(r.daily_return) else float(r.daily_return)
            bench_rows.append((backtest_id, benchmark_symbol, r.trade_date, float(r.close), b_eq, b_ret))
        bench_total_ret = (float(bench_df["close"].iloc[-1]) / base_close - 1.0) * 100.0 if base_close > 0 else 0.0

    # Compute summary metrics
    eq_series = pd.Series([r[4] for r in daily_rows], dtype=float)
    ret_series = pd.Series([r[5] for r in daily_rows], dtype=float)
    dd_series = pd.Series([r[6] for r in daily_rows], dtype=float)

    final_equity = float(eq_series.iloc[-1]) if not eq_series.empty else initial_capital
    total_return_pct = (final_equity / initial_capital - 1.0) * 100.0
    n_days = max(1, len(daily_rows))
    cagr_pct = ((final_equity / initial_capital) ** (252.0 / n_days) - 1.0) * 100.0 if final_equity > 0 else -100.0
    sharpe = float(ret_series.mean() / ret_series.std() * np.sqrt(252.0)) if ret_series.std() > 0 else 0.0
    downside = ret_series[ret_series < 0]
    sortino = float(ret_series.mean() / downside.std() * np.sqrt(252.0)) if len(downside) > 1 and downside.std() > 0 else 0.0
    max_dd_pct = float(dd_series.min()) if not dd_series.empty else 0.0
    calmar = float(cagr_pct / abs(max_dd_pct)) if max_dd_pct < 0 else 0.0

    net_pnls = [t[11] for t in trade_rows]
    wins = [p for p in net_pnls if p > 0]
    losses = [abs(p) for p in net_pnls if p < 0]
    win_rate = (len(wins) / len(net_pnls) * 100.0) if net_pnls else 0.0
    profit_factor = (sum(wins) / sum(losses)) if losses and sum(losses) > 0 else (float(len(wins)) if wins else 0.0)
    avg_trade_ret = float(np.mean([t[12] for t in trade_rows])) if trade_rows else 0.0
    total_costs = float(sum(t[10] for t in trade_rows))

    summary_metrics = {
        "final_equity": final_equity,
        "total_return_pct": total_return_pct,
        "cagr_pct": cagr_pct,
        "sharpe_ratio": sharpe,
        "sortino_ratio": sortino,
        "max_drawdown_pct": max_dd_pct,
        "calmar_ratio": calmar,
        "win_rate_pct": win_rate,
        "profit_factor": profit_factor,
        "avg_trade_return_pct": avg_trade_ret,
        "total_trades": float(len(trade_rows)),
        "total_costs": total_costs,
        "benchmark_return_pct": bench_total_ret,
        "alpha_pct": total_return_pct - bench_total_ret,
    }

    with quantlab_db_session(quantlab_db_path) as conn:
        conn.execute(
            """
            INSERT INTO ml_backtest_runs (
                backtest_id, run_id, strategy_id, backtest_start_date, backtest_end_date,
                initial_capital, benchmark_symbol, universe_config_json, status
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, 'COMPLETED')
            """,
            (
                backtest_id, run_id, strategy_id, dates[0], dates[-1],
                float(initial_capital), benchmark_symbol,
                json.dumps({
                    "mode": eff_mode,
                    "sectors": list(eff_sectors or []),
                    "custom_symbols": list(eff_symbols or []),
                    "only_fno": bool(only_fno),
                    "cap_tiers": list(cap_tiers or []),
                }),
            ),
        )
        conn.executemany(
            """
            INSERT INTO ml_backtest_signals (
                backtest_id, signal_date, symbol, signal_score, predicted_prob,
                rank_order, selected, exclusion_reason
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """,
            signal_rows,
        )
        conn.executemany(
            """
            INSERT INTO ml_backtest_orders (
                order_id, backtest_id, signal_date, execution_date, symbol, side,
                quantity, order_price, executed_price, transaction_cost, status, reason
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            order_rows,
        )
        conn.executemany(
            """
            INSERT INTO ml_backtest_trades (
                trade_id, backtest_id, symbol, sector, entry_date, exit_date, quantity,
                entry_price, exit_price, gross_pnl, total_costs, net_pnl, return_pct,
                holding_days, exit_reason
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            trade_rows,
        )
        conn.executemany(
            """
            INSERT INTO ml_backtest_positions (
                backtest_id, trade_date, symbol, quantity, entry_price,
                market_price, market_value, unrealized_pnl
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """,
            position_rows,
        )
        conn.executemany(
            """
            INSERT INTO ml_backtest_daily_portfolio (
                backtest_id, trade_date, cash, invested_value, total_equity,
                daily_return, drawdown_pct, open_positions_count
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """,
            daily_rows,
        )
        conn.executemany(
            "INSERT INTO ml_backtest_metrics (backtest_id, metric_name, metric_value) VALUES (?, ?, ?)",
            [(backtest_id, k, float(v)) for k, v in summary_metrics.items()],
        )
        if bench_rows:
            conn.executemany(
                """
                INSERT INTO ml_benchmark_performance (
                    backtest_id, benchmark_symbol, trade_date, benchmark_close,
                    benchmark_equity, daily_return
                ) VALUES (?, ?, ?, ?, ?, ?)
                """,
                bench_rows,
            )

    if run.get("model_status") in ("Trained", "Validation Pending", "Validation Passed"):
        update_model_status(
            model_id=run["model_id"],
            new_status="Backtested",
            run_id=run_id,
            notes=f"Backtest {backtest_id} completed (CAGR: {cagr_pct:.2f}%, Sharpe: {sharpe:.2f})",
            db_path=quantlab_db_path,
        )

    emit_progress(progress_cb, 1.0, f"Backtest complete ({len(trade_rows)} trades simulated)!")
    return {
        "backtest_id": backtest_id,
        "run_id": run_id,
        "strategy_id": strategy_id,
        "start_date": dates[0],
        "end_date": dates[-1],
        "metrics": summary_metrics,
        "regime_day_counts": regime_day_counts,
        "regime_score_summary": regime_score_summary,
    }


def list_backtest_runs(
    db_path: Optional[Path] = None,
    order_by: str = "created_at",
) -> List[Dict[str, Any]]:
    """Return all backtest runs enriched with metrics & combination info."""
    with quantlab_db_session(db_path) as conn:
        rows = conn.execute(
            """
            SELECT b.*, s.strategy_name, s.costs_config_json, s.exit_timing,
                   r.algorithm, r.objective, m.model_name, m.model_role
            FROM ml_backtest_runs b
            JOIN ml_strategy_definitions s ON b.strategy_id = s.strategy_id
            JOIN ml_training_runs r ON b.run_id = r.run_id
            JOIN ml_model_definitions m ON r.model_id = m.model_id
            ORDER BY b.created_at DESC
            """
        ).fetchall()
        if not rows:
            return []

        bt_ids = [r["backtest_id"] for r in rows]
        ph = ",".join("?" for _ in bt_ids)
        metric_rows = conn.execute(
            f"SELECT backtest_id, metric_name, metric_value FROM ml_backtest_metrics WHERE backtest_id IN ({ph})",
            bt_ids,
        ).fetchall()
        metrics_by_bt: Dict[str, Dict[str, float]] = {}
        for mr in metric_rows:
            metrics_by_bt.setdefault(mr["backtest_id"], {})[mr["metric_name"]] = mr["metric_value"]

        run_name_rows = conn.execute(
            """
            SELECT r.run_id, m.model_name
            FROM ml_training_runs r
            JOIN ml_model_definitions m ON r.model_id = m.model_id
            """
        ).fetchall()
        run_names = {rn["run_id"]: rn["model_name"] for rn in run_name_rows}

        enriched: List[Dict[str, Any]] = []
        for r in rows:
            item = dict(r)
            m_map = metrics_by_bt.get(item["backtest_id"], {})
            item["cagr_pct"] = m_map.get("cagr_pct")
            item["total_return_pct"] = m_map.get("total_return_pct")
            item["alpha_pct"] = m_map.get("alpha_pct")
            item["sharpe_ratio"] = m_map.get("sharpe_ratio")
            item["max_drawdown_pct"] = m_map.get("max_drawdown_pct")
            item["win_rate_pct"] = m_map.get("win_rate_pct")
            item["total_trades"] = int(m_map["total_trades"]) if m_map.get("total_trades") is not None else 0

            raw_costs = json.loads(item.pop("costs_config_json", "{}") or "{}")
            combo = raw_costs.get("combo_config") or {}
            parts = [item["model_name"]]
            if combo.get("ranking_run_id"):
                parts.append(f"Rank:{run_names.get(combo['ranking_run_id'], combo['ranking_run_id'])}")
            if combo.get("regime_run_id"):
                parts.append(f"Regime:{run_names.get(combo['regime_run_id'], combo['regime_run_id'])}")
            item["combination"] = " + ".join(parts)
            exit_r = raw_costs.get("exit_rules") or {}
            item["exit_rule"] = exit_r.get("mode", item.get("exit_timing", "holding_period"))
            enriched.append(item)

    if order_by == "cagr":
        enriched.sort(
            key=lambda x: (x["cagr_pct"] is not None, x["cagr_pct"] if x["cagr_pct"] is not None else -1e9),
            reverse=True,
        )
    return enriched


def get_backtest_details(backtest_id: str, db_path: Optional[Path] = None) -> Dict[str, Any]:
    """Return backtest metrics, daily equity curve, benchmark curve, and trades."""
    with quantlab_db_session(db_path) as conn:
        run_row = conn.execute("SELECT * FROM ml_backtest_runs WHERE backtest_id = ?", (backtest_id,)).fetchone()
        if not run_row:
            raise ValueError(f"Backtest ID not found: {backtest_id}")
        metrics = {
            r["metric_name"]: r["metric_value"]
            for r in conn.execute("SELECT metric_name, metric_value FROM ml_backtest_metrics WHERE backtest_id = ?", (backtest_id,)).fetchall()
        }
        portfolio = [
            dict(r)
            for r in conn.execute(
                "SELECT * FROM ml_backtest_daily_portfolio WHERE backtest_id = ? ORDER BY trade_date ASC",
                (backtest_id,),
            ).fetchall()
        ]
        benchmark = [
            dict(r)
            for r in conn.execute(
                "SELECT * FROM ml_benchmark_performance WHERE backtest_id = ? ORDER BY trade_date ASC",
                (backtest_id,),
            ).fetchall()
        ]
        trades = [
            dict(r)
            for r in conn.execute(
                "SELECT * FROM ml_backtest_trades WHERE backtest_id = ? ORDER BY entry_date DESC",
                (backtest_id,),
            ).fetchall()
        ]
        current_holdings = []
        if portfolio:
            last_dt = portfolio[-1]["trade_date"]
            current_holdings = [
                dict(r)
                for r in conn.execute(
                    """
                    SELECT trade_date, symbol, quantity, entry_price, market_price, market_value, unrealized_pnl
                    FROM ml_backtest_positions
                    WHERE backtest_id = ? AND trade_date = ?
                    ORDER BY market_value DESC
                    """,
                    (backtest_id, last_dt),
                ).fetchall()
            ]
    if not benchmark and portfolio:
        b_df = _load_benchmark_series(
            benchmark_symbol=run_row["benchmark_symbol"],
            start_date=run_row["backtest_start_date"],
            end_date=run_row["backtest_end_date"],
            quantlab_db_path=db_path,
        )
        if not b_df.empty:
            init_cap = float(run_row["initial_capital"])
            base_close = float(b_df["close"].iloc[0])
            for r in b_df.itertuples(index=False):
                b_eq = (float(r.close) / base_close) * init_cap if base_close > 0 else init_cap
                benchmark.append({
                    "backtest_id": backtest_id,
                    "benchmark_symbol": run_row["benchmark_symbol"],
                    "trade_date": r.trade_date,
                    "benchmark_close": float(r.close),
                    "benchmark_equity": b_eq,
                    "daily_return": 0.0 if pd.isna(r.daily_return) else float(r.daily_return),
                })
            if not metrics.get("benchmark_return_pct") and base_close > 0:
                b_ret_pct = (float(b_df["close"].iloc[-1]) / base_close - 1.0) * 100.0
                metrics["benchmark_return_pct"] = b_ret_pct
                if "total_return_pct" in metrics:
                    metrics["alpha_pct"] = metrics["total_return_pct"] - b_ret_pct
    return {
        "run": dict(run_row),
        "metrics": metrics,
        "portfolio": portfolio,
        "benchmark": benchmark,
        "trades": trades,
        "current_holdings": current_holdings,
    }


def save_master_strategy_from_backtest(
    backtest_id: str,
    master_name: str,
    notes: Optional[str] = None,
    db_path: Optional[Path] = None,
) -> str:
    """Save a completed backtest's models, strategy rules, universe, and benchmark as a Master Strategy."""
    clean_name = master_name.strip()
    if not clean_name:
        raise ValueError("Master Strategy name cannot be empty.")

    with quantlab_db_session(db_path) as conn:
        bt_row = conn.execute("SELECT * FROM ml_backtest_runs WHERE backtest_id = ?", (backtest_id,)).fetchone()
        if not bt_row:
            raise ValueError(f"Backtest not found: {backtest_id}")
        strat_row = conn.execute(
            "SELECT * FROM ml_strategy_definitions WHERE strategy_id = ?",
            (bt_row["strategy_id"],),
        ).fetchone()
        if not strat_row:
            raise ValueError(f"Strategy definition not found: {bt_row['strategy_id']}")

        metrics = {
            r["metric_name"]: r["metric_value"]
            for r in conn.execute(
                "SELECT metric_name, metric_value FROM ml_backtest_metrics WHERE backtest_id = ?",
                (backtest_id,),
            ).fetchall()
        }
        raw_costs = json.loads(strat_row["costs_config_json"] or "{}")
        combo_config = raw_costs.get("combo_config") or {}
        exit_rules = raw_costs.get("exit_rules") or {
            "mode": strat_row["exit_timing"] or "holding_period",
            "enforce_max_holding": True,
        }
        slippage_bps = float(raw_costs.get("slippage_pct", DEFAULT_COSTS_CONFIG["slippage_pct"]) * 10000.0)

        strategy_config = {
            "selection_method": strat_row["selection_method"],
            "top_n": int(strat_row["top_n"]),
            "min_probability": strat_row["min_probability"],
            "min_expected_return": strat_row["min_expected_return"],
            "allocation_method": strat_row["allocation_method"],
            "max_allocation_pct": float(strat_row["max_allocation_pct"]),
            "holding_days": int(strat_row["holding_days"]),
            "entry_timing": strat_row["entry_timing"],
            "stop_loss_pct": strat_row["stop_loss_pct"],
            "take_profit_pct": strat_row["take_profit_pct"],
            "non_overlapping": bool(strat_row["non_overlapping"]),
            "slippage_bps": slippage_bps,
            "exit_rules": exit_rules,
        }
        universe_config = json.loads(bt_row["universe_config_json"] or "{}")

        existing = conn.execute(
            "SELECT master_id FROM ml_master_strategies WHERE master_name = ?",
            (clean_name,),
        ).fetchone()
        if existing:
            master_id = existing["master_id"]
            conn.execute(
                """
                UPDATE ml_master_strategies
                SET notes = ?, primary_run_id = ?, ranking_run_id = ?, regime_run_id = ?,
                    strategy_config_json = ?, universe_config_json = ?, combo_config_json = ?,
                    benchmark_symbol = ?, initial_capital = ?, source_backtest_id = ?,
                    last_cagr_pct = ?, last_alpha_pct = ?, last_sharpe_ratio = ?,
                    updated_at = datetime('now')
                WHERE master_id = ?
                """,
                (
                    notes,
                    bt_row["run_id"],
                    combo_config.get("ranking_run_id"),
                    combo_config.get("regime_run_id"),
                    json.dumps(strategy_config),
                    json.dumps(universe_config),
                    json.dumps(combo_config),
                    bt_row["benchmark_symbol"],
                    float(bt_row["initial_capital"]),
                    backtest_id,
                    metrics.get("cagr_pct"),
                    metrics.get("alpha_pct"),
                    metrics.get("sharpe_ratio"),
                    master_id,
                ),
            )
            return master_id

        master_id = f"MST-{uuid.uuid4().hex[:10].upper()}"
        conn.execute(
            """
            INSERT INTO ml_master_strategies (
                master_id, master_name, notes, primary_run_id, ranking_run_id, regime_run_id,
                strategy_config_json, universe_config_json, combo_config_json,
                benchmark_symbol, initial_capital, source_backtest_id,
                last_cagr_pct, last_alpha_pct, last_sharpe_ratio
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                master_id,
                clean_name,
                notes,
                bt_row["run_id"],
                combo_config.get("ranking_run_id"),
                combo_config.get("regime_run_id"),
                json.dumps(strategy_config),
                json.dumps(universe_config),
                json.dumps(combo_config),
                bt_row["benchmark_symbol"],
                float(bt_row["initial_capital"]),
                backtest_id,
                metrics.get("cagr_pct"),
                metrics.get("alpha_pct"),
                metrics.get("sharpe_ratio"),
            ),
        )
        return master_id


def list_master_strategies(
    search_query: Optional[str] = None,
    db_path: Optional[Path] = None,
) -> List[Dict[str, Any]]:
    """List saved Master Strategies with model names, optionally filtered by search query."""
    with quantlab_db_session(db_path) as conn:
        rows = conn.execute(
            """
            SELECT * FROM ml_master_strategies
            ORDER BY updated_at DESC, created_at DESC
            """
        ).fetchall()
        run_names = {
            r["run_id"]: f"{r['model_name']} v{r['version_number']}"
            for r in conn.execute(
                """
                SELECT r.run_id, m.model_name, r.version_number
                FROM ml_training_runs r
                JOIN ml_model_definitions m ON r.model_id = m.model_id
                """
            ).fetchall()
        }

    items: List[Dict[str, Any]] = []
    q = (search_query or "").strip().lower()
    for r in rows:
        item = dict(r)
        item["primary_model"] = run_names.get(item["primary_run_id"], item["primary_run_id"])
        item["ranking_model"] = run_names.get(item["ranking_run_id"], item["ranking_run_id"]) if item.get("ranking_run_id") else "-"
        item["regime_model"] = run_names.get(item["regime_run_id"], item["regime_run_id"]) if item.get("regime_run_id") else "-"
        item["strategy_config"] = json.loads(item["strategy_config_json"] or "{}")
        item["universe_config"] = json.loads(item["universe_config_json"] or "{}")
        item["combo_config"] = json.loads(item["combo_config_json"] or "{}")
        if q:
            haystack = " ".join([
                str(item.get("master_name", "")),
                str(item.get("notes") or ""),
                str(item.get("primary_model", "")),
                str(item.get("ranking_model", "")),
                str(item.get("regime_model", "")),
                str(item.get("benchmark_symbol", "")),
            ]).lower()
            if q not in haystack:
                continue
        items.append(item)
    return items


def get_master_strategy(master_id: str, db_path: Optional[Path] = None) -> Dict[str, Any]:
    """Fetch a single Master Strategy with parsed JSON configs."""
    with quantlab_db_session(db_path) as conn:
        row = conn.execute("SELECT * FROM ml_master_strategies WHERE master_id = ?", (master_id,)).fetchone()
        if not row:
            raise ValueError(f"Master Strategy not found: {master_id}")
    item = dict(row)
    item["strategy_config"] = json.loads(item["strategy_config_json"] or "{}")
    item["universe_config"] = json.loads(item["universe_config_json"] or "{}")
    item["combo_config"] = json.loads(item["combo_config_json"] or "{}")
    return item


def update_master_strategy(
    master_id: str,
    master_name: Optional[str] = None,
    notes: Optional[str] = None,
    benchmark_symbol: Optional[str] = None,
    initial_capital: Optional[float] = None,
    strategy_config: Optional[Dict[str, Any]] = None,
    universe_config: Optional[Dict[str, Any]] = None,
    combo_config: Optional[Dict[str, Any]] = None,
    db_path: Optional[Path] = None,
) -> None:
    """Update editable parameters of a saved Master Strategy."""
    cur = get_master_strategy(master_id, db_path=db_path)
    new_name = master_name.strip() if master_name is not None else cur["master_name"]
    if not new_name:
        raise ValueError("Master Strategy name cannot be empty.")
    new_notes = notes if notes is not None else cur.get("notes")
    new_bench = benchmark_symbol if benchmark_symbol is not None else cur["benchmark_symbol"]
    new_cap = float(initial_capital) if initial_capital is not None else float(cur["initial_capital"])
    new_strat = strategy_config if strategy_config is not None else cur["strategy_config"]
    new_univ = universe_config if universe_config is not None else cur["universe_config"]
    new_combo = combo_config if combo_config is not None else cur["combo_config"]

    with quantlab_db_session(db_path) as conn:
        conn.execute(
            """
            UPDATE ml_master_strategies
            SET master_name = ?, notes = ?, benchmark_symbol = ?, initial_capital = ?,
                ranking_run_id = ?, regime_run_id = ?,
                strategy_config_json = ?, universe_config_json = ?, combo_config_json = ?,
                updated_at = datetime('now')
            WHERE master_id = ?
            """,
            (
                new_name,
                new_notes,
                new_bench,
                new_cap,
                new_combo.get("ranking_run_id") if new_combo else None,
                new_combo.get("regime_run_id") if new_combo else None,
                json.dumps(new_strat),
                json.dumps(new_univ),
                json.dumps(new_combo or {}),
                master_id,
            ),
        )


def delete_master_strategy(master_id: str, db_path: Optional[Path] = None) -> None:
    """Delete a saved Master Strategy (preserves historical backtest runs)."""
    with quantlab_db_session(db_path) as conn:
        conn.execute("DELETE FROM ml_master_strategies WHERE master_id = ?", (master_id,))


def replay_master_strategy(
    master_id: str,
    backtest_start_date: str,
    backtest_end_date: str,
    market_db_path: Optional[Path] = None,
    quantlab_db_path: Optional[Path] = None,
    progress_cb: ProgressCallback = None,
) -> Dict[str, Any]:
    """Replay a saved Master Strategy over a chosen date window using its saved models and parameters."""
    mst = get_master_strategy(master_id, db_path=quantlab_db_path)
    sc = mst["strategy_config"]
    uc = mst["universe_config"]
    cc = mst["combo_config"]

    costs = dict(DEFAULT_COSTS_CONFIG)
    costs["slippage_pct"] = float(sc.get("slippage_bps", 5.0)) / 10000.0

    sid = create_strategy_definition(
        strategy_name=f"{mst['master_name']}__replay",
        selection_method=sc.get("selection_method", "top_n"),
        top_n=int(sc.get("top_n", 10)),
        min_probability=sc.get("min_probability"),
        min_expected_return=sc.get("min_expected_return"),
        allocation_method=sc.get("allocation_method", "compounded_equal"),
        max_allocation_pct=float(sc.get("max_allocation_pct", 0.15)),
        holding_days=int(sc.get("holding_days", 5)),
        entry_timing=sc.get("entry_timing", "next_open"),
        stop_loss_pct=sc.get("stop_loss_pct"),
        take_profit_pct=sc.get("take_profit_pct"),
        non_overlapping=bool(sc.get("non_overlapping", True)),
        costs_config=costs,
        exit_rules=sc.get("exit_rules"),
        combo_config=cc or None,
        db_path=quantlab_db_path,
    )

    res = run_backtest(
        run_id=mst["primary_run_id"],
        strategy_id=sid,
        backtest_start_date=backtest_start_date,
        backtest_end_date=backtest_end_date,
        initial_capital=float(mst["initial_capital"]),
        benchmark_symbol=mst["benchmark_symbol"],
        universe_mode=uc.get("mode"),
        sectors=uc.get("sectors") or None,
        custom_symbols=uc.get("custom_symbols") or None,
        only_fno=bool(uc.get("only_fno", False)),
        cap_tiers=uc.get("cap_tiers") or None,
        market_db_path=market_db_path,
        quantlab_db_path=quantlab_db_path,
        progress_cb=progress_cb,
    )

    with quantlab_db_session(quantlab_db_path) as conn:
        conn.execute(
            """
            UPDATE ml_master_strategies
            SET source_backtest_id = ?, last_cagr_pct = ?, last_alpha_pct = ?,
                last_sharpe_ratio = ?, updated_at = datetime('now')
            WHERE master_id = ?
            """,
            (
                res["backtest_id"],
                res["metrics"].get("cagr_pct"),
                res["metrics"].get("alpha_pct"),
                res["metrics"].get("sharpe_ratio"),
                master_id,
            ),
        )
    return res

