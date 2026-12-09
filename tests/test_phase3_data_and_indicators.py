"""Phase 3 tests for historical data loading, corporate-action flags, NIFTY50_EW, and indicators."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from database.schema import init_quantlab_db
from engines.data_loader import (
    build_and_store_nifty50_ew_benchmark,
    get_spike_exclusion_windows,
    get_universe_symbols,
    load_daily_ohlcv,
    scan_and_store_data_quality_flags,
)
from engines.indicator_engine import (
    attach_completed_weekly_indicators,
    compute_daily_indicators,
)


def test_universe_selection_and_warmup_loading():
    nifty_syms = get_universe_symbols(mode="sector", sectors=["NIFTY50"], min_history_days=500)
    assert len(nifty_syms) == 50

    full_syms = get_universe_symbols(mode="full", min_history_days=500)
    assert len(full_syms) >= 1200

    df = load_daily_ohlcv(
        symbols=["RELIANCE", "TCS"],
        start_date="2025-01-01",
        end_date="2025-03-31",
        warmup_days=250,
    )
    assert not df.empty
    assert df["trade_date"].min() < pd.Timestamp("2024-06-01")
    assert df["trade_date"].max() <= pd.Timestamp("2025-03-31")


def test_data_quality_flags_and_spike_exclusion_windows(tmp_path):
    qdb = tmp_path / "test_q.db"
    init_quantlab_db(qdb)

    stats = scan_and_store_data_quality_flags(quantlab_db_path=qdb)
    assert stats["corporate_action_spikes"] == 35
    assert stats["short_history_symbols"] == 240

    excl = get_spike_exclusion_windows(window_trading_days=5, quantlab_db_path=qdb)
    assert not excl.empty
    # ABFRL had a -55.86% demerger drop on 2025-05-22; +/-5 trading days must be excluded
    abfrl_dates = set(excl.loc[excl["symbol"] == "ABFRL", "trade_date"].dt.strftime("%Y-%m-%d"))
    assert "2025-05-22" in abfrl_dates
    assert len(abfrl_dates) >= 11


def test_nifty50_ew_benchmark_builder(tmp_path):
    qdb = tmp_path / "test_bench.db"
    init_quantlab_db(qdb)

    res = build_and_store_nifty50_ew_benchmark(quantlab_db_path=qdb)
    assert res["rows_written"] >= 1100
    assert res["min_date"] == "2022-06-01"


def test_daily_indicators_reconstruction():
    df = load_daily_ohlcv(
        symbols=["RELIANCE", "INFY"],
        start_date="2024-01-01",
        end_date="2025-06-30",
        warmup_days=250,
    )
    ind = compute_daily_indicators(df)
    expected_cols = {
        "ema20", "ema50", "ema100", "ema200", "sma20", "sma50", "sma200",
        "adx14", "rsi14", "roc10", "roc20", "macd", "macd_signal", "macd_hist",
        "stoch_k", "stoch_d", "atr14", "atr_pct", "bb_width", "bb_position",
        "hist_vol_20d", "rel_volume", "obv", "strategic_score", "strategic_grade",
    }
    assert expected_cols.issubset(set(ind.columns))

    recent = ind[ind["trade_date"] >= "2024-06-01"]
    assert recent["sma200"].notna().all()
    assert recent["rsi14"].between(0, 100).all()
    assert recent["strategic_score"].between(0, 100).all()


def test_weekly_indicators_have_zero_lookahead_bias():
    dates = pd.bdate_range("2024-01-01", periods=100)
    rng = np.random.default_rng(42)
    close = 100.0 + np.cumsum(rng.normal(0.1, 1.0, size=len(dates)))

    base_df = pd.DataFrame({
        "symbol": "TEST",
        "trade_date": dates,
        "open": close - 0.5,
        "high": close + 1.0,
        "low": close - 1.0,
        "close": close,
        "volume": 100_000,
        "sector": "IT",
    })
    # Perturb Friday of the LAST week dramatically
    perturbed_df = base_df.copy()
    last_friday_idx = len(perturbed_df) - 1
    perturbed_df.loc[last_friday_idx, "close"] *= 3.0
    perturbed_df.loc[last_friday_idx, "high"] *= 3.0

    d1 = attach_completed_weekly_indicators(compute_daily_indicators(base_df))
    d2 = attach_completed_weekly_indicators(compute_daily_indicators(perturbed_df))

    # All days in the last week (including Friday itself) must have identical weekly features
    last_week_mask = d1["trade_date"] >= (dates[-1] - pd.Timedelta(days=4))
    w_cols = [c for c in d1.columns if c.startswith("w_")]
    pd.testing.assert_frame_equal(
        d1.loc[last_week_mask, w_cols].reset_index(drop=True),
        d2.loc[last_week_mask, w_cols].reset_index(drop=True),
    )
