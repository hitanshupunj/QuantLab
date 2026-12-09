"""Phase 4 tests for feature matrix construction, target generation, spike exclusion, and purging."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from engines.data_loader import load_daily_ohlcv
from engines.feature_engine import FEATURE_GROUPS, build_feature_matrix
from engines.label_engine import generate_targets, purged_chronological_split


def test_feature_matrix_groups_and_relative_strength():
    df = load_daily_ohlcv(
        symbols=["RELIANCE", "TCS", "INFY", "HDFCBANK"],
        start_date="2024-06-01",
        end_date="2025-06-30",
        warmup_days=250,
    )
    feat_df, cols = build_feature_matrix(
        df,
        feature_groups=["momentum", "trend", "price_action", "relative_strength"],
        include_weekly=True,
        start_date="2024-06-01",
        end_date="2025-06-30",
    )
    assert not feat_df.empty
    assert feat_df["trade_date"].min() >= pd.Timestamp("2024-06-01")
    for expected in ["rsi14", "ema200", "candle_body_pct", "rs_vs_nifty_5d", "cs_momentum_rank_20d", "w_rsi14"]:
        assert expected in cols
    assert feat_df["cs_momentum_rank_20d"].dropna().between(0.0, 1.0).all()


def test_feature_selection_individual_subset():
    df = load_daily_ohlcv(
        symbols=["RELIANCE"],
        start_date="2025-01-01",
        end_date="2025-03-31",
        warmup_days=60,
    )
    feat_df, cols = build_feature_matrix(
        df,
        selected_features=["rsi14", "atr_pct", "w_roc12"],
        include_weekly=True,
        start_date="2025-01-01",
    )
    assert cols == ["rsi14", "atr_pct", "w_roc12"]


def test_target_generation_next_open_to_close_exact():
    dates = pd.bdate_range("2025-01-01", periods=10)
    synth = pd.DataFrame({
        "symbol": ["ABC"] * 10,
        "trade_date": dates,
        "open": [100.0, 102.0, 103.0, 104.0, 105.0, 106.0, 107.0, 108.0, 109.0, 110.0],
        "high": [101.0, 103.0, 104.0, 105.0, 106.0, 112.0, 108.0, 109.0, 110.0, 111.0],
        "low": [99.0, 101.0, 102.0, 103.0, 104.0, 105.0, 106.0, 107.0, 108.0, 109.0],
        "close": [100.5, 102.5, 103.5, 104.5, 105.5, 110.0, 107.5, 108.5, 109.5, 110.5],
        "volume": [1000] * 10,
    })
    labeled = generate_targets(
        synth,
        target_name="positive_5d_return",
        horizon_days=5,
        exclude_corporate_actions=False,
    )
    # Row 0 (T=0): entry = open[1] = 102.0, exit = close[5] = 110.0 -> (110/102 - 1)
    expected_ret = (110.0 / 102.0) - 1.0
    assert labeled.loc[0, "forward_return"] == pytest.approx(expected_ret, rel=1e-6)
    assert labeled.loc[0, "target"] == 1
    assert len(labeled) == 5  # Last 5 rows have no T+5 close


def test_corporate_action_window_excluded_from_labels():
    df = load_daily_ohlcv(
        symbols=["ABFRL"],
        start_date="2025-05-01",
        end_date="2025-06-15",
        warmup_days=30,
    )
    labeled = generate_targets(df, target_name="positive_5d_return", exclude_corporate_actions=True)
    # ABFRL had a -55.86% demerger drop on 2025-05-22; must not appear in labeled targets
    dates_str = set(labeled["trade_date"].dt.strftime("%Y-%m-%d"))
    assert "2025-05-22" not in dates_str


def test_purged_chronological_split():
    dates = pd.bdate_range("2025-01-01", periods=30)
    df = pd.DataFrame({
        "symbol": ["XYZ"] * 30,
        "trade_date": dates,
        "target": np.arange(30),
    })
    train_df, val_df = purged_chronological_split(
        df,
        train_end_date=dates[14].strftime("%Y-%m-%d"),
        purge_days=5,
    )
    assert train_df["trade_date"].max() == dates[14]
    # 5 trading days (indices 15,16,17,18,19) purged -> val starts at index 20
    assert val_df["trade_date"].min() == dates[20]
