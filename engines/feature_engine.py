"""Feature engineering pipeline organizing daily, weekly, price-action, and relative-strength features."""

from pathlib import Path
from typing import Dict, List, Optional, Sequence
import numpy as np
import pandas as pd

from config.settings import DEFAULT_BENCHMARK_SYMBOL
from database.connection import quantlab_db_session
from engines.indicator_engine import (
    attach_completed_weekly_indicators,
    compute_daily_indicators,
)

FEATURE_GROUPS: Dict[str, List[str]] = {
    "momentum": [
        "rsi14", "roc10", "roc20", "macd", "macd_signal", "macd_hist",
        "momentum_10", "stoch_k", "stoch_d",
    ],
    "trend": [
        "ema20", "ema50", "ema100", "ema200", "sma20", "sma50", "sma200",
        "sma20_slope", "sma50_slope", "adx14", "plus_di14", "minus_di14",
        "price_vs_ema20_pct", "price_vs_sma50_pct", "price_vs_sma200_pct",
    ],
    "volatility": [
        "atr14", "atr_pct", "bb_width", "bb_position", "hist_vol_20d", "daily_range_pct",
    ],
    "volume": [
        "rel_volume", "vol_change_1d", "obv_ratio_20d", "vol_price_corr_10d",
    ],
    "price_action": [
        "ret_1d", "ret_3d", "ret_5d", "candle_body_pct", "upper_wick_pct",
        "lower_wick_pct", "gap_pct", "high_low_range_pct", "ha_green_2d",
    ],
    "relative_strength": [
        "rs_vs_nifty_5d", "rs_vs_nifty_20d", "rs_vs_sector_5d",
        "rs_vs_sector_20d", "cs_momentum_rank_20d",
    ],
    "sector": [
        "sector_ret_1d", "sector_ret_5d", "sector_ret_20d",
        "sector_breadth_above_sma50", "sector_avg_rsi14",
        "sector_rel_volume", "sector_momentum_rank_20d",
    ],
    "weekly": [
        "w_rsi14", "w_sma10_slope", "w_sma40_slope", "w_adx14", "w_roc12",
        "w_atr_pct", "w_bb_width", "w_bb_position", "w_rel_volume",
        "w_dist_high_20w", "w_dist_high_50w",
    ],
}


def get_available_feature_names(
    feature_groups: Optional[Sequence[str]] = None,
    include_weekly: bool = True,
) -> List[str]:
    """Return ordered list of feature names for the requested groups."""
    groups = list(feature_groups) if feature_groups else [
        g for g in FEATURE_GROUPS if g != "weekly"
    ]
    if include_weekly and "weekly" not in groups:
        groups.append("weekly")
    if not include_weekly:
        groups = [g for g in groups if g != "weekly"]

    seen = set()
    features: List[str] = []
    for g in groups:
        for col in FEATURE_GROUPS.get(g, []):
            if col not in seen:
                seen.add(col)
                features.append(col)
    return features


def _load_benchmark_returns(
    benchmark_symbol: str = DEFAULT_BENCHMARK_SYMBOL,
    quantlab_db_path: Optional[Path] = None,
) -> pd.DataFrame:
    """Load benchmark close series for relative strength calculations."""
    with quantlab_db_session(quantlab_db_path) as conn:
        df = pd.read_sql_query(
            """
            SELECT trade_date, close AS bench_close
            FROM benchmark_daily_ohlcv
            WHERE symbol = ?
            ORDER BY trade_date ASC
            """,
            conn,
            params=(benchmark_symbol,),
        )
    if not df.empty:
        df["trade_date"] = pd.to_datetime(df["trade_date"])
        df["bench_ret_5d"] = df["bench_close"].pct_change(5) * 100.0
        df["bench_ret_20d"] = df["bench_close"].pct_change(20) * 100.0
    return df


def build_feature_matrix(
    ohlcv_df: pd.DataFrame,
    feature_groups: Optional[Sequence[str]] = None,
    selected_features: Optional[Sequence[str]] = None,
    include_weekly: bool = True,
    start_date: Optional[str] = None,
    end_date: Optional[str] = None,
    quantlab_db_path: Optional[Path] = None,
) -> tuple[pd.DataFrame, List[str]]:
    """Compute indicators and assemble point-in-time ML features.

    Returns (dataframe_with_metadata_and_features, list_of_feature_columns).
    """
    if ohlcv_df.empty:
        return ohlcv_df.copy(), []

    df = compute_daily_indicators(ohlcv_df)
    if include_weekly:
        df = attach_completed_weekly_indicators(df)

    df = df.sort_values(["symbol", "trade_date"]).reset_index(drop=True)
    grp_close = df.groupby("symbol")["close"]

    # Price action features
    df["ret_1d"] = grp_close.pct_change(1) * 100.0
    df["ret_3d"] = grp_close.pct_change(3) * 100.0
    df["ret_5d"] = grp_close.pct_change(5) * 100.0
    df["ret_20d_tmp"] = grp_close.pct_change(20) * 100.0

    rng = (df["high"] - df["low"]).replace(0, np.nan)
    df["candle_body_pct"] = (df["close"] - df["open"]).abs() / rng
    df["upper_wick_pct"] = (df["high"] - np.maximum(df["open"], df["close"])) / rng
    df["lower_wick_pct"] = (np.minimum(df["open"], df["close"]) - df["low"]) / rng
    prev_close = grp_close.shift(1)
    df["gap_pct"] = (df["open"] - prev_close) / prev_close.replace(0, np.nan) * 100.0
    df["high_low_range_pct"] = (df["high"] - df["low"]) / df["close"].replace(0, np.nan) * 100.0

    # Volume extensions
    df["obv_ratio_20d"] = (df["obv"] - df["obv_sma20"]) / df["obv_sma20"].abs().replace(0, np.nan)
    corr_parts = [
        grp["close"].rolling(10, min_periods=10).corr(grp["volume"].astype(float))
        for _, grp in df.groupby("symbol", sort=False)
    ]
    df["vol_price_corr_10d"] = pd.concat(corr_parts).sort_index() if corr_parts else np.nan

    # Relative strength vs NIFTY50_EW
    bench = _load_benchmark_returns(quantlab_db_path=quantlab_db_path)
    if not bench.empty:
        df = df.merge(bench[["trade_date", "bench_ret_5d", "bench_ret_20d"]], on="trade_date", how="left")
        df["rs_vs_nifty_5d"] = df["ret_5d"] - df["bench_ret_5d"]
        df["rs_vs_nifty_20d"] = df["ret_20d_tmp"] - df["bench_ret_20d"]
    else:
        df["rs_vs_nifty_5d"] = np.nan
        df["rs_vs_nifty_20d"] = np.nan

    # Relative strength & Sector features (point-in-time cross-sectional)
    if "sector" in df.columns:
        sec_col = df["sector"].fillna("UNKNOWN")
        sec_1 = df.groupby([sec_col, "trade_date"])["ret_1d"].transform("mean")
        sec_5 = df.groupby([sec_col, "trade_date"])["ret_5d"].transform("mean")
        sec_20 = df.groupby([sec_col, "trade_date"])["ret_20d_tmp"].transform("mean")
        df["sector_ret_1d"] = sec_1
        df["sector_ret_5d"] = sec_5
        df["sector_ret_20d"] = sec_20
        df["sector_breadth_above_sma50"] = (
            (df["close"] > df["sma50"]).astype(float).groupby([sec_col, df["trade_date"]]).transform("mean")
        )
        df["sector_avg_rsi14"] = df.groupby([sec_col, "trade_date"])["rsi14"].transform("mean")
        df["sector_rel_volume"] = df.groupby([sec_col, "trade_date"])["rel_volume"].transform("mean")
        sec_daily = (
            df.assign(_sec=sec_col)
            .groupby(["trade_date", "_sec"], as_index=False)["sector_ret_20d"]
            .first()
        )
        sec_daily["sector_momentum_rank_20d"] = sec_daily.groupby("trade_date")["sector_ret_20d"].rank(pct=True)
        df = df.merge(
            sec_daily[["trade_date", "_sec", "sector_momentum_rank_20d"]].rename(columns={"_sec": "sector"}),
            on=["trade_date", "sector"],
            how="left",
        )
        df["rs_vs_sector_5d"] = df["ret_5d"] - sec_5
        df["rs_vs_sector_20d"] = df["ret_20d_tmp"] - sec_20
    else:
        for col in (
            "sector_ret_1d", "sector_ret_5d", "sector_ret_20d",
            "sector_breadth_above_sma50", "sector_avg_rsi14",
            "sector_rel_volume", "sector_momentum_rank_20d",
            "rs_vs_sector_5d", "rs_vs_sector_20d",
        ):
            df[col] = np.nan

    # Cross-sectional momentum rank (percentile rank per trade_date)
    df["cs_momentum_rank_20d"] = df.groupby("trade_date")["ret_20d_tmp"].rank(pct=True)

    df = df.drop(columns=["ret_20d_tmp", "bench_ret_5d", "bench_ret_20d"], errors="ignore")

    # Trim warm-up window if requested
    if start_date:
        df = df[df["trade_date"] >= pd.Timestamp(start_date)]
    if end_date:
        df = df[df["trade_date"] <= pd.Timestamp(end_date)]

    if selected_features:
        feature_cols = [c for c in selected_features if c in df.columns]
    else:
        candidates = get_available_feature_names(feature_groups=feature_groups, include_weekly=include_weekly)
        feature_cols = [c for c in candidates if c in df.columns]

    # Replace +/-inf with NaN for clean ML handling
    df[feature_cols] = df[feature_cols].replace([np.inf, -np.inf], np.nan)
    return df.reset_index(drop=True), feature_cols
