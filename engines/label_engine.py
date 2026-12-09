"""Configurable target & label generation engine with corporate-action exclusion and purging."""

from pathlib import Path
from typing import Optional
import numpy as np
import pandas as pd

from config.settings import DEFAULT_SPIKE_EXCLUSION_WINDOW
from engines.data_loader import get_spike_exclusion_windows


TARGET_DEFINITIONS = {
    "positive_1d_return": {"objective": "classification", "horizon_days": 1, "threshold": 0.0},
    "positive_3d_return": {"objective": "classification", "horizon_days": 3, "threshold": 0.0},
    "positive_5d_return": {"objective": "classification", "horizon_days": 5, "threshold": 0.0},
    "positive_10d_return": {"objective": "classification", "horizon_days": 10, "threshold": 0.0},
    "positive_20d_return": {"objective": "classification", "horizon_days": 20, "threshold": 0.0},
    "return_above_threshold": {"objective": "classification", "horizon_days": 5, "threshold": 0.02},
    "breakout_n_day": {"objective": "classification", "horizon_days": 5, "threshold": 0.03},
    "expected_1d_return": {"objective": "regression", "horizon_days": 1},
    "expected_3d_return": {"objective": "regression", "horizon_days": 3},
    "expected_5d_return": {"objective": "regression", "horizon_days": 5},
    "expected_10d_return": {"objective": "regression", "horizon_days": 10},
    "expected_20d_return": {"objective": "regression", "horizon_days": 20},
    "future_volatility": {"objective": "regression", "horizon_days": 5},
    "forward_return_rank": {"objective": "ranking", "horizon_days": 5},
}


def generate_targets(
    df: pd.DataFrame,
    target_name: str = "positive_5d_return",
    horizon_days: Optional[int] = None,
    threshold: Optional[float] = None,
    execution_convention: str = "next_open_to_close",
    exclude_corporate_actions: bool = True,
    spike_window_days: int = DEFAULT_SPIKE_EXCLUSION_WINDOW,
    quantlab_db_path: Optional[Path] = None,
    market_db_path: Optional[Path] = None,
) -> pd.DataFrame:
    """Generate forward labels using strict chronological indexing and spike exclusion.

    Default execution convention (`next_open_to_close`):
    - Signal generated after market close on date T
    - Entry at next session's open: `open[T+1]`
    - Exit at close after `horizon_days` sessions: `close[T+horizon_days]`
    """
    if df.empty:
        return df.copy()

    cfg = TARGET_DEFINITIONS.get(target_name, {})
    h = int(horizon_days if horizon_days is not None else cfg.get("horizon_days", 5))
    thresh = float(threshold if threshold is not None else cfg.get("threshold", 0.0))

    work = df.sort_values(["symbol", "trade_date"]).reset_index(drop=True).copy()
    grp = work.groupby("symbol", sort=False)

    entry_price = grp["open"].shift(-1) if execution_convention == "next_open_to_close" else work["close"]
    exit_price = grp["close"].shift(-h)
    work["forward_return"] = (exit_price / entry_price.replace(0, np.nan)) - 1.0

    if target_name in (
        "positive_1d_return",
        "positive_3d_return",
        "positive_5d_return",
        "positive_10d_return",
        "positive_20d_return",
        "return_above_threshold",
    ):
        work["target"] = np.where(
            work["forward_return"].notna(),
            (work["forward_return"] > thresh).astype(int),
            np.nan,
        )
    elif target_name == "breakout_n_day":
        future_high = (
            grp["high"]
            .transform(lambda s: s.shift(-1).rolling(h, min_periods=h).max().shift(-(h - 1)))
        )
        max_gain = (future_high / entry_price.replace(0, np.nan)) - 1.0
        work["target"] = np.where(max_gain.notna(), (max_gain >= thresh).astype(int), np.nan)
    elif target_name == "future_volatility":
        daily_ret = grp["close"].pct_change()
        work["target"] = (
            daily_ret.groupby(work["symbol"])
            .transform(lambda s: s.shift(-1).rolling(h, min_periods=h).std().shift(-(h - 1)))
            * np.sqrt(252.0)
        )
    elif target_name == "forward_return_rank":
        work["target"] = work.groupby("trade_date")["forward_return"].rank(pct=True)
    else:
        # Regression expected return
        work["target"] = work["forward_return"]

    # Exclude rows where signal date OR forward window overlaps a corporate-action spike
    if exclude_corporate_actions:
        excl = get_spike_exclusion_windows(
            window_trading_days=spike_window_days,
            quantlab_db_path=quantlab_db_path,
            market_db_path=market_db_path,
        )
        if not excl.empty:
            excl_set = set(zip(excl["symbol"], excl["trade_date"]))
            is_bad = pd.Series(
                [(s, d) in excl_set for s, d in zip(work["symbol"], work["trade_date"])],
                index=work.index,
            )
            work = work[~is_bad].reset_index(drop=True)

    return work.dropna(subset=["target"]).reset_index(drop=True)


def purged_chronological_split(
    df: pd.DataFrame,
    train_end_date: str,
    val_start_date: Optional[str] = None,
    purge_days: int = 5,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Split dataset chronologically with a purge gap of `purge_days` trading sessions.

    Prevents overlapping forward-return labels from leaking across train/validation.
    """
    work = df.sort_values(["trade_date", "symbol"]).reset_index(drop=True)
    unique_dates = np.sort(work["trade_date"].unique())
    t_end = pd.Timestamp(train_end_date)

    train_df = work[work["trade_date"] <= t_end].copy()
    post_dates = unique_dates[unique_dates > t_end]

    if len(post_dates) <= purge_days:
        return train_df, work.iloc[0:0].copy()

    effective_val_start = pd.Timestamp(post_dates[purge_days])
    if val_start_date:
        requested = pd.Timestamp(val_start_date)
        effective_val_start = max(effective_val_start, requested)

    val_df = work[work["trade_date"] >= effective_val_start].copy()
    return train_df, val_df
