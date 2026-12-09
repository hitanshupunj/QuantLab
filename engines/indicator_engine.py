"""Historical daily and completed-week technical indicator reconstruction engine.

Preserves BullRadar's indicator semantics from daily_indicator_engine.py,
indicator_engine.py, and fundamental/technicals.py while eliminating look-ahead
bias and supporting full multi-year chronological history.
"""

from typing import Optional
import numpy as np
import pandas as pd


def rsi_wilder(prices: pd.Series, window: int = 14) -> pd.Series:
    """Calculate Wilder's RSI vectorially (matching BullRadar rsi_wilder)."""
    delta = prices.diff()
    gain = delta.where(delta > 0, 0.0)
    loss = -delta.where(delta < 0, 0.0)
    avg_gain = gain.ewm(alpha=1.0 / window, min_periods=window, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1.0 / window, min_periods=window, adjust=False).mean()
    rs = avg_gain / avg_loss.replace(0, np.nan)
    return 100.0 - (100.0 / (1.0 + rs))


def calculate_adx(df: pd.DataFrame, window: int = 14) -> tuple[pd.Series, pd.Series, pd.Series]:
    """Calculate ADX, +DI, and -DI (matching BullRadar calculate_adx)."""
    high = df["high"]
    low = df["low"]
    close = df["close"]

    up_move = high.diff()
    down_move = -low.diff()

    plus_dm = np.where((up_move > down_move) & (up_move > 0), up_move, 0.0)
    minus_dm = np.where((down_move > up_move) & (down_move > 0), down_move, 0.0)

    tr1 = high - low
    tr2 = (high - close.shift(1)).abs()
    tr3 = (low - close.shift(1)).abs()
    tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)

    atr = tr.ewm(alpha=1.0 / window, min_periods=window, adjust=False).mean()
    plus_di = 100.0 * (
        pd.Series(plus_dm, index=df.index)
        .ewm(alpha=1.0 / window, min_periods=window, adjust=False)
        .mean()
        / atr.replace(0, np.nan)
    )
    minus_di = 100.0 * (
        pd.Series(minus_dm, index=df.index)
        .ewm(alpha=1.0 / window, min_periods=window, adjust=False)
        .mean()
        / atr.replace(0, np.nan)
    )

    dx = 100.0 * ((plus_di - minus_di).abs() / (plus_di + minus_di).replace(0, np.nan))
    adx = dx.ewm(alpha=1.0 / window, min_periods=window, adjust=False).mean()
    return adx, plus_di, minus_di


def _compute_single_stock_daily(g: pd.DataFrame) -> pd.DataFrame:
    """Compute all daily technical indicators chronologically for one symbol."""
    g = g.sort_values("trade_date").copy()
    close = g["close"]
    high = g["high"]
    low = g["low"]
    open_ = g["open"]
    volume = g["volume"].astype(float)

    # --- TREND ---
    g["ema20"] = close.ewm(span=20, adjust=False).mean()
    g["ema50"] = close.ewm(span=50, adjust=False).mean()
    g["ema100"] = close.ewm(span=100, adjust=False).mean()
    g["ema200"] = close.ewm(span=200, adjust=False).mean()

    g["sma20"] = close.rolling(20, min_periods=20).mean()
    g["sma50"] = close.rolling(50, min_periods=50).mean()
    g["sma200"] = close.rolling(200, min_periods=200).mean()

    g["sma20_slope"] = (g["ema20"] - g["ema20"].shift(5)) / g["ema20"].shift(5).replace(0, np.nan) * 100.0
    g["sma50_slope"] = (g["sma50"] - g["sma50"].shift(5)) / g["sma50"].shift(5).replace(0, np.nan) * 100.0

    g["price_vs_ema20_pct"] = (close - g["ema20"]) / g["ema20"].replace(0, np.nan) * 100.0
    g["price_vs_sma50_pct"] = (close - g["sma50"]) / g["sma50"].replace(0, np.nan) * 100.0
    g["price_vs_sma200_pct"] = (close - g["sma200"]) / g["sma200"].replace(0, np.nan) * 100.0

    adx, pdi, mdi = calculate_adx(g, window=14)
    g["adx14"] = adx
    g["plus_di14"] = pdi
    g["minus_di14"] = mdi

    # --- MOMENTUM ---
    g["rsi14"] = rsi_wilder(close, window=14)
    g["roc10"] = (close - close.shift(10)) / close.shift(10).replace(0, np.nan) * 100.0
    g["roc20"] = (close - close.shift(20)) / close.shift(20).replace(0, np.nan) * 100.0
    g["momentum_10"] = close - close.shift(10)

    ema12 = close.ewm(span=12, adjust=False).mean()
    ema26 = close.ewm(span=26, adjust=False).mean()
    g["macd"] = ema12 - ema26
    g["macd_signal"] = g["macd"].ewm(span=9, adjust=False).mean()
    g["macd_hist"] = g["macd"] - g["macd_signal"]

    low14 = low.rolling(14, min_periods=14).min()
    high14 = high.rolling(14, min_periods=14).max()
    g["stoch_k"] = (close - low14) / (high14 - low14).replace(0, np.nan) * 100.0
    g["stoch_d"] = g["stoch_k"].rolling(3, min_periods=3).mean()

    # --- VOLATILITY ---
    tr1 = high - low
    tr2 = (high - close.shift(1)).abs()
    tr3 = (low - close.shift(1)).abs()
    tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
    g["atr14"] = tr.ewm(alpha=1.0 / 14.0, min_periods=14, adjust=False).mean()
    g["atr_pct"] = g["atr14"] / close.replace(0, np.nan) * 100.0

    bb_mid = g["sma20"]
    bb_std = close.rolling(20, min_periods=20).std()
    g["bb_middle"] = bb_mid
    g["bb_upper"] = bb_mid + 2.0 * bb_std
    g["bb_lower"] = bb_mid - 2.0 * bb_std
    g["bb_width"] = (g["bb_upper"] - g["bb_lower"]) / bb_mid.replace(0, np.nan) * 100.0
    g["bb_position"] = (close - g["bb_lower"]) / (g["bb_upper"] - g["bb_lower"]).replace(0, np.nan)

    g["daily_return"] = close.pct_change()
    g["price_chg_pct"] = g["daily_return"] * 100.0
    g["hist_vol_20d"] = g["daily_return"].rolling(20, min_periods=20).std() * np.sqrt(252.0) * 100.0
    g["daily_range_pct"] = (high - low) / close.replace(0, np.nan) * 100.0

    # --- VOLUME ---
    g["vol_sma20"] = volume.rolling(20, min_periods=20).mean()
    g["rel_volume"] = volume / g["vol_sma20"].replace(0, np.nan)
    g["vol_change_1d"] = volume.pct_change() * 100.0

    obv_dir = np.sign(close.diff()).fillna(0.0)
    g["obv"] = (obv_dir * volume).cumsum()
    g["obv_sma20"] = g["obv"].rolling(20, min_periods=20).mean()

    # --- STRUCTURE (20D & 50D Highs/Lows) ---
    g["high_20d"] = high.rolling(20, min_periods=20).max()
    g["low_20d"] = low.rolling(20, min_periods=20).min()
    g["high_50d"] = high.rolling(50, min_periods=50).max()
    g["low_50d"] = low.rolling(50, min_periods=50).min()

    g["dist_high_20d"] = (close - g["high_20d"]) / g["high_20d"].replace(0, np.nan) * 100.0
    g["dist_low_20d"] = (close - g["low_20d"]) / g["low_20d"].replace(0, np.nan) * 100.0
    g["dist_high_50d"] = (close - g["high_50d"]) / g["high_50d"].replace(0, np.nan) * 100.0
    g["dist_low_50d"] = (close - g["low_50d"]) / g["low_50d"].replace(0, np.nan) * 100.0

    # --- HEIKEN ASHI & CANDLESTICK PATTERNS ---
    ha_close_arr = ((open_ + high + low + close) / 4.0).values
    ha_open_arr = np.zeros(len(g))
    if len(g) > 0:
        ha_open_arr[0] = (open_.iloc[0] + close.iloc[0]) / 2.0
        for i in range(1, len(g)):
            ha_open_arr[i] = (ha_open_arr[i - 1] + ha_close_arr[i - 1]) / 2.0

    g["ha_open"] = ha_open_arr
    g["ha_close"] = ha_close_arr
    g["ha_high"] = np.maximum(high.values, np.maximum(ha_open_arr, ha_close_arr))
    g["ha_low"] = np.minimum(low.values, np.minimum(ha_open_arr, ha_close_arr))
    g["ha_color"] = np.where(g["ha_close"] >= g["ha_open"], "GREEN", "RED")
    g["ha_green_2d"] = np.where((g["ha_color"] == "GREEN") & (g["ha_color"].shift(1) == "GREEN"), 1, 0)

    return g


def compute_daily_indicators(df: pd.DataFrame) -> pd.DataFrame:
    """Reconstruct complete historical daily indicators + BullRadar strategic_score."""
    if df.empty:
        return df.copy()

    work = df.copy()
    work["trade_date"] = pd.to_datetime(work["trade_date"])
    work = work.drop_duplicates(subset=["symbol", "trade_date"], keep="last")

    chunks = []
    for _, grp in work.groupby("symbol", sort=False):
        if len(grp) < 5:
            continue
        chunks.append(_compute_single_stock_daily(grp))

    if not chunks:
        return pd.DataFrame()

    full = pd.concat(chunks, ignore_index=True)

    # Sector daily return (point-in-time cross-sectional mean)
    if "sector" not in full.columns:
        full["sector"] = "GENERAL"
    sec_perf = (
        full.groupby(["sector", "trade_date"])["price_chg_pct"]
        .mean()
        .reset_index()
        .rename(columns={"price_chg_pct": "sector_daily_return"})
        .sort_values(["sector", "trade_date"])
    )
    sec_perf["sector_trend"] = sec_perf.groupby("sector")["sector_daily_return"].transform(
        lambda x: x.rolling(5, min_periods=1).mean()
    )
    full = full.merge(sec_perf, on=["sector", "trade_date"], how="left")

    # BullRadar Strategic Score (0 - 100) matching daily_indicator_engine.py
    t1 = np.where(full["sma20_slope"] > 0.5, 8, np.where(full["sma20_slope"] > 0, 5, 0))
    t2 = np.where(full["sma50_slope"] > 0, 7, 0)
    adx_bull = full["plus_di14"] > full["minus_di14"]
    t3 = np.where(adx_bull & (full["adx14"] >= 25), 10, np.where(adx_bull & (full["adx14"] >= 20), 6, 0))
    trend_score = t1 + t2 + t3

    rsi_v = full["rsi14"].fillna(50.0)
    m1 = np.where(
        (rsi_v >= 60) & (rsi_v <= 72),
        15,
        np.where(((rsi_v >= 50) & (rsi_v < 60)) | ((rsi_v > 72) & (rsi_v <= 85)), 10, 0),
    )
    roc_v = full["roc10"].fillna(0.0)
    m2 = np.where(roc_v >= 10, 10, np.where(roc_v >= 3, 6, np.where(roc_v > 0, 3, 0)))
    momentum_score = m1 + m2

    dh20 = full["dist_high_20d"].fillna(-100.0)
    s1 = np.where(dh20 >= -2.0, 10, np.where(dh20 >= -5.0, 6, 0))
    dh50 = full["dist_high_50d"].fillna(-100.0)
    s2 = np.where(dh50 >= -3.0, 10, np.where(dh50 >= -8.0, 5, 0))
    structure_score = s1 + s2

    rv = full["rel_volume"].fillna(1.0)
    v1 = np.where(rv >= 1.5, 10, np.where(rv >= 1.2, 6, 0))
    bbp = full["bb_position"].fillna(0.5)
    bbw = full["bb_width"].fillna(20.0)
    v2 = np.where(bbp >= 0.8, 6, 0) + np.where(bbw <= 8.0, 4, 0)
    vol_score = v1 + v2

    sec_ret = full["sector_daily_return"].fillna(0.0)
    sec_score = np.where(sec_ret >= 1.5, 10, np.where(sec_ret >= 0.5, 6, np.where(sec_ret > 0, 3, 0)))

    full["strategic_score"] = (trend_score + momentum_score + structure_score + vol_score + sec_score).clip(0, 100).round(1)
    full["strategic_grade"] = np.where(
        full["strategic_score"] >= 85,
        "A+",
        np.where(
            full["strategic_score"] >= 70,
            "A",
            np.where(full["strategic_score"] >= 55, "B", np.where(full["strategic_score"] >= 40, "C", "D")),
        ),
    )

    return full


def compute_weekly_indicators_from_daily(daily_df: pd.DataFrame) -> pd.DataFrame:
    """Aggregate daily OHLCV into completed weekly candles and compute weekly indicators.

    Each weekly row carries `week_end` (the last trading day of that week),
    enabling strict point-in-time joins without look-ahead bias.
    """
    if daily_df.empty:
        return pd.DataFrame()

    df = daily_df[["symbol", "trade_date", "open", "high", "low", "close", "volume"]].copy()
    df["trade_date"] = pd.to_datetime(df["trade_date"])
    df = df.sort_values(["symbol", "trade_date"])
    df["week_start"] = df["trade_date"].dt.to_period("W-SUN").dt.start_time

    weekly = (
        df.groupby(["symbol", "week_start"], as_index=False)
        .agg(
            week_end=("trade_date", "max"),
            open=("open", "first"),
            high=("high", "max"),
            low=("low", "min"),
            close=("close", "last"),
            volume=("volume", "sum"),
        )
        .sort_values(["symbol", "week_start"])
        .reset_index(drop=True)
    )

    def _calc_weekly_group(g: pd.DataFrame) -> pd.DataFrame:
        g = g.sort_values("week_start").copy()
        c = g["close"]
        h = g["high"]
        l = g["low"]
        v = g["volume"].astype(float)

        sma10 = c.rolling(10, min_periods=10).mean()
        sma40 = c.rolling(40, min_periods=40).mean()
        g["w_sma10_slope"] = (sma10 - sma10.shift(1)) / sma10.shift(1).replace(0, np.nan) * 100.0
        g["w_sma40_slope"] = (sma40 - sma40.shift(1)) / sma40.shift(1).replace(0, np.nan) * 100.0

        adx, pdi, mdi = calculate_adx(g, window=14)
        g["w_adx14"] = adx
        g["w_plus_di14"] = pdi
        g["w_minus_di14"] = mdi
        g["w_rsi14"] = rsi_wilder(c, window=14)
        g["w_roc12"] = (c - c.shift(12)) / c.shift(12).replace(0, np.nan) * 100.0

        tr = pd.concat(
            [h - l, (h - c.shift(1)).abs(), (l - c.shift(1)).abs()], axis=1
        ).max(axis=1)
        w_atr = tr.ewm(alpha=1.0 / 14.0, min_periods=14, adjust=False).mean()
        g["w_atr_pct"] = w_atr / c.replace(0, np.nan) * 100.0

        bb_mid = c.rolling(20, min_periods=20).mean()
        bb_std = c.rolling(20, min_periods=20).std(ddof=0)
        bb_up = bb_mid + 2.0 * bb_std
        bb_lo = bb_mid - 2.0 * bb_std
        g["w_bb_width"] = (bb_up - bb_lo) / bb_mid.replace(0, np.nan) * 100.0
        g["w_bb_position"] = (c - bb_lo) / (bb_up - bb_lo).replace(0, np.nan)

        v_sma20 = v.rolling(20, min_periods=1).mean()
        g["w_rel_volume"] = v / v_sma20.replace(0, np.nan)

        h20 = h.rolling(20, min_periods=1).max()
        h50 = h.rolling(50, min_periods=1).max()
        g["w_dist_high_20w"] = (c - h20) / h20.replace(0, np.nan) * 100.0
        g["w_dist_high_50w"] = (c - h50) / h50.replace(0, np.nan) * 100.0
        return g

    chunks = [_calc_weekly_group(grp) for _, grp in weekly.groupby("symbol", sort=False)]
    return pd.concat(chunks, ignore_index=True) if chunks else pd.DataFrame()


def attach_completed_weekly_indicators(
    daily_ind_df: pd.DataFrame,
    weekly_ind_df: Optional[pd.DataFrame] = None,
) -> pd.DataFrame:
    """Attach strictly completed weekly indicators to daily rows (zero look-ahead bias).

    Uses `week_end < trade_date` (allow_exact_matches=False) so a week's candle
    is only visible starting on the next trading session after that week ends.
    """
    if daily_ind_df.empty:
        return daily_ind_df

    if weekly_ind_df is None:
        weekly_ind_df = compute_weekly_indicators_from_daily(daily_ind_df)
    if weekly_ind_df.empty:
        return daily_ind_df

    weekly_cols = [c for c in weekly_ind_df.columns if c.startswith("w_")]
    d = daily_ind_df.sort_values(["trade_date", "symbol"]).reset_index(drop=True)
    w = weekly_ind_df[["symbol", "week_end"] + weekly_cols].sort_values(["week_end", "symbol"]).reset_index(drop=True)

    merged = pd.merge_asof(
        d,
        w,
        left_on="trade_date",
        right_on="week_end",
        by="symbol",
        direction="backward",
        allow_exact_matches=False,
    )
    return merged.drop(columns=["week_end"], errors="ignore")
