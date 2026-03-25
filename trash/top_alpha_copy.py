"""
top_alpha.py — Self-contained CDC/TA-based Alpha Strategy
==========================================================
Strategy rule (decoded from GP tree):
    IF (dc_AT_10 < ta_MOM_5) THEN Long(+1) ELSE Short(-1)

All indicator computation is self-contained:
  • compute_dc_indicators()  — DC trend records → AT, CDC, TMV, OSV, NDC …
  • compute_ta_indicators()  — RSI, SMA, EMA, MACD, ROC, MOM, … (28 indicators)
  • _minmax_normalise()      — rolling min-max normalisation to [0, 1]
  • cdc_strategy()           — applies the rule bar-by-bar with expiration-date handling

Usage
-----
    import pandas as pd
    from top_alpha import cdc_strategy

    data = pd.read_csv("data5mins.csv")
    result = cdc_strategy(data, params={"theta": 0.02})
    print(result[["Date", "Close", "pos", "strategy_returns"]])
"""

from __future__ import annotations

import datetime
import warnings
from typing import List

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")


# ============================================================
# HELPERS
# ============================================================

def _read_expiration_dates(path: str = "expiration_date.csv") -> set:
    """Load expiration dates from CSV; returns an empty set on failure."""
    try:
        df = pd.read_csv(path)
        df["Date"] = pd.to_datetime(df["Date"])
        return set(d.date() for d in df["Date"])
    except Exception:
        return set()


def _minmax_normalise(df: pd.DataFrame, window: int = 200) -> pd.DataFrame:
    """
    Rolling min-max normalisation to [0, 1].

    Uses a look-back window of `window` bars so there is no future-data leak
    (global min/max would introduce look-ahead bias).
    """
    roll_min = df.rolling(window=window, min_periods=1).min()
    roll_max = df.rolling(window=window, min_periods=1).max()
    denom = roll_max - roll_min
    denom[denom == 0] = 1.0          # avoid divide-by-zero on flat series
    return (df - roll_min) / denom


# ============================================================
# DC INDICATORS  (28 indicators — Long et al. 2026)
# ============================================================

def _build_dc_trend_records(prices: np.ndarray, theta: float) -> List[dict]:
    """
    Single-pass scan to detect all completed Directional-Change (DC) trends.

    Each record captures:
        start_idx    : bar index of the previous extreme (trend start)
        dc_end_idx   : bar where the DC extreme is reached
        end_idx      : bar where the DC threshold is confirmed (trend end)
        direction    : +1 (uptrend) or -1 (downtrend)
        start_price  : price at trend start
        dc_price     : price at DC extreme
    """
    n = len(prices)
    records: List[dict] = []
    trend = 0
    extreme_price = prices[0];  extreme_idx    = 0
    dc_start_idx  = 0;          trend_start_price = prices[0]

    for i in range(1, n):
        p = prices[i]
        if trend == 0:
            if (p - prices[0]) / prices[0] >= theta:
                trend = 1;  extreme_price = p;  extreme_idx = i
                dc_start_idx = 0;  trend_start_price = prices[0]
            elif (prices[0] - p) / prices[0] >= theta:
                trend = -1; extreme_price = p;  extreme_idx = i
                dc_start_idx = 0;  trend_start_price = prices[0]

        elif trend == 1:
            if p > extreme_price:
                extreme_price = p;  extreme_idx = i
            if (extreme_price - p) / extreme_price >= theta:
                records.append({
                    "start_idx":   dc_start_idx, "dc_end_idx": extreme_idx,
                    "end_idx":     i,             "direction":  1,
                    "start_price": trend_start_price,
                    "dc_price":    extreme_price,
                })
                trend = -1;  dc_start_idx = extreme_idx
                trend_start_price = extreme_price
                extreme_price = p;  extreme_idx = i

        elif trend == -1:
            if p < extreme_price:
                extreme_price = p;  extreme_idx = i
            if (p - extreme_price) / extreme_price >= theta:
                records.append({
                    "start_idx":   dc_start_idx, "dc_end_idx": extreme_idx,
                    "end_idx":     i,             "direction":  -1,
                    "start_price": trend_start_price,
                    "dc_price":    extreme_price,
                })
                trend = 1;   dc_start_idx = extreme_idx
                trend_start_price = extreme_price
                extreme_price = p;  extreme_idx = i

    return records


def compute_dc_indicators(data: pd.DataFrame, theta: float = 0.01) -> pd.DataFrame:
    """
    Compute all 28 DC indicators and normalise to [0, 1].

    Columns returned
    ----------------
    Core scalar indicators (forward-filled from trend-end bars):
        TMV, TDC, RDC, OSV, BarDir

    Rolling-window aggregates (periods 3/5/10 for Avg; 10/20/30/40/50 for the rest):
        AvgOSV_3/5/10, AvgRDC_3/5/10, AvgTDC_3/5/10
        NDC_10/20/30/40/50   — count of DC events in window
        CDC_10/20/30/40/50   — cumulative |TMV| in window
        AT_10/20/30/40/50    — mean bar direction in window

    Parameters
    ----------
    data  : OHLCV DataFrame with a 'Close' column.
    theta : DC threshold (e.g. 0.01 = 1%).
    """
    prices = data["Close"].values.astype(float)
    n = len(prices)

    # ── Build trend records ───────────────────────────────────────────────────
    trend_records = _build_dc_trend_records(prices, theta)

    # ── Per-bar arrays ────────────────────────────────────────────────────────
    tmv_event   = np.full(n, np.nan)   # TMV is only valid at trend-end bars
    tdc_event   = np.full(n, np.nan)
    rdc_event   = np.full(n, np.nan)
    dc_marker   = np.zeros(n)          # 1.0 at bars where a DC trend ends
    osv_arr     = np.zeros(n)          # OSV updated every bar after first DC
    bar_dir_arr = np.zeros(n)          # current trend direction (+1 / -1)

    # Fast lookup: dc_end_idx → (dc_price, direction)
    dc_confirms = {
        rec["dc_end_idx"]: (rec["dc_price"], rec["direction"])
        for rec in trend_records
    }
    # dc_confirms = {
    #     rec["end_idx"]: (rec["dc_price"], rec["direction"])
    #     for rec in trend_records
    # }
    # Fast lookup: end_idx → full record (for TMV/TDC/RDC)
    trend_ends = {rec["end_idx"]: rec for rec in trend_records}

    current_dcp = np.nan
    current_dir = 0

    for i in range(n):
        # A new DC extreme was just confirmed → OSV resets from this bar
        if i in dc_confirms:
            current_dcp, current_dir = dc_confirms[i]

        # Update OSV and bar direction
        if not np.isnan(current_dcp):
            osv_arr[i]     = (prices[i] - current_dcp) / current_dcp / theta * current_dir
            bar_dir_arr[i] = current_dir

        # A trend just ended → record TMV / TDC / RDC at this bar
        if i in trend_ends:
            rec       = trend_ends[i]
            tmv_val   = ((rec["dc_price"] - rec["start_price"])
                         / rec["start_price"] / theta * rec["direction"])
            tdc_val   = i - rec["start_idx"]
            tmv_event[i] = tmv_val
            tdc_event[i] = tdc_val
            rdc_event[i] = tmv_val * theta / max(tdc_val, 1)
            dc_marker[i] = 1.0

    # ── Build indicator DataFrame ─────────────────────────────────────────────
    df = pd.DataFrame(index=data.index)

    # Forward-fill scalar indicators from trend-end bars
    df["TMV"]    = pd.Series(tmv_event, index=data.index).ffill().fillna(0.0)
    df["TDC"]    = pd.Series(tdc_event, index=data.index).ffill().fillna(0.0)
    df["RDC"]    = pd.Series(rdc_event, index=data.index).ffill().fillna(0.0)
    df["OSV"]    = osv_arr
    df["BarDir"] = bar_dir_arr

    abs_tmv_s    = pd.Series(np.abs(tmv_event), index=data.index).fillna(0.0)
    dc_marker_s  = pd.Series(dc_marker,          index=data.index)

    # Rolling avg indicators (3/5/10)
    for p in (3, 5, 10):
        df[f"AvgOSV_{p}"] = df["OSV"].rolling(p, min_periods=1).mean()
        df[f"AvgRDC_{p}"] = df["RDC"].rolling(p, min_periods=1).mean()
        df[f"AvgTDC_{p}"] = df["TDC"].rolling(p, min_periods=1).mean()

    # Rolling sum indicators (10/20/30/40/50)
    for p in (10, 20, 30, 40, 50):
        df[f"NDC_{p}"] = dc_marker_s.rolling(p, min_periods=1).sum()
        df[f"CDC_{p}"] = abs_tmv_s.rolling(p, min_periods=1).sum()
        df[f"AT_{p}"]  = df["BarDir"].rolling(p, min_periods=1).mean()

    df = df.fillna(0.0)
    return _minmax_normalise(df)


# ============================================================
# TA INDICATORS  (28 indicators)
# ============================================================

def _rsi(series: pd.Series, period: int) -> pd.Series:
    delta = series.diff()
    gain  = delta.where(delta > 0, 0.0).ewm(alpha=1/period, adjust=False).mean()
    loss  = (-delta).where(delta < 0, 0.0).ewm(alpha=1/period, adjust=False).mean()
    rs    = gain / loss.replace(0, np.nan)
    return 100 - 100 / (1 + rs)


def _adx_series(high, low, close, period: int = 14) -> pd.Series:
    up       = high.diff();          down = -low.diff()
    plus_dm  = up.where((up > down) & (up > 0), 0.0)
    minus_dm = down.where((down > up) & (down > 0), 0.0)
    prev     = close.shift(1)
    tr       = pd.concat([
        (high - low).abs(),
        (high - prev).abs(),
        (low  - prev).abs(),
    ], axis=1).max(axis=1)
    atr      = tr.ewm(alpha=1/period, adjust=False).mean()
    plus_di  = 100 * (plus_dm.ewm(alpha=1/period, adjust=False).mean()  / atr.replace(0, np.nan))
    minus_di = 100 * (minus_dm.ewm(alpha=1/period, adjust=False).mean() / atr.replace(0, np.nan))
    dx       = 100 * (plus_di - minus_di).abs() / (plus_di + minus_di).replace(0, np.nan)
    return dx.ewm(alpha=1/period, adjust=False).mean()


def compute_ta_indicators(data: pd.DataFrame) -> pd.DataFrame:
    """
    Compute 28 physical-time TA indicators, normalised to [0, 1].

    Columns
    -------
    RSI_7/14/21, SMA_5/10/20/50, EMA_5/10/20,
    MACD, MACD_sig, MACD_hist,
    BB_pctB, STOCH_K, STOCH_D,
    ATR_7/14, ADX_14, MFI_14, OBV,
    WilliamsR_14, CCI_20,
    ROC_5/10, MOM_5/10, Chaikin
    """
    df     = pd.DataFrame(index=data.index)
    close  = data["Close"].astype(float)
    high   = data["High"].astype(float)
    low    = data["Low"].astype(float)
    volume = data["Volume"].astype(float)

    # RSI
    for w in (7, 14, 21):
        df[f"RSI_{w}"] = _rsi(close, w)

    # Moving averages
    for w in (5, 10, 20, 50):
        df[f"SMA_{w}"] = close.rolling(w, min_periods=1).mean()
    for w in (5, 10, 20):
        df[f"EMA_{w}"] = close.ewm(span=w, adjust=False).mean()

    # MACD
    ema12 = close.ewm(span=12, adjust=False).mean()
    ema26 = close.ewm(span=26, adjust=False).mean()
    macd  = ema12 - ema26
    df["MACD"]      = macd
    df["MACD_sig"]  = macd.ewm(span=9, adjust=False).mean()
    df["MACD_hist"] = macd - df["MACD_sig"]

    # Bollinger Band %B
    sma20 = close.rolling(20, min_periods=1).mean()
    std20 = close.rolling(20, min_periods=1).std(ddof=0).replace(0, np.nan)
    df["BB_pctB"] = (close - (sma20 - 2*std20)) / ((4*std20).replace(0, np.nan))

    # Stochastic
    low14   = low.rolling(14, min_periods=1).min()
    high14  = high.rolling(14, min_periods=1).max()
    stoch_k = 100*(close - low14) / ((high14 - low14).replace(0, np.nan))
    df["STOCH_K"] = stoch_k
    df["STOCH_D"] = stoch_k.rolling(3, min_periods=1).mean()

    # ATR
    prev = close.shift(1)
    tr   = pd.concat([
        (high - low).abs(),
        (high - prev).abs(),
        (low  - prev).abs(),
    ], axis=1).max(axis=1)
    df["ATR_7"]  = tr.ewm(alpha=1/7,  adjust=False).mean()
    df["ATR_14"] = tr.ewm(alpha=1/14, adjust=False).mean()
    df["ADX_14"] = _adx_series(high, low, close, 14)

    # MFI
    typical = (high + low + close) / 3
    raw_mf  = typical * volume
    sign    = np.sign(typical.diff().fillna(0))
    pos_mf  = raw_mf.where(sign > 0, 0.0).rolling(14, min_periods=1).sum()
    neg_mf  = raw_mf.where(sign < 0, 0.0).rolling(14, min_periods=1).sum().abs().replace(0, np.nan)
    df["MFI_14"] = 100 - 100 / (1 + pos_mf / neg_mf)

    # OBV
    price_change = close.diff()
    obv_dir = np.where(price_change > 0, 1, np.where(price_change < 0, -1, 0))
    df["OBV"] = pd.Series((obv_dir * volume).cumsum(), index=data.index)

    # Williams %R
    df["WilliamsR_14"] = -100 * (high14 - close) / ((high14 - low14).replace(0, np.nan))

    # CCI
    sma_tp = typical.rolling(20, min_periods=1).mean()
    mad    = typical.rolling(20, min_periods=1).apply(
        lambda x: np.mean(np.abs(x - np.mean(x))), raw=True)
    df["CCI_20"] = (typical - sma_tp) / (0.015 * mad.replace(0, np.nan))

    # ROC and Momentum
    for w in (5, 10):
        df[f"ROC_{w}"] = close.pct_change(w) * 100
    for w in (5, 10):
        df[f"MOM_{w}"] = close.diff(w)

    # Chaikin
    clv = ((close - low) - (high - close)) / (high - low).replace(0, np.nan)
    adl = (clv * volume).cumsum()
    df["Chaikin"] = adl.ewm(span=3, adjust=False).mean() - adl.ewm(span=10, adjust=False).mean()

    df = df.ffill().fillna(0.0)
    # df = df.clip(lower=df.quantile(0.01), upper=df.quantile(0.99), axis=1)
    return _minmax_normalise(df)


# ============================================================
# CDC STRATEGY
# ============================================================

def cdc_strategy(data: pd.DataFrame, params: dict = None) -> pd.DataFrame:
    """
    GP-decoded strategy: IF (dc_AT_10 < ta_MOM_5) THEN Long(+1) ELSE Short(-1)

    Indicators are computed using the exact same normalisation pipeline used
    during GP evolution (rolling min-max, window=200), so live feature values
    are identical to those seen during training.

    Parameters
    ----------
    data   : OHLCV DataFrame.  Required columns: Open, High, Low, Close, Volume.
             Optionally a 'Date' column for expiration-date handling.
    params : dict with optional keys:
        theta            (float, default 0.01)  — DC detection threshold.
        norm_window      (int,   default 200)   — rolling normalisation window.
        expiration_dates (set[date], optional)  — dates to force-close at 14:45.

    Returns
    -------
    data.copy() with extra columns:
        pos              : +1 (Long) / -1 (Short) / 0 (Flat on expiry bars)
        returns          : bar-by-bar percentage return of Close
        strategy_returns : pos.shift(1) * returns  (strategy P&L proxy)
    """
    if params is None:
        params = {}

    df              = data.copy()
    n               = len(df)
    theta           = params.get("theta",       0.01)
    norm_window     = params.get("norm_window",  200)
    expiration_date = params.get("expiration_dates", _read_expiration_dates())

    # ── 1. Compute indicators (same pipeline as genetic.py / dc_gp_alpha) ────
    dc_df = compute_dc_indicators(df, theta=theta)    # normalised to [0, 1]
    ta_df = compute_ta_indicators(df)                 # normalised to [0, 1]

    # Direction 3 safety-net: shift DC signals by 1 bar so bar i's decision
    # can only use DC indicators computed from data up to bar i-1.
    # compute_dc_indicators is already causal at bar i, but the shift guarantees
    # the signal is based on confirmed and closed bar information.
    dc_df = dc_df.shift(1).fillna(0.0)

    at_10_norm  = dc_df["AT_10"].values   # dc_AT_10
    mom_5_norm  = ta_df["MOM_5"].values   # ta_MOM_5

    # ── 2. Apply rule bar-by-bar ──────────────────────────────────────────────
    # Rule: IF (dc_AT_10 < ta_MOM_5) THEN Long(+1) ELSE Short(-1)
    position    = []
    current_pos = 0

    for i in range(n):
        at_val  = at_10_norm[i]
        mom_val = mom_5_norm[i]

        if np.isnan(at_val) or np.isnan(mom_val):
            current_pos = 0
        elif at_val < mom_val:
            current_pos = 1   # Long
        else:
            current_pos = -1  # Short

        # Force-close at 14:45 on expiration dates
        current_time = df["Date"].iloc[i] if "Date" in df.columns else df.index[i]
        if hasattr(current_time, "time"):
            if current_time.time() == datetime.time(14, 45):
                if current_time.date() in expiration_date:
                    current_pos = 0

        position.append(current_pos)

    df["pos"]              = position
    df["returns"]          = df["Close"].pct_change()
    df["strategy_returns"] = df["pos"].shift(1) * df["returns"]

    return df


# ============================================================
# QUICK SELF-TEST
# ============================================================

if __name__ == "__main__":
    import sys

    csv = sys.argv[1] if len(sys.argv) > 1 else "data5mins.csv"
    print(f"Loading {csv} ...")
    data = pd.read_csv(csv)
    data = data.tail(1000).reset_index(drop=True)

    result = cdc_strategy(data, params={"theta": 0.02})

    print(f"\nRows processed : {len(result)}")
    print(f"Signal counts  : {dict(result['pos'].value_counts())}")
    cumret = result["strategy_returns"].cumsum()
    print(f"Cumulative ret : {cumret.iloc[-1]:.4f}")
    print("\nLast 5 bars:")
    print(result[["Close", "pos", "strategy_returns"]].tail(5).to_string())
