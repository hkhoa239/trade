import numpy as np
import pandas as pd
import datetime
from math import log, sqrt, exp
from scipy.stats import norm
from scipy.optimize import brentq


# -------------------------
# Helpers
# -------------------------
def bs_price(S: float, K: float, T: float, r: float, sigma: float, option_type: str) -> float:
    """European Black–Scholes price."""
    if T <= 0:
        if option_type.upper() == "C":
            return max(S - K, 0.0)
        return max(K - S, 0.0)

    if sigma <= 0:
        sigma = 1e-12

    d1 = (log(S / K) + (r + 0.5 * sigma * sigma) * T) / (sigma * sqrt(T))
    d2 = d1 - sigma * sqrt(T)

    if option_type.upper() == "C":
        return S * norm.cdf(d1) - K * exp(-r * T) * norm.cdf(d2)
    else:
        return K * exp(-r * T) * norm.cdf(-d2) - S * norm.cdf(-d1)


def bs_delta(S: float, K: float, T: float, r: float, sigma: float, option_type: str) -> float:
    """European Black–Scholes delta."""
    if T <= 0:
        if option_type.upper() == "C":
            return 1.0 if S > K else 0.0
        return -1.0 if S < K else 0.0

    if sigma <= 0:
        sigma = 1e-12

    d1 = (log(S / K) + (r + 0.5 * sigma * sigma) * T) / (sigma * sqrt(T))
    if option_type.upper() == "C":
        return norm.cdf(d1)
    else:
        return norm.cdf(d1) - 1.0


def implied_vol_single_option(
    market_price: float,
    S: float,
    K: float,
    T: float,
    r: float,
    option_type: str,
    vol_lo: float = 1e-6,
    vol_hi: float = 5.0,
) -> float:
    """Implied vol for ONE option from its market price."""
    if market_price <= 0 or S <= 0 or K <= 0 or T <= 0:
        return np.nan

    def f(sig):
        return bs_price(S, K, T, r, sig, option_type) - market_price

    try:
        return brentq(f, vol_lo, vol_hi, maxiter=200)
    except Exception:
        return np.nan


def ewma_realized_vol(logret: pd.Series, span: int = 30, ann_factor: float = 252.0) -> pd.Series:
    """EWMA volatility estimate."""
    var = logret.ewm(span=span, adjust=False).var(bias=False)
    return np.sqrt(var * ann_factor)


def _yearfrac_from_days(days: float) -> float:
    return max(days, 0.0) / 365.0


# -------------------------
# Strategy (same format as your example)
# -------------------------
def black_scholes_vol_arb_strategy(data: pd.DataFrame, params=None):
    """
    Delta-hedged straddle volatility strategy (Black–Scholes motivated).

    Expected input columns:
      - 'Date' : datetime
      - 'Close': underlying price
      - 'K'    : option strike (ATM or chosen strike per bar)
      - 'DTE'  : days-to-expiry at that bar (float/int)
      - 'CallMid' : call mid price
      - 'PutMid'  : put mid price

    Output:
      - adds columns: RV, IV, iv_minus_rv, pos (straddle direction), stock_hedge (delta hedge)
        pos convention:
          +1  = long straddle (buy vol)
          -1  = short straddle (sell vol)
           0  = flat
    """
    if params is None:
        params = {}

    expiration_date = read_expiration_date()

    # params
    price_col = params.get("price_col", "Close")
    r = float(params.get("r", 0.03))
    vol_span = int(params.get("vol_span", 30))
    ann_factor = float(params.get("ann_factor", 252.0))     # adjust if intraday (e.g., ~252*78 for 5m US)
    signal_th = float(params.get("signal_th", 0.03))         # 3 vol points
    exit_th = float(params.get("exit_th", 0.01))             # flatten when mispricing shrinks
    min_dte = float(params.get("min_dte", 7))
    max_dte = float(params.get("max_dte", 45))
    eod_flat_time = params.get("eod_flat_time", datetime.time(14, 45))
    eod_short_flat_time = params.get("eod_short_flat_time", datetime.time(14, 25))

    # copy
    df = data.copy()

    # realized vol estimate
    y = df[price_col].astype(float)
    df["logret"] = np.log(y).diff()
    df["RV"] = ewma_realized_vol(df["logret"], span=vol_span, ann_factor=ann_factor)

    # implied vol from straddle premium: IV_call and IV_put then avg (more stable)
    n = len(df)
    iv = np.full(n, np.nan, dtype=float)
    iv_call = np.full(n, np.nan, dtype=float)
    iv_put = np.full(n, np.nan, dtype=float)

    for i in range(n):
        S = float(df[price_col].values[i])

        # required option fields
        if any(col not in df.columns for col in ["K", "DTE", "CallMid", "PutMid"]):
            break

        K = df["K"].values[i]
        dte = df["DTE"].values[i]
        call_mid = df["CallMid"].values[i]
        put_mid = df["PutMid"].values[i]

        if pd.isna(K) or pd.isna(dte) or pd.isna(call_mid) or pd.isna(put_mid):
            continue

        if dte < min_dte or dte > max_dte:
            continue

        T = _yearfrac_from_days(float(dte))
        if T <= 0:
            continue

        ivc = implied_vol_single_option(float(call_mid), S, float(K), T, r, "C")
        ivp = implied_vol_single_option(float(put_mid),  S, float(K), T, r, "P")
        iv_call[i] = ivc
        iv_put[i] = ivp

        # average if both valid; else take whichever exists
        if pd.notna(ivc) and pd.notna(ivp):
            iv[i] = 0.5 * (ivc + ivp)
        elif pd.notna(ivc):
            iv[i] = ivc
        elif pd.notna(ivp):
            iv[i] = ivp

    df["IV_call"] = iv_call
    df["IV_put"] = iv_put
    df["IV"] = iv
    df["iv_minus_rv"] = df["IV"] - df["RV"]

    # trading loop (like your style)
    pos = 0               # +1 long straddle, -1 short straddle, 0 flat
    stock_hedge = 0.0     # shares to hold for delta hedge (target)
    position = []
    hedge_series = []

    for i in range(n):
        S = float(df[price_col].values[i])
        rv_i = df["RV"].values[i]
        iv_i = df["IV"].values[i]
        diff = df["iv_minus_rv"].values[i]

        K = df["K"].values[i] if "K" in df.columns else np.nan
        dte = df["DTE"].values[i] if "DTE" in df.columns else np.nan
        T = _yearfrac_from_days(float(dte)) if pd.notna(dte) else np.nan

        # ---------- ENTRY / EXIT ----------
        if pos == 0:
            if pd.notna(diff) and pd.notna(T) and T > 0:
                if diff > signal_th:
                    # IV rich -> short vol
                    pos = -1
                elif diff < -signal_th:
                    # IV cheap -> long vol
                    pos = 1

        else:
            # exit when mispricing mean-reverts / shrinks
            if pd.notna(diff) and abs(diff) <= exit_th:
                pos = 0

        # ---------- DELTA HEDGE ----------
        if pos != 0 and pd.notna(K) and pd.notna(T) and T > 0 and pd.notna(iv_i):
            sigma = float(iv_i)

            # straddle delta = call_delta + put_delta
            dC = bs_delta(S, float(K), float(T), r, sigma, "C")
            dP = bs_delta(S, float(K), float(T), r, sigma, "P")
            straddle_delta = dC + dP

            # If holding 1 straddle, portfolio option delta = pos * straddle_delta
            # To hedge: stock position = - option_delta
            stock_hedge = -(pos * straddle_delta)
        else:
            stock_hedge = 0.0

        # ---------- END-OF-DAY / EXPIRY RULES (match your style) ----------
        if "Date" in df.columns:
            t = df["Date"].iloc[i].time()
            d = df["Date"].iloc[i].date()

            # optional: flatten shorts earlier (risk control similar to your example)
            if t == eod_short_flat_time and pos == -1:
                pos = 0
                stock_hedge = 0.0

            # expiry close-out (same pattern you used)
            if t == eod_flat_time and pos != 0:
                if d in expiration_date:
                    pos = 0
                    stock_hedge = 0.0

        position.append(pos)
        hedge_series.append(stock_hedge)

    df["pos"] = position
    df["stock_hedge"] = hedge_series
    return df