import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.signal import butter,lfilter 
import datetime
import time
from ta.volume import MFIIndicator
from ta.momentum import RSIIndicator
from ta.trend import SMAIndicator, ADXIndicator, EMAIndicator
from regime import add_features as _regime_add_features
from F4 import BacktestInformation, Sharp
import importlib
import genetic as _genetic
importlib.reload(_genetic)
from genetic import compute_dc_indicators, compute_ta_indicators

def read_expiration_date(path='data/expiration_date.csv'):
    df = pd.read_csv(path) 
    df['Date'] = pd.to_datetime(df['Date'])
    expiration_date = set(map(lambda x: x.date(), df['Date']))
    return expiration_date


def lowpass_filter(signal, ratio):
    b, a = butter(1, ratio, btype='low', analog=False)
    filtered_signal = lfilter(b, a, signal)
    return filtered_signal

def mean_reversion_strategy(data, params=None):
    if params is None:
        params = {}
        
    expiration_date = read_expiration_date()
    
    df = data.copy()
    price_col = params.get('price_col', 'Close')
    use_log = params.get('use_log', True)
    min_lookback = int(params.get('min_lookback', 10))
    max_lookback = int(params.get('max_lookback', 252))
    entry_z = float(params.get('entry_z', 1.0))
    exit_z = float(params.get('exit_z', 0.2))
    # use_hysteresis = bool(params.get('use_hysteresis', True))
    
    enable_atr_filter = bool(params.get('enable_atr_filter', False))
    atr_period = int(params.get('atr_period', 14))
    atr_z_window = int(params.get('atr_z_window', 200))
    atr_z_max = float(params.get('atr_z_max', 2.5))
    
    enable_adx_filter = bool(params.get('enable_adx_filter', False))
    adx_period = int(params.get('adx_period', 14))
    adx_max = float(params.get('adx_max', 25.0))
    
    y = df[price_col].astype(float)
    if use_log:
        y = np.log(y.replace(0, np.nan)).ffill()
        
    ylag = y.shift(1)
    delta = y - ylag
    
    valid = ylag.notna() & delta.notna()
    x = ylag[valid].values
    dy = delta[valid].values
    
    lam = np.nan
    if len(x) >= 20:
        # OLS with intercept: dy = lam * x = c
        X = np.column_stack([x, np.ones_like(x)])
        beta, *_ = np.linalg.lstsq(X, dy, rcond=None)
        lam = float(beta[0])
        
    # --- Half-life & lookback ---
    if np.isfinite(lam) and lam < 0:
        halflife = float(-np.log(2) / lam)
        lookback = int(np.clip(round(halflife), min_lookback, max_lookback))
    else:
        # if not mean-reverting (lam>=0 or nan), fall back
        halflife = np.nan
        lookback = int(params.get("fallback_lookback", 20))

    # --- Z-score using lookback ---
    ma = y.rolling(window=lookback, min_periods=lookback).mean()
    sd = y.rolling(window=lookback, min_periods=lookback).std(ddof=0)
    z = (y - ma) / sd

    df["lambda"] = lam
    df["halflife"] = halflife
    df["lookback"] = lookback
    df["zscore"] = z

    # --- Discrete position {-1,0,1} ---
    pos = pd.Series(0, index=df.index, dtype=int)

    trade_ok = pd.Series(True, index=df.index)
    
    if enable_atr_filter:
        req = {"High", "Low", "Close"}
        atr = _atr(df, period=atr_period)
        atr_z = (atr - atr.rolling(atr_z_window, min_periods=max(30, atr_z_window//5)).mean()) / \
                (atr.rolling(atr_z_window, min_periods=max(30, atr_z_window//5)).std(ddof=0))
        df["ATR"] = atr
        df["ATR_z"] = atr_z
        trade_ok &= (atr_z.abs() <= atr_z_max) | atr_z.isna()
    if enable_adx_filter:
        req = {"High", "Low", "Close"}
        adx = _adx(df, period=adx_period)
        df["ADX"] = adx
        trade_ok &= (adx <= adx_max) | adx.isna()
        
    df["trade_ok"] = trade_ok



    # hysteresis: enter at entry_z, exit only when |z| < exit_z
    current = 0
    entry_price = np.nan
    entry_i = -1
    cooldown = 0
    
    for i in range(len(df)):
        zi = z.iat[i]
        trade_ok_i = trade_ok.iat[i]
        price_i = df[price_col].iat[i]
        atr_i = df['ATR']
        delta_i = delta.iat[i] if i < len(delta) else np.nan
        
        # if cooldown > 0:
        #     pos.iat[i] = 0
        #     cooldown -= 1
        #     current = 0
        #     entry_price = np.nan
        #     entry_i = -1
        #     continue
            
        # if not(np.isfinite(zi) or not trade_ok_i):
        #     pos.iat[i] = 0
        #     current = 0
        #     entry_price = np.nan
        #     entry_i = -1
        #     continue
        
        if not np.isfinite(zi) or not trade_ok_i:
            pos.iat[i] = 0
            current = 0
            continue

        if current == 0:
            if zi <= -entry_z and trade_ok_i:
                current = -1
            elif zi >= entry_z and trade_ok_i:
                current = 1
        else:
            # exit when reverted close to mean
            if abs(zi) <= exit_z:
                current = 0
                
        if data['Date'].iloc[i].time() == datetime.time(14, 25):
            #thoát short cuối ngày(CÓ THỂ HOẶC KHÔNG)
            if current == - 1:
                current = 0
        
        if data['Date'].iloc[i].time() == datetime.time(14, 45):
            if len(pos) > 0:
                if data['Date'].iloc[i].date() in expiration_date:
                    current = 0

        pos.iat[i] = current

    df["pos"] = pos

    return df 


# ----------------------------
# Utilities (optional filters)
# ----------------------------
def _atr(df: pd.DataFrame, period: int = 14) -> pd.Series:
    """ATR (Wilder/RMA). Requires High, Low, Close."""
    high = df["High"].astype(float)
    low = df["Low"].astype(float)
    close = df["Close"].astype(float)
    prev_close = close.shift(1)
    tr = pd.concat([(high - low).abs(),
                    (high - prev_close).abs(),
                    (low - prev_close).abs()], axis=1).max(axis=1)
    return tr.ewm(alpha=1/period, adjust=False).mean()

def _rsi(df: pd.DataFrame, period: int = 14) -> pd.Series:
    """RSI (Wilder/RMA). Requires Close."""
    close = df["Close"].astype(float)
    delta = close.diff()
    gain = delta.clip(lower=0.0)
    loss = (-delta).clip(lower=0.0)
    avg_gain = gain.ewm(alpha=1 / period, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1 / period, adjust=False).mean()
    rs = avg_gain / avg_loss.replace(0, np.nan)
    return 100 - (100 / (1 + rs))

def _adx(df: pd.DataFrame, period: int = 14) -> pd.Series:
    """ADX (Wilder). Requires High, Low, Close."""
    high = df["High"].astype(float)
    low = df["Low"].astype(float)
    close = df["Close"].astype(float)

    up = high.diff()
    down = -low.diff()

    plus_dm = up.where((up > down) & (up > 0), 0.0)
    minus_dm = down.where((down > up) & (down > 0), 0.0)

    prev_close = close.shift(1)
    tr = pd.concat([(high - low).abs(),
                    (high - prev_close).abs(),
                    (low - prev_close).abs()], axis=1).max(axis=1)

    atr = tr.ewm(alpha=1/period, adjust=False).mean()
    plus_di = 100 * (plus_dm.ewm(alpha=1/period, adjust=False).mean() / atr.replace(0, np.nan))
    minus_di = 100 * (minus_dm.ewm(alpha=1/period, adjust=False).mean() / atr.replace(0, np.nan))

    dx = (100 * (plus_di - minus_di).abs() / (plus_di + minus_di).replace(0, np.nan))
    adx = dx.ewm(alpha=1/period, adjust=False).mean()
    return adx

def _ols_lambda_halflife(series: pd.Series, min_points: int = 50):
    """
    Estimate lambda from Δs_t = λ s_{t-1} + c (OLS), return (lambda, halflife).
    """
    s = series.astype(float)
    slag = s.shift(1)
    ds = s - slag
    valid = slag.notna() & ds.notna()
    if valid.sum() < min_points:
        return np.nan, np.nan
    X = np.column_stack([slag[valid].values, np.ones(valid.sum())])
    beta, *_ = np.linalg.lstsq(X, ds[valid].values, rcond=None)
    lam = float(beta[0])
    if np.isfinite(lam) and lam < 0:
        hl = float(-np.log(2) / lam)
    else:
        hl = np.nan
    return lam, hl

def _ema(series: pd.Series, span: int) -> pd.Series:
    return series.ewm(span=span, adjust=False).mean()

def _obv(df: pd.DataFrame, period: int = 20):
    price_change = df['Close'].diff()
    
    direction = np.where(price_change > 0, 1, np.where(price_change < 0, -1, 0))
    
    df['OBV'] = (direction * df['Volume']).cumsum()
    
    df['OBV_ma'] = df['OBV'].rolling(window=period).mean()
    
    return df

# def _cross_up(x: pd.Series, level: float) -> pd.Series:
#     return (x.shift(1) <= level) & (x > level)

# def _cross_down(x: pd.Series, level: float) -> pd.Series:
#     return (x.shift(1) >= level) & (x < level)

def _cross_up(x_prev, x_now, level: float) -> bool:
    return (x_prev <= level) and (x_now > level)

def _cross_down(x_prev, x_now, level: float) -> bool:
    return (x_prev >= level) and (x_now < level)

def _fisher_transform(df: pd.DataFrame, period: int = 10, use_filtered: bool = True) -> pd.Series:
    hl2 = (df["High"].astype(float) + df["Low"].astype(float)) / 2.0

    highest = hl2.rolling(period).max()
    lowest = hl2.rolling(period).min()

    v = 2 * ((hl2 - lowest) / (highest - lowest + 1e-12) - 0.5)
    v = v.clip(-0.999, 0.999)

    v_sm = v.ewm(span=5, adjust=False).mean()
    fisher = 0.5 * np.log((1 + v_sm) / (1 - v_sm))
    fisher = pd.Series(fisher, index=df.index).replace([np.inf, -np.inf], np.nan).ffill()
    return fisher


# ---------------------------------------------------------
# 1-SYMBOL Kalman Mean-Reversion (complete, practical)
# ---------------------------------------------------------
def kalman_mean_reversion(data: pd.DataFrame, params: dict | None = None) -> pd.DataFrame:
    """
    1-symbol mean reversion using Kalman filter (market-making model):
        y(t) = m(t) + eps(t)
        m(t) = m(t-1) + w(t-1)

    Signal:
        e(t) = y(t) - m_pred(t)
        Q(t) = Var(e(t)) = R_pred + Ve
        z(t) = e(t)/sqrt(Q(t))
        Entry/Exit via bands (fixed or dynamic)

    Output columns:
        kf_mean, e, Q, sigma, z, k_entry_dyn, pos (-1/0/1)

    Requirements:
        - price_col exists (default Close)
        - optional Date for EOD/expiration exits
        - optional High/Low/Close for ATR/ADX filters (if enabled)
    """

    if params is None:
        params = {}
    df = data.copy()

    # -------- Basic columns
    price_col = params.get("price_col", "Close")
    date_col = params.get("date_col", "Date")
    use_log = bool(params.get("use_log", True))

    if price_col not in df.columns:
        raise ValueError(f"Missing price_col='{price_col}' in data columns: {list(df.columns)}")

    y = df[price_col].astype(float)
    if use_log:
        y = np.log(y.replace(0, np.nan)).ffill()

    n = len(df)

    # -------- Kalman params (tune)
    delta = float(params.get("delta", 1e-4))  # smaller = smoother mean
    Ve = float(params.get("Ve", 1e-3))        # measurement noise
    # In 1D: Vw ~ delta/(1-delta)
    Vw = float(params.get("Vw", delta / max(1e-12, (1 - delta))))

    min_var = float(params.get("min_var", 1e-12))

    # -------- Entry/Exit (nới lỏng + dynamic option)
    use_dynamic_entry = bool(params.get("use_dynamic_entry", True))
    # fixed fallback:
    k_entry = float(params.get("k_entry", 0.7))   # nới lỏng mặc định
    k_exit  = float(params.get("k_exit", 0.2))
    use_hysteresis = bool(params.get("use_hysteresis", True))

    # dynamic entry by rolling quantile of |z|
    entry_window = int(params.get("entry_window", 200))
    entry_quantile = float(params.get("entry_quantile", 0.70))  # 0.60~0.75 vào nhiều hơn
    entry_floor = float(params.get("entry_floor", 0.5))
    entry_cap = float(params.get("entry_cap", 2.0))

    # -------- Risk controls
    stop_z = float(params.get("stop_z", 3.0))
    max_hold_bars = int(params.get("max_hold_bars", 0))  # 0 disable
    cool_down_bars = int(params.get("cool_down_bars", 0))  # 0 disable

    # -------- Practical exits
    eod_exit_time = params.get("eod_exit_time", datetime.time(14, 25))
    force_flat_time = params.get("force_flat_time", datetime.time(14, 45))
    expiration_dates = params.get("expiration_dates", None)  # set(date) or None

    # -------- Optional filters 
    enable_atr_filter = bool(params.get("enable_atr_filter", False))
    atr_period = int(params.get("atr_period", 14))
    atr_z_window = int(params.get("atr_z_window", 200))
    atr_z_max = float(params.get("atr_z_max", 2.5))  # skip if ATR z-score too high

    enable_adx_filter = bool(params.get("enable_adx_filter", False))
    adx_period = int(params.get("adx_period", 14))
    adx_max = float(params.get("adx_max", 25.0))      # trade MR only if ADX low (non-trend)

    enable_halflife_filter = bool(params.get("enable_halflife_filter", True))
    max_halflife_bars = int(params.get("max_halflife_bars", 200))

    # ------------------------
    # Kalman recursion (1D)
    # ------------------------
    m = np.zeros(n, dtype=float)          # m(t|t)
    m_pred = np.full(n, np.nan)           # m(t|t-1)
    e = np.full(n, np.nan)
    Q = np.full(n, np.nan)
    R = 0.0                               # state var R(t|t)

    # init
    y0 = float(y.iloc[0]) if np.isfinite(y.iloc[0]) else 0.0
    m[0] = y0

    for t in range(n):
        if t > 0:
            m_pred[t] = m[t-1]
            R_pred = R + Vw
        else:
            m_pred[t] = m[0]
            R_pred = R + Vw

        Q[t] = R_pred + Ve
        Qt = max(min_var, Q[t])

        yt = float(y.iloc[t])
        e[t] = yt - m_pred[t]

        K = R_pred / Qt
        m[t] = m_pred[t] + K * e[t]
        R = (1 - K) * R_pred

    df["kf_mean"] = m
    df["e"] = e
    df["Q"] = Q
    df["sigma"] = np.sqrt(np.maximum(Q, min_var))
    df["z"] = df["e"] / df["sigma"]

    # ------------------------
    # Optional filters compute
    # ------------------------
    trade_ok = pd.Series(True, index=df.index)

    if enable_atr_filter:
        req = {"High", "Low", "Close"}
        if not req.issubset(df.columns):
            raise ValueError(f"ATR filter requires columns {req}, but have {set(df.columns)}")
        atr = _atr(df, period=atr_period)
        atr_z = (atr - atr.rolling(atr_z_window, min_periods=max(30, atr_z_window//5)).mean()) / \
                (atr.rolling(atr_z_window, min_periods=max(30, atr_z_window//5)).std(ddof=0))
        df["ATR"] = atr
        df["ATR_z"] = atr_z
        trade_ok &= (atr_z.abs() <= atr_z_max) | atr_z.isna()

    if enable_adx_filter:
        req = {"High", "Low", "Close"}
        if not req.issubset(df.columns):
            raise ValueError(f"ADX filter requires columns {req}, but have {set(df.columns)}")
        adx = _adx(df, period=adx_period)
        df["ADX"] = adx
        trade_ok &= (adx <= adx_max) | adx.isna()

    # ------------------------
    # Dynamic entry threshold
    # ------------------------
    if use_dynamic_entry:
        dyn = (df["z"].abs()
                 .rolling(entry_window, min_periods=max(30, entry_window//5))
                 .quantile(entry_quantile))
        df["k_entry_dyn"] = dyn.clip(entry_floor, entry_cap)
        # df['k_entry_dyn'] = dyn
    else:
        df["k_entry_dyn"] = k_entry

    # ------------------------
    # Half-life filter on residual (spread = e)
    # ------------------------
    lam, hl = _ols_lambda_halflife(df["e"], min_points=50) if enable_halflife_filter else (np.nan, np.nan)
    df["lambda_e"] = lam
    df["halflife_e"] = hl
    if enable_halflife_filter and np.isfinite(hl):
        trade_ok &= (hl <= max_halflife_bars)

    df["trade_ok"] = trade_ok

    # ------------------------
    # Trading rules -> pos ∈ {-1,0,1}
    # ------------------------
    pos = np.zeros(n, dtype=int)
    current = 0
    hold = 0
    cooldown = 0

    for t in range(n):
        zt = df["z"].iat[t]
        if not np.isfinite(zt) or not bool(trade_ok.iat[t]):
            current = 0
            hold = 0
            cooldown = max(0, cooldown - 1)
            pos[t] = 0
            continue

        # cooldown after a stop/exit (optional)
        if cooldown > 0:
            cooldown -= 1
            current = 0
            hold = 0
            pos[t] = 0
            continue

        # emergency stop
        if current != 0 and abs(zt) >= stop_z:
            current = 0
            hold = 0
            if cool_down_bars > 0:
                cooldown = cool_down_bars

        k_ent = float(df["k_entry_dyn"].iat[t]) if np.isfinite(df["k_entry_dyn"].iat[t]) else k_entry

        if current == 0:
            # mean reversion: price << mean => long; price >> mean => short
            if zt <= -k_ent:
                current = -1
                hold = 0
            elif zt >= k_ent:
                current = 1
                hold = 0
        else:
            hold += 1

            # exit
            if use_hysteresis:
                if abs(zt) <= k_exit:
                    current = 0
                    hold = 0
            else:
                if (current == 1 and zt >= 0) or (current == -1 and zt <= 0):
                    current = 0
                    hold = 0

            # time stop
            if max_hold_bars > 0 and hold >= max_hold_bars:
                current = 0
                hold = 0

        # EOD/expiration flatten (optional)
        if date_col in df.columns:
            ts = df[date_col].iloc[t]
            if hasattr(ts, "time") and ts.time() == eod_exit_time:
                current = 0
                hold = 0
            if hasattr(ts, "time") and ts.time() == force_flat_time:
                if expiration_dates is not None and hasattr(ts, "date") and ts.date() in expiration_dates:
                    current = 0
                    hold = 0

        pos[t] = current

    df["pos"] = pos
    return df

def mean_reversion_strategy_2(data, params=None):
    if params is None:
        params = {}
        
    expiration_date = read_expiration_date()
    
    df = data.copy()
    price_col = params.get('price_col', 'Close')
    use_log = params.get('use_log', True)
    min_lookback = int(params.get('min_lookback', 10))
    max_lookback = int(params.get('max_lookback', 252))
    entry_z_long  = float(params.get('entry_z_long',  params.get('entry_z',  1.0)))   # z above which we go long
    entry_z_short = float(params.get('entry_z_short', params.get('entry_z', -1.3)))   # z below which we go short
    exit_z         = float(params.get('exit_z',      0.5))    # exit when |z| <= exit_z
    sl_pct_long    = float(params.get('sl_pct_long',  params.get('sl_pct', 0.02)))  # SL for long  (price drops this % below entry)
    sl_pct_short   = float(params.get('sl_pct_short', params.get('sl_pct', 0.02)))  # SL for short (price rises this % above entry)
    tp_pct_long    = float(params.get('tp_pct_long',  params.get('tp_pct', 0.04)))  # TP for long  (price rises this % above entry)
    tp_pct_short   = float(params.get('tp_pct_short', params.get('tp_pct', 0.04)))  # TP for short (price drops this % below entry)
    
    y = df[price_col].astype(float)
    if use_log:
        y = np.log(y.replace(0, np.nan)).ffill()
    else:
        y = np.log(y.pct_change()).replace([np.inf, -np.inf], np.nan).ffill()
    
    ylag = y.shift(1)
    delta = y - ylag
    
    valid = ylag.notna() & delta.notna()
    x = ylag[valid].values
    dy = delta[valid].values
    
    lam = np.nan
    if len(x) >= 20:
        # OLS with intercept: dy = lam * x + c
        X = np.column_stack([x, np.ones_like(x)])
        beta, *_ = np.linalg.lstsq(X, dy, rcond=None)
        lam = float(beta[0])

    # --- Half-life & lookback ---
    if np.isfinite(lam) and lam < 0:
        halflife = float(-np.log(2) / lam)
        lookback = int(np.clip(round(halflife), min_lookback, max_lookback))
    else:
        halflife = np.nan
        lookback = int(params.get("fallback_lookback", 20))

    # --- Z-score ---
    ma = y.rolling(window=lookback, min_periods=lookback).mean()
    sd = y.rolling(window=lookback, min_periods=lookback).std(ddof=0)
    z  = (y - ma) / sd

    df['delta']    = delta
    df['log_y']    = y
    df['lambda']   = lam
    df['halflife'] = halflife
    df['lookback'] = lookback
    df['zscore']   = z
    df['sd']       = sd
    df['sd_norm']  = sd / sd.rolling(window=lookback, min_periods=lookback).mean()

    # --- Main loop: z-score + price SL/TP entry / exit ---
    pos         = pd.Series(0, index=df.index, dtype=int)
    price_arr   = df[price_col].values
    current     = 0
    entry_price = np.nan

    for i in range(len(df)):
        zi = z.iat[i]

        if not np.isfinite(zi):
            current = 0
            pos.iat[i] = 0
            continue

        price_i = float(price_arr[i])

        # ── Entry ─────────────────────────────────────────────────────────────
        if current == 0:
            if zi <= entry_z_short:
                current     = -1
                entry_price = price_i
            elif zi >= entry_z_long:
                current     = 1
                entry_price = price_i

        # ── Exit long: z-score neutral  OR  TP hit  OR  SL hit ───────────────
        elif current == 1:
            sl_hit = price_i <= entry_price * (1.0 - sl_pct_long)
            tp_hit = price_i >= entry_price * (1.0 + tp_pct_long)
            if abs(zi) <= exit_z and tp_hit:
                current = 0
            elif sl_hit:
                current = 0

        # ── Exit short: z-score neutral  OR  TP hit  OR  SL hit ──────────────
        elif current == -1:
            sl_hit = price_i >= entry_price * (1.0 + sl_pct_short)
            tp_hit = price_i <= entry_price * (1.0 - tp_pct_short)
            if abs(zi) <= exit_z and tp_hit:
                current = 0
            elif sl_hit:
                current = 0

        # ── Expiration-date override ───────────────────────────────────────────
        if data['Date'].iloc[i].time() == datetime.time(14, 45):
            if data['Date'].iloc[i].date() in expiration_date:
                current = 0

        pos.iat[i] = current

    df["pos"] = pos
    return df 


def doinchian_breakout_strategy(data, params=None):
    """
    Donchian breakout + ATR stop strategy.

    Tất cả các ngưỡng quan trọng đều đi qua `params` để dễ tối ưu:
    - lookback        : số nến Donchian
    - atr_period      : chu kỳ ATR
    - atr_z_window    : cửa sổ z‑score cho ATR (nếu dùng)
    - sl_short_mult   : hệ số ATR cho stop‑loss lệnh short
    - tp_short_mult   : hệ số ATR cho take‑profit lệnh short
    - tp_long_mult    : hệ số ATR cho take‑profit lệnh long
    - sl_long_mult    : hệ số ATR cho stop‑loss lệnh long
    - z_window        : cửa sổ rolling tính z‑score giá
    - z_exit          : chỉ exit khi |z| <= z_exit (giống mean_reversion_strategy)
    """
    if params is None:
        params = {}

    expiration_date = read_expiration_date()

    lookback       = params.get("lookback",       10)
    price_col      = params.get("price_col",      "Close")
    atr_period     = params.get("atr_period",     14)
    atr_z_window   = params.get("atr_z_window",   14)
    sl_short_mult  = params.get("sl_short_mult",  1.0)  # mặc định: 1.0 * ATR
    tp_short_mult  = params.get("tp_short_mult",  0.5)  # mặc định: 0.5 * ATR
    tp_long_mult   = params.get("tp_long_mult",   1.0)  # mặc định: 1.0 * ATR
    sl_long_mult   = params.get("sl_long_mult",   0.5)  # mặc định: 0.5 * ATR
    z_window       = int(params.get("z_window",   20))
    z_exit         = float(params.get("z_exit",   0.2))

    upper = data[price_col].rolling(lookback - 1).max().shift(1)
    lower = data[price_col].rolling(lookback - 1).min().shift(1)

    # Z-score giá (giống phong cách mean_reversion_strategy nhưng đơn giản hơn):
    y = data[price_col].astype(float)
    ma = y.rolling(window=z_window, min_periods=z_window).mean()
    sd = y.rolling(window=z_window, min_periods=z_window).std(ddof=0)
    z = (y - ma) / sd

    # ATR và ATR z‑score (có thể dùng thêm để lọc vol sau này)
    atr = _atr(data, period=atr_period)
    if atr_z_window is not None and atr_z_window > 1:
        atr_mean = atr.rolling(atr_z_window, min_periods=max(1, atr_z_window // 5)).mean()
        atr_std  = atr.rolling(atr_z_window, min_periods=max(1, atr_z_window // 5)).std(ddof=0)
        atr_z = (atr - atr_mean) / atr_std
        data["ATR_z"] = atr_z
    data["ATR"] = atr

    pos = 0
    position = []
    n = len(data)
    price_enter = 0.0

    for i in range(n):
        current_price = float(data[price_col].values[i])
        atr_i         = float(data["ATR"].values[i])
        zi            = float(z.iat[i]) if np.isfinite(z.iat[i]) else np.nan

        if pos == 0:
            if current_price > float(upper.values[i]) and zi >= 1.0:
                pos = 1
                price_enter = current_price
            elif current_price < float(lower.values[i]) and zi <= -1.3:
                pos = -1
                price_enter = current_price

        elif pos == -1:
            # Short: SL/TP theo bội số ATR, chỉ exit khi |z| <= z_exit
            if np.isfinite(zi) and abs(zi) <= z_exit:
                if current_price <= price_enter - sl_short_mult * atr_i:
                    pos = 0
                elif current_price >= price_enter + tp_short_mult * atr_i:
                    pos = 0

        elif pos == 1:
            # Long: SL/TP theo bội số ATR, chỉ exit khi |z| <= z_exit
            if np.isfinite(zi) and abs(zi) <= z_exit:
                if current_price >= price_enter + tp_long_mult * atr_i:
                    pos = 0
                elif current_price <= price_enter - sl_long_mult * atr_i:
                    pos = 0

        # Thoát khi đáo hạn
        if pos != 0:
            if data["Date"].iloc[i].date() in expiration_date:
                pos = 0

        position.append(pos)

    data["pos"] = position
    return data
    # if return_df:
    #     return df
    # return position
    
def efficiency_ratio(series, window=10):
    # Total change over the window
    direction = abs(series.diff(window))
    # Sum of individual price changes (volatility)
    volatility = series.diff().abs().rolling(window).sum()
    return direction / volatility

def er_donchian_strategy(data, params=None):
    if params is None:
        params = {'lookback': 20, 'er_window': 10, 'er_threshold': 0.3}
        
    expiration_date = read_expiration_date()
    # 1. Calculate Donchian and ATR
    upper = data['Close'].rolling(params['lookback']).max().shift(1)
    lower = data['Close'].rolling(params['lookback']).min().shift(1)
    data["ATR"] = _atr(data, period=14)
    
    # 2. Calculate Efficiency Ratio
    direction = (data['Close'] - data['Close'].shift(params['er_window'])).abs()
    volatility = data['Close'].diff().abs().rolling(params['er_window']).sum()
    data['ER'] = direction / volatility

    pos = 0 
    position = []
    price_enter = 0

    for i in range(len(data)):
        current_price = data['Close'].values[i]
        current_er = data['ER'].values[i]
        atr = data['ATR'].values[i]
        if pos == 0:
            # Only enter if the market is "Efficient" (ER > Threshold)
            if current_er > params['er_threshold']:
                if current_price > upper.values[i]:
                    pos = 1
                    price_enter = current_price
                elif current_price < lower.values[i]:
                    pos = -1
                    price_enter = current_price
        
        elif pos == -1:
            if current_price <= price_enter - 1.0*atr:
                pos = 0
            elif current_price >= 0.5 * atr + price_enter:
                pos = 0
        elif pos == 1:
            if current_price >= price_enter + 1.0*atr:
                pos = 0
            elif current_price <= price_enter - 0.5 * atr:
                pos = 0
        if pos != 0:
            if data["Date"].iloc[i].date() in expiration_date:
                pos = 0
        
        position.append(pos)
    
    data['pos'] = position
    return data

def optimize_donchian(data):
    best_pf = 0
    best_lookback = -1
    r = np.log(data['Close']).diff().shift(-1)
    for lookback in range(12, 169):
        print('In lookback: ', lookback)
        signal = doinchian_breakout_strategy(data, {'lookback':lookback})
        sig_rets = signal*r
        sig_pf = sig_rets[sig_rets > 0].sum() / sig_rets[sig_rets < 0].abs().sum()

        if sig_pf > best_pf:
            best_pf = sig_pf
            best_lookback = lookback

    return best_lookback, best_pf


def regime_strategy_with_model(data: pd.DataFrame, model, params=None):
    """
    Regime-aware strategy that uses a fitted model (e.g. VotingModel) to
    predict the next regime on-the-fly, instead of reading a pre-computed
    'regime_pred' column from the DataFrame.

    The model is called once on the full feature matrix (causal — no
    lookahead) and the predicted regime is used inside the bar loop.

    Parameters
    ----------
    data : pd.DataFrame
        Must contain columns: Date, Open, High, Low, Close, Volume.
        Optionally: close_filtered, fisher_14 (computed if missing).
    model : object
        A fitted model with a ``.predict(X) -> np.ndarray`` method that
        returns regime labels in {-1, 0, 1}.  VotingModel works directly.
    params : dict | None
        Strategy parameters.  Keys (all optional, sensible defaults):

        *Model features*
          feature_cols : list[str]   — columns the model expects
                                       (default ["logret_1", "rsi_14", "mfi_14"])

        *Signal / filter*
          price_col          : str   — price column (default "Close")
          t1                 : float — lowpass filter ratio (default 0.75)
          w1                 : int   — MFI window (default 14)

        *Entry / exit*
          entry_z_long       : float — z threshold for long  entry (default  1.0)
          entry_z_short      : float — z threshold for short entry (default -1.0)
          exit_z_long        : float — |z| to close long  (default 0.2)
          exit_z_short       : float — |z| to close short (default 0.2)
          lookback           : int   — rolling window for z-score (default 252)
          threshold          : float — min profit / max loss pct to exit (default 0.01)
          t2                 : float — MFI < t2 → short gate  (default 13)
          t3                 : float — MFI > t3 → long  gate  (default 81)

    Returns
    -------
    pd.DataFrame  — copy of *data* with added columns:
        regime_pred, Close_filtered, MFI, z, pos
    """
    if params is None:
        params = {}

    expiration_date = read_expiration_date()
    df = data.copy()
    price_col = params.get("price_col", "Close")
    threshold = float(params.get("threshold", 0.01))

    # ------------------------------------------------------------------
    # Normalise: ensure df has DatetimeIndex AND a "Date" column
    # ------------------------------------------------------------------
    if isinstance(df.index, pd.DatetimeIndex) and "Date" not in df.columns:
        df["Date"] = df.index
    elif "Date" in df.columns and not isinstance(df.index, pd.DatetimeIndex):
        df["Date"] = pd.to_datetime(df["Date"])
        df = df.set_index("Date", drop=False)

    n = len(df)

    # ------------------------------------------------------------------
    # 1.  Compute technical features for the MODEL (regime.py pipeline)
    # ------------------------------------------------------------------
    feature_cols = params.get(
        "feature_cols", ["logret_1", "rsi_14", "mfi_14"]
    )

    # _regime_add_features needs DatetimeIndex (already guaranteed above)
    df_feat = _regime_add_features(df, price_col=price_col)

    # ------------------------------------------------------------------
    # 2.  Predict regime with the supplied model
    # ------------------------------------------------------------------
    X = df_feat[feature_cols]
    valid_mask = X.notna().all(axis=1).values   # bool array len == n

    regime_pred = np.zeros(n, dtype=np.int8)    # default neutral
    if valid_mask.any():
        regime_pred[valid_mask] = model.predict(X.loc[valid_mask])

    df["regime_pred"] = regime_pred

    # ------------------------------------------------------------------
    # 3.  Compute strategy-specific indicators
    # ------------------------------------------------------------------
    # Lowpass-filtered close
    t1 = float(params.get("t1", 0.75))
    df["Close_filtered"] = pd.Series(
        lowpass_filter(df["Close"].astype(float).values, t1),
        index=df.index,
    )

    # MFI (ta library, custom window)
    w1 = int(params.get("w1", 14))
    df["MFI"] = MFIIndicator(
        high=df["High"],
        low=df["Low"],
        close=df["Close_filtered"],
        volume=df["Volume"],
        window=w1,
    ).money_flow_index()

    # Fisher transform — reuse from add_features if available
    if "fisher_14" not in df.columns:
        df["fisher_14"] = df_feat["fisher_14"].values

    # Z-score
    y = df[price_col].astype(float)
    lookback = int(params.get("lookback", 252))
    ma = y.rolling(window=lookback, min_periods=lookback).mean()
    sd = y.rolling(window=lookback, min_periods=lookback).std(ddof=0)
    z = (y - ma) / sd
    df["z"] = z

    # ------------------------------------------------------------------
    # 4.  Trading loop (same logic as regime_strategy_1)
    # ------------------------------------------------------------------
    entry_z_long  = float(params.get("entry_z_long",  1.0))
    entry_z_short = float(params.get("entry_z_short", -1.0))
    exit_z_long   = float(params.get("exit_z_long",   0.2))
    exit_z_short  = float(params.get("exit_z_short",  0.2))
    t2 = float(params.get("t2", 13))
    t3 = float(params.get("t3", 81))

    fisher = df["fisher_14"].astype(float)
    price  = df[price_col].astype(float)

    pos = 0
    entry_price = np.nan
    position = []

    for i in range(n):
        regime_i = regime_pred[i]
        price_i  = price.values[i]
        mfi_i    = df["MFI"].values[i]
        z_i      = z.values[i]
        fisher_i    = fisher.values[i]
        fisher_prev = fisher.values[i - 1] if i > 0 else np.nan

        cross_long = (
            np.isfinite(fisher_i) and np.isfinite(fisher_prev)
            and fisher_i > fisher_prev
        )
        cross_short = (
            np.isfinite(fisher_i) and np.isfinite(fisher_prev)
            and fisher_i < fisher_prev
        )

        # ---------- entry ----------
        if pos == 0:
            if regime_i == 1 and z_i >= entry_z_long and cross_long:
                if mfi_i > t3:
                    entry_price = price_i
                    pos = 1
            elif z_i <= entry_z_short:
                if mfi_i < t2:
                    entry_price = price_i
                    pos = -1

        # ---------- exit long ----------
        elif pos == 1:
            if regime_i != 1 and abs(z_i) <= exit_z_long:
                if price_i > entry_price * (1 + threshold):
                    pos = 0
            elif regime_i != 1 and price_i < entry_price * (1 - threshold):
                pos = 0

        # ---------- exit short ----------
        elif pos == -1:
            if price_i > entry_price * (1 + threshold):
                pos = 0
            elif price_i < entry_price * (1 - threshold):
                pos = 0

        # ---------- EOD / expiration ----------
        ts = df["Date"].iloc[i]
        if ts.time() == datetime.time(14, 25):
            if pos == -1:
                pos = 0

        if ts.time() == datetime.time(14, 45):
            if ts.date() in expiration_date:
                pos = 0

        position.append(pos)

    df["pos"] = position
    return df

def regime_strategy_1(data: pd.DataFrame, params=None):
    if params is None:
        params = {}
        
    expiration_date = read_expiration_date()
    threshold = params.get("threshold_long", 0.01)
    df = data.copy()
    price_col = params.get("price_col", "Close")
    n = len(df)
    position = []
    # data['Close_filtered'] = pd.Series(lowpass_filter(data['Close'], params['t1']))
    data['MFI'] = data['mfi_14']
 
 
    y = data[price_col].astype(float)
    
    entry_z_long = params.get("entry_z_long", 1.0)
    entry_z_short = params.get("entry_z_short", -1.0)
    exit_z_long = params.get("exit_z_long", 0.2)
    exit_z_short = params.get("exit_z_short", 0.2)
    lookback = params.get("lookback", 252)
    
    
    ma = y.rolling(window=lookback, min_periods=lookback).mean()
    sd = y.rolling(window=lookback, min_periods=lookback).std(ddof=0)
    z = (y - ma) / sd
    data["z"] = z
    data['sd'] = sd
    data['ma'] = ma
    
    
    entry_price = np.nan
    
    price = df[price_col].astype(float)
    
    fisher = df['fisher_14'].astype(float)
    
    prev_price = np.nan
    pos = 0
    data['MFI'] = data['mfi_14']
    for i in range(n):
        regime = df['regime_pred'].values[i]
        price_i = df[price_col].values[i]
        close_filtered_i = df['close_filtered'].values[i]
        mfi_i = data['MFI'].values[i]
        z_i = data['z'].values[i]
        fisher_i = fisher.values[i]
        # fisher_prev = fisher.values[i-1] if i > 0 else np.nan
        # cross_long = fisher_i > fisher_prev
        # cross_short = fisher_i < fisher_prev
        
        if pos == 0:
            if regime == 1 and z_i >= entry_z_long:
                if mfi_i > params['t3']:
                    entry_price = price_i
                    pos = 1
            
            elif z_i <= entry_z_short:
                if mfi_i < params['t2']:
                    entry_price = price_i
                    pos = -1
                    
            
        elif pos == 1:
            if regime != 1 and abs(z_i) <= exit_z_long:
                if price_i > entry_price*(1+threshold):
                    pos = 0
            elif regime != 1 and price_i < entry_price*(1-threshold):
                pos = 0
        elif pos == -1:
            if price_i > entry_price*(1+threshold):
                pos = 0
            elif price_i < entry_price*(1-1.3*threshold):
                pos = 0
        
        
        if data['Date'].iloc[i].time() == datetime.time(14, 45):
            if pos != 0:
                if data['Date'].iloc[i].date() in expiration_date:
                    pos = 0
        
        prev_price = price_i            
        
        position.append(pos)
    df['pos'] = position
    return df

def regime_strategy_2(data: pd.DataFrame, params=None):
    if params is None:
        params = {}

    expiration_date = read_expiration_date()
    df = data.copy()
    price_col = params.get("price_col", "Close")
    n = len(df)
    position = []

    data['MFI'] = data['mfi_14']

    y = data[price_col].astype(float)

    # ── z-score params ──────────────────────────────────────────────────────
    threshold       = params.get("threshold",       0.01)
    entry_z_long    = params.get("entry_z_long",    1.0)
    entry_z_short   = params.get("entry_z_short",  -1.0)
    exit_z_long     = params.get("exit_z_long",     0.2)
    lookback        = params.get("lookback",        252)
    swing_threshold = params.get("swing_threshold", 0.05)

    ma = y.rolling(window=lookback, min_periods=lookback).mean()
    sd = y.rolling(window=lookback, min_periods=lookback).std(ddof=0)
    z  = (y - ma) / sd
    data["z"]  = z
    data['sd'] = sd
    data['ma'] = ma

    # ── MA / MACD ────────────────────────────────────────────────────────────
    W1 = params.get('W1', 10)
    W2 = params.get('W2', 20)
    data['MA_short'] = data['Close'].rolling(window=W1).mean()
    data['MA_long']  = data['Close'].rolling(window=W2).mean()
    data['MACD']     = data['MA_short'] - data['MA_long']

    # ── Donchian ─────────────────────────────────────────────────────────────
    donchian_window  = params.get("donchian_window", 10)
    lower = data[price_col].rolling(donchian_window - 1).min().shift(1)
    upper = data[price_col].rolling(donchian_window - 1).max().shift(1)

    # ── Entry / exit multiplier thresholds (all tunable) ────────────────────
    donchian_break_pct   = params.get("donchian_break_pct",   1.02)  # regime==1 short entry
    peak_min_ratio       = params.get("peak_min_ratio",       0.95)  # peak proximity for donchian short
    donchian_z_max       = params.get("donchian_z_max",       0.5)   # |z| to exit donchian short
    macd_long_ratio      = params.get("macd_long_ratio",     -0.03)  # MACD/price ratio for bounce long
    golden_cross_confirm = params.get("golden_cross_confirm", 1.01)  # price confirm on golden cross
    trough_break_pct     = params.get("trough_break_pct",     1.05)  # trough bounce for short
    lower_break_pct      = params.get("lower_break_pct",      1.02)  # lower-band breakout confirm
    peak_near_ratio      = params.get("peak_near_ratio",      0.99)  # peak proximity for MA-death short
    long_tp_mult         = params.get("long_tp_mult",         1.5)   # take-profit multiplier for bounce long
    short_sl_mult        = params.get("short_sl_mult",        1.3)   # stop-loss multiplier for shorts
    regime1_tp_mult      = params.get("regime1_tp_mult",      2.0)   # take-profit multiplier for regime1 short
    macd_flip_ratio      = params.get("macd_flip_ratio",     -0.02)  # MACD/price to flip short→long
    regime1_stop         = params.get("regime1_stop",         0.03)  # stop-loss for regime1 short

    # ── Hold-bar limits ──────────────────────────────────────────────────────
    max_hold        = params.get("max_hold",        12)
    max_hold_regime1 = params.get("max_hold_regime1", 20)

    # ── Peak / trough tracking ───────────────────────────────────────────────
    peak_p   = df['Close'].values[0]
    trough_p = df['Close'].values[0]
    bars_since_peak     = 0
    bars_since_peak_max = params.get('bars_since_peak_max', 10)
    actual_regime       = 0

    # ── Regime==1 block tracking ─────────────────────────────────────────────
    regime_confirm_x      = params.get("regime_confirm_x",      1.02)
    min_regime1_bars      = params.get("min_regime1_bars",       5)
    regime1_fast_threshold = params.get("regime1_fast_threshold", 1.02)

    regime1_start_price      = np.nan
    regime1_fast_start_price = np.nan
    in_regime1_block         = False
    regime1_bar_count        = 0

    # ── Position state ───────────────────────────────────────────────────────
    entry_price            = np.nan
    pos                    = 0
    prev_price             = np.nan
    prev_ma_short          = None
    prev_ma_long           = None
    prev_regime            = 0
    point                  = 0
    hold_bar               = 0
    prev_pos               = 0

    prev_long_profit       = 0
    prev_short_profit      = 0
    long_by_short_profit   = False
    short_by_donchian      = False
    take_profit_by_donchian = False
    short_by_regime1       = False

    entry_i = None
    short_by_point = False
    short_by_v = False

    trough_i = 0
    peak_i = 0
    exit_price = 0

    next_pos = 0
    for i in range(n):
        regime   = df['regime_pred'].values[i]
        price_i  = df[price_col].values[i]
        mfi_i    = data['MFI'].values[i]
        z_i      = data['z'].values[i]
        ma_short = data['MA_short'].iloc[i]
        ma_long  = data['MA_long'].iloc[i]

        # ── Peak / trough update ─────────────────────────────────────────────
        if price_i > peak_p:
            peak_p = price_i
            bars_since_peak = 0
        else:
            bars_since_peak += 1
        if price_i < trough_p:
            trough_p = price_i

        # ── Actual regime (swing-based) ──────────────────────────────────────
        if actual_regime >= 0 and price_i <= peak_p * (1 - swing_threshold):
            actual_regime = -1
            trough_p = price_i
            trough_i = i
        elif actual_regime <= 0 and price_i >= trough_p * (1 + swing_threshold):
            actual_regime = 1
            peak_p = price_i
            peak_i = i

        # ── Regime change point ──────────────────────────────────────────────
        if regime != prev_regime:
            point = i
            prev_regime = regime

        # ── Strictly-consecutive regime==1 block tracking ────────────────────
        if regime == 1:
            if not in_regime1_block:
                regime1_start_price = price_i
                in_regime1_block = True
        else:
            in_regime1_block = False

        # ── Entry logic ──────────────────────────────────────────────────────
        if pos == 0:
            
            if regime == 1 and z_i >= entry_z_long and mfi_i > params['t3']:
                entry_price = price_i
                entry_i = i
                pos = 1
                long_by_short_profit = False

            elif regime == 1 and price_i > df[price_col].values[point] * donchian_break_pct and price_i > peak_p * peak_min_ratio:
                pos = -1
                entry_price = price_i
                entry_i = i
                short_by_donchian = True

            elif regime == -1 and i == point and take_profit_by_donchian:
                pos = -1
                entry_price = price_i
                entry_i = i
                short_by_donchian = True

            elif z_i <= entry_z_short:
                if data["MACD"].values[i] / price_i <= macd_long_ratio:
                    entry_price = price_i
                    entry_i = i
                    pos = 1
                    long_by_short_profit = True
                elif prev_ma_short <= prev_ma_long and ma_short > ma_long and data[price_col].values[i - 2] > data[price_col].values[i - 1] * golden_cross_confirm:
                    entry_price = price_i
                    entry_i = i
                    pos = 1
                    long_by_short_profit = True
                elif mfi_i < params['t2']:
                    entry_price = price_i
                    entry_i = i
                    pos = -1

            elif regime == -1 and price_i < lower.values[i] and actual_regime == 1 and prev_long_profit > 0:
                pos = -1
                entry_i = i
                entry_price = price_i

            elif prev_long_profit < 0 and price_i > upper.values[i] and price_i > trough_p * trough_break_pct and price_i > lower.values[i] * lower_break_pct:
                pos = -1
                entry_i = i
                entry_price = price_i

            elif prev_long_profit < 0 and bars_since_peak <= bars_since_peak_max and price_i > peak_p * peak_near_ratio and prev_ma_short >= prev_ma_long and ma_short < ma_long:
                pos = -1
                entry_i = i
                entry_price = price_i

            elif (regime == -1
                  and np.isfinite(regime1_start_price)
                  and price_i > regime1_start_price * regime_confirm_x):
                #   and bars_since_peak <= bars_since_peak_max):
                pos = -1
                entry_i = i
                entry_price = price_i
                short_by_regime1 = True

                short_by_regime1 = True

            elif (regime == -1
                  and np.isfinite(regime1_fast_start_price)
                  and regime1_bar_count <= min_regime1_bars
                  and price_i > regime1_fast_start_price * regime1_fast_threshold):
                pos = -1
                entry_i = i
                entry_price = price_i
                short_by_regime1 = True
            
            elif prev_short_profit < -price_i * 0.04 and regime == -1:
                pos = -1
                entry_i = i
                entry_price = price_i

            elif prev_short_profit < -price_i * 0.02 and regime == -1 and price_i > exit_price * 0.99:
                pos = -1
                entry_i = i
                entry_price = price_i
                short_by_v = True

        # ── Exit long ────────────────────────────────────────────────────────
        elif pos == 1:
            if long_by_short_profit:
                if price_i > entry_price * (1 + 7 * threshold) and abs(z_i) <= exit_z_long:
                    pos = 0
                    long_by_short_profit = False
                elif hold_bar >= 120:
                    pos = 0
                    long_by_short_profit = False
            else:
                if price_i > entry_price * (1 + 10*threshold) and i - entry_i <= 240:
                    pos = -1
                    prev_long_profit = price_i - entry_price
                elif regime != 1 and abs(z_i) <= exit_z_long and price_i > entry_price * (1 + threshold):
                    pos = 0
                    prev_long_profit = price_i - entry_price
                elif price_i > entry_price * (1 + 7*threshold) and i - entry_i <= 120:
                    pos = -1
                    prev_long_profit = price_i - entry_price
                elif regime != 1 and price_i < entry_price * (1 - threshold):
                    pos = 0
                    prev_long_profit = price_i - entry_price

        # ── Exit short ───────────────────────────────────────────────────────
        elif pos == -1:
            if short_by_v:
                if price_i > entry_price * 1.05:
                    pos = 0
                    short_by_v= False
                    prev_short_profit = entry_price - price_i
                elif price_i < entry_price * 0.93:
                    pos = 0
                    short_by_v = False
                    prev_short_profit = entry_price - price_i
            elif short_by_donchian:
                if price_i > entry_price * (1 + threshold) and abs(z_i) < donchian_z_max:
                    pos = 0
                    short_by_donchian = False
                    take_profit_by_donchian = False
                    prev_short_profit = entry_price - price_i
                elif price_i < entry_price * (1 - short_sl_mult * threshold):
                    take_profit_by_donchian = True
                    pos = 0
                    short_by_donchian = False
                    prev_short_profit = entry_price - price_i

            elif short_by_regime1:
                if regime == 1 and price_i < entry_price * (1 - regime1_tp_mult * threshold):
                    pos = 0
                    short_by_regime1 = False
                    prev_short_profit = entry_price - price_i
                elif price_i > entry_price * (1 + regime1_stop):
                    pos = 0
                    short_by_regime1 = False
                    prev_short_profit = entry_price - price_i
                elif hold_bar >= max_hold_regime1:
                    pos = 0
                    short_by_regime1 = False
                    prev_short_profit = entry_price - price_i
            else:
                if data["MACD"].values[i] / price_i <= macd_flip_ratio:
                    entry_price = price_i
                    pos = 1
                    entry_i = i
                    long_by_short_profit = True
                    prev_short_profit = entry_price - price_i
                elif price_i > entry_price * (1 + threshold):
                    pos = 0
                    prev_short_profit = entry_price - price_i
                elif price_i < entry_price * (1 - short_sl_mult * threshold):
                    pos = 0
                    prev_short_profit = entry_price - price_i

        # ── Expiration ───────────────────────────────────────────────────────
       
        if data['Date'].iloc[i].time() == datetime.time(14, 45):
            if pos != 0 and data['Date'].iloc[i].date() in expiration_date:
                pos = 0

        # ── End-of-bar state updates ─────────────────────────────────────────
        prev_price    = price_i
        prev_ma_short = ma_short
        prev_ma_long  = ma_long
        prev_regime   = regime

        if regime == 1:
            if regime1_bar_count == 0:
                regime1_fast_start_price = price_i
            regime1_bar_count += 1
        else:
            regime1_bar_count = 0
        
        if pos != prev_pos:
            exit_price = price_i

        hold_bar = hold_bar + 1 if prev_pos == pos else 0
        prev_pos = pos

        position.append(pos)

    df['pos'] = position
    return df

def regime_strategy_3(data: pd.DataFrame, params=None):
    if params is None:
        params = {}
        
    expiration_date = read_expiration_date()
    threshold = params.get("threshold_long", 0.01)
    df = data.copy()
    price_col = params.get("price_col", "Close")
    n = len(df)
    position = []
    data['Close_filtered'] = pd.Series(lowpass_filter(data['Close'], params['t1']))
    data['MFI'] = data['mfi_14']
 
    
    y = data[price_col].astype(float)
    
    entry_z_long = params.get("entry_z_long", 1.0)
    entry_z_short = params.get("entry_z_short", -1.0)
    exit_z_long = params.get("exit_z_long", 0.2)
    exit_z_short = params.get("exit_z_short", 0.2)
    lookback = params.get("lookback", 252)
    
    z_upper = params.get("z_upper", 0.05)
    z_lower = params.get("z_lower", -0.07)
    swing_threshold = params.get("swing_threshold", 0.05)
    lower = data[price_col].rolling(9).min().shift(1)
    
    ma = y.rolling(window=lookback, min_periods=lookback).mean()
    sd = y.rolling(window=lookback, min_periods=lookback).std(ddof=0)
    z = (y - ma) / sd
    z_p = (y - ma) / y
    data['z_p'] = z_p
    data["z"] = z
    data['sd'] = sd
    data['ma'] = ma

    # Actual Regime Tracking
    actual_regime = 0
    peak_p = y.iloc[0]
    trough_p = y.iloc[0]
    
    entry_price = np.nan
    
    price = df[price_col].astype(float)
    
    fisher = df['fisher_14'].astype(float)
    
    prev_price = np.nan
    pos = 0
    data['MFI'] = data['mfi_14']
    
    adx_period  = params.get('adx_period', 50)
    adx_min     = params.get('adx_min', 22.0)     # below → sideways
    er_window   = params.get('er_window', 50)
    er_threshold = params.get('er_threshold', 0.35) # below → choppy
    adx = _adx(df, period=adx_period)
    er  = efficiency_ratio(price, window=er_window)
    df['ADX'] = adx
    df['ER']  = er
    # True only when trend is genuine
    trend_ok = (adx >= adx_min)
    df['trend_ok'] = trend_ok
    k = params.get('k_trend', 10)
    short_by_regime = False
    hold_bar = 0
    max_hold = params.get('max_hold', 12)
    
    data['MA_short'] = data['Close_filtered'].rolling(window=10).mean()
    data['MA_long'] = data['Close_filtered'].rolling(window=20).mean()
    
    trough_i = 0
    peak_i = 0
    prev_long_profit = 0
    prev_short_by_donchian = False
    for i in range(n):
        regime = df['regime_pred'].values[i]
        price_i = df[price_col].values[i]
        close_filtered_i = df['close_filtered'].values[i]
        mfi_i = data['MFI'].values[i]
        z_i = data['z'].values[i]
        fisher_i = fisher.values[i]
        close_filtered_i = df['close_filtered'].values[i]
        trend_ok_i = trend_ok.values[i]
        # ma_short = data['MA_short'].iloc[i]
        # ma_long = data['MA_long'].iloc[i]
        # ma_short_k = data['MA_short'].iloc[i-10]
        # ma_long_k = data['MA_long'].iloc[i-20]
        
        
        if price_i > peak_p:
            peak_i = i
            peak_p = price_i
        if price_i < trough_p:
            trough_i = i
            trough_p = price_i
        
        # Confirm Actual Regime switches
        if actual_regime >= 0 and price_i <= peak_p * (1 - swing_threshold):
            actual_regime = -1
            
            trough_p = price_i # Reset trough search
        elif actual_regime <= 0 and price_i >= trough_p * (1 + swing_threshold):
            actual_regime = 1
            
            peak_p = price_i # Reset peak search
            
    
        if pos == 0:
                
            if regime == 1 and z_i >= entry_z_long:
                if mfi_i > params['t3']:
                    entry_price = price_i
                    pos = 1
            
            elif z_i <= entry_z_short:
                if mfi_i < params['t2']:
                    entry_price = price_i
                    pos = -1
                    short_by_regime = False
                    prev_short_by_donchian = False
                    
            elif price_i < lower.values[i] and not prev_short_by_donchian:
                if price_i > prev_long_profit * 0.01:
                    pos = -1
                    entry_price = price_i
                    prev_short_by_donchian = True
                
       
        elif pos == 1:
            if regime != 1 and abs(z_i) <= exit_z_long:
                if price_i > entry_price*(1+threshold):
                    pos = 0
                    prev_long_profit = price_i - entry_price
                    prev_short_by_donchian = False
                elif price_i > entry_price*(1+threshold):
                    pos = 0
                    prev_long_profit = price_i - entry_price
                    prev_short_by_donchian = False
            elif regime == -1 and price_i < entry_price*(1-threshold):
                pos = 0
                # short_by_regime = True
            elif regime != 1 and price_i < entry_price*(1-threshold):
                pos = 0
        elif pos == -1:
            if prev_short_by_donchian:
                # if regime == 1:
                #     pos = 0
                if price_i > entry_price * (1+1.5*threshold):
                    # prev_short_by_donchian = False
                    pos = 0
                elif price_i < entry_price * (1-2.5*threshold):
                    prev_short_by_donchian = False
                    pos = 0
            else:
                if price_i > entry_price*(1+1.2*threshold):
                    pos = 0
                elif price_i < entry_price*(1-1.4*threshold):
                    pos = 0
        
        
        if data['Date'].iloc[i].time() == datetime.time(14, 45):
            if pos != 0:
                if data['Date'].iloc[i].date() in expiration_date:
                    pos = 0
        prev_regime = regime
        prev_price = price_i            
        # prev_ma_short = ma_short
        # prev_ma_long = ma_long
        
        
        position.append(pos)
        
    df['pos'] = position
    return df


def mfi_strategy(data, params):
    data['Close_filtered'] = pd.Series(lowpass_filter(data['Close'], params['t1']))#0.75. dùng lowpass_filter để lọc bớt nhiễu
    #tính chỉ báo 
    # data['Close_filtered'] = data['close_filtered']
    expiration_date = read_expiration_date()
    
    data['MFI'] = MFIIndicator(high = data['High'], low = data['Low'], close = data['Close_filtered'], volume = data['Volume'], window=params['w1']).money_flow_index()#.w1: của sổ của chỉ báo
    #
    data['MFI2'] = MFIIndicator(high = data['High'], low = data['Low'], close = data['Close_filtered'], volume = data['Volume'], window=params['w2']).money_flow_index()
    data['MFI3'] = MFIIndicator(high = data['High'], low = data['Low'], close = data['Close_filtered'], volume = data['Volume'], window=params['w3']).money_flow_index()
    data['MFI4'] = MFIIndicator(high = data['High'], low = data['Low'], close = data['Close_filtered'], volume = data['Volume'], window=params['w4']).money_flow_index()
    pos = 0
    position = []
    for i in range(len(data)):
        #
        MFI = data['MFI'].values[i]
        #
        if pos == 0:
            #điều kiện enter short
            if MFI < params['t2']:#13. threshold to enter short 30
                pos = -1
            #điều kiện vào long
            if MFI > params['t3']:#81. threshold to enter long 70
                pos = 1
        elif pos == -1:
            #thoát shorte
            if MFI > params['t4']:#59. threshold to exit short
                pos = 0
        else:
            #thoát long
            if MFI < params['t5']:#37. threshold to exit long
                pos = 0
        if data['Date'].iloc[i].time() == datetime.time(14, 25):
            if pos == - 1:
                pos = 0
        if data['Date'].iloc[i].time() == datetime.time(14, 45):
            if len(position) > 0:
                #reset vị thế ngày đáo hạn
                if data['Date'].iloc[i].date() in expiration_date:
                    pos = 0

        position.append(pos)
    #mục đích cuối cùng vẫn là cột pos(position)
    data['pos'] = position
    return data


def ema_strategy(data, params=None):
    # 1. Pre-processing: Filter noise using your lowpass filter
    # params['t1'] is your filter alpha/coefficient
    if not params:
        params = {}
        
    w1 = params.get('w1', 20)
    w2 = params.get('w2', 50)
    # t1 = params.g
    # data['Close_filtered'] = pd.Series(lowpass_filter(data['Close'], params['t1']))
    
    # 2. Calculate Indicators
    # params['w1'] = 20, params['w2'] = 50
    data['EMA20'] = EMAIndicator(close=data['Close'], window=20).ema_indicator()
    data['EMA50'] = EMAIndicator(close=data['Close'], window=50).ema_indicator()
    
    expiration_date = read_expiration_date()
    
    pos = 0
    position = []
    
    for i in range(len(data)):
        if i < w2:
            position.append(0)
            continue
        ema20 = data['EMA20'].iloc[i]
        ema50 = data['EMA50'].iloc[i]
        current_time = data['Date'].iloc[i].time()
        current_date = data['Date'].iloc[i].date()

        # Logic: Enter/Exit based on Crossover
        if pos == 0:
            # Condition to enter LONG: EMA20 crosses above EMA50
            if ema20 > ema50:
                pos = 1
            # Condition to enter SHORT: EMA20 crosses below EMA50
            elif ema20 < ema50:
                pos = -1
        
        elif pos == 1:
            # Exit LONG if EMA20 drops back below EMA50
            if ema20 < ema50:
                pos = -1
                
        elif pos == -1:
            # Exit SHORT if EMA20 climbs back above EMA50
            if ema20 > ema50:
                pos = 1

        # --- Time-based & Expiration Rules ---
        # Close positions before market end
        # if current_time == datetime.time(14, 25):
        #     pos = 0
            
        # Reset position on expiration days at 14:45
        # if current_time == datetime.time(14, 45):
        if current_date in expiration_date:
            pos = 0

        position.append(pos)

    data['pos'] = position
    return data

# ------------ FROM SLIDE ----------------

def trend_following_strategy(data, params):
    """
    Trend Following Strategy
    Long: High(t) > High(t-k), High(t-k) > High(t-2k), Close(t-2k) > High(t-3k)
    Short: Low(t) < Low(t-k), Low(t-k) < Low(t-2k), Close(t-2k) < Low(t-3k)
    
    params: {'k': lookback period}
    """
    data = data.copy()
    k = params.get('k', 10)
    expiration_date = read_expiration_date()
    pos = 0
    position = []
    
    for i in range(len(data)):
        if i < 3 * k:  # Need enough data
            position.append(0)
            continue
            
        high_t = data['High'].iloc[i]
        high_t_k = data['High'].iloc[i - k]
        high_t_2k = data['High'].iloc[i - 2*k]
        high_t_3k = data['High'].iloc[i - 3*k]
        
        low_t = data['Low'].iloc[i]
        low_t_k = data['Low'].iloc[i - k]
        low_t_2k = data['Low'].iloc[i - 2*k]
        low_t_3k = data['Low'].iloc[i - 3*k]
        
        close_t_2k = data['Close'].iloc[i - 2*k]
        
        if pos == 0:
            # Long condition
            if high_t > high_t_k and high_t_k > high_t_2k and close_t_2k > high_t_3k:
                pos = 1
            # Short condition
            elif low_t < low_t_k and low_t_k < low_t_2k and close_t_2k < low_t_3k:
                pos = -1
        
        elif pos == 1:
            # Exit long if short condition appears
            if low_t < low_t_k and low_t_k < low_t_2k and close_t_2k < low_t_3k:
                pos = 0
        
        elif pos == -1:
            # Exit short if long condition appears
            if high_t > high_t_k and high_t_k > high_t_2k and close_t_2k > high_t_3k:
                pos = 0
        
        # Close position at 14:25
        if data['Date'].iloc[i].time() == datetime.time(14, 25):
            if pos == -1:
                pos = 0
        
        # Reset position at 14:45 on expiration date
        if data['Date'].iloc[i].time() == datetime.time(14, 45):
            if len(position) > 0 and data['Date'].iloc[i].date() in expiration_date:
                pos = 0
        
        position.append(pos)
    
    data['pos'] = position
    return data

def ma_crossover_strategy(data, params):
    import numpy as np

    data = data.copy()
    n = len(data)
    price_col = params.get('price_col', 'Close')
    expiration_date = read_expiration_date()

    # ── MA windows ────────────────────────────────────────────────────────────
    W1 = params.get('W1', 10)
    W2 = params.get('W2', 20)
    data['MA_short'] = data[price_col].rolling(window=W1).mean()
    data['MA_long']  = data[price_col].rolling(window=W2).mean()


    entry_z_long = params.get('entry_z_long', 1.32)
    exit_z = params.get('exit_z_long', 0.5)
    entry_z_short = params.get('entry_z_short', -1)
    threshold = params.get('threshold', 0.01)
    ma = data[price_col].rolling(window=252, min_periods=252).mean()
    sd = data[price_col].rolling(window=252, min_periods=252).std(ddof=0)
    z = (data[price_col] - ma) / sd
    data["zscore"] = z

    # ── State variables ───────────────────────────────────────────────────────
    pos            = 0
    entry_price    = np.nan
    entry_i        = None
    prev_ma_short = None
    prev_ma_long  = None
    position = []
    n = len(data)

    for i in range(n):
        ma_short = data['MA_short'].iloc[i]
        ma_long  = data['MA_long'].iloc[i]
        price_i = data[price_col].iloc[i]
        z_i = data['zscore'].iloc[i]
        # ── Golden / death cross detection ────────────────────────────────────
        golden_cross = (
            prev_ma_short is not None and
            prev_ma_long  is not None and
            prev_ma_short <= prev_ma_long and
            ma_short > ma_long
        )
        death_cross = (
            prev_ma_short is not None and
            prev_ma_long  is not None and
            prev_ma_short >= prev_ma_long and
            ma_short < ma_long
        )

        if pos == 0:
            if z_i >= entry_z_long:
                entry_price = price_i
                pos = 1
            elif z_i <= entry_z_short:
                entry_price = price_i
                pos = -1
        elif pos == 1:
            if price_i > entry_price * (1+threshold) and abs(z_i) <= exit_z:
                pos = 0
            elif price_i < entry_price * (1-threshold):
                pos = 0
        elif pos == -1:
            if price_i < entry_price * (1-1*threshold) and abs(z_i) <= exit_z:
                pos = 0
            elif price_i > entry_price * (1+threshold):
                pos = 0

        current_time = data['Date'].iloc[i]
        if hasattr(current_time, 'time'):
            if current_time.time() == datetime.time(14, 45):
                if pos != 0 and current_time.date() in expiration_date:
                    pos = 0

        position.append(pos)
        prev_ma_short = ma_short
        prev_ma_long  = ma_long

    data['pos'] = position
    return data

def ma_crossover_strategy_2(data, params):
    """
    Improved MA Crossover Strategy — no ML regime signal required.

    Uses a layered confluence of pure technical indicators drawn from
    regime_strategy_2 logic:
      • MA crossover (golden / death cross)            → primary trend signal
      • MACD (MA_short − MA_long)                     → momentum / bounce filter
      • MFI-14 (Money Flow Index)                     → volume-weighted momentum
      • ADX-14                                         → trend-strength gate
      • Z-score vs. rolling mean                       → mean-reversion guard
      • Donchian channel (rolling min/max)             → breakout / breakdown
      • ATR-14                                         → dynamic stop / take-profit
      • Swing-based actual_regime (peak/trough %)     → price-structure context
      • Hold-bar counter                               → max holding period
      • Expiration-date flat rule                      → risk management
    """
    import numpy as np

    data = data.copy()
    n = len(data)
    price_col = params.get('price_col', 'Close')
    expiration_date = read_expiration_date()

    # ── MA windows ────────────────────────────────────────────────────────────
    W1 = params.get('W1', 10)
    W2 = params.get('W2', 20)
    data['MA_short'] = data[price_col].rolling(window=W1).mean()
    data['MA_long']  = data[price_col].rolling(window=W2).mean()
    data['MACD']     = data['MA_short'] - data['MA_long']

    # ── Z-score (mean-reversion context) ─────────────────────────────────────
    lookback     = params.get('lookback', 252)
    y            = data[price_col].astype(float)
    rolling_mean = y.rolling(window=lookback, min_periods=lookback).mean()
    rolling_std  = y.rolling(window=lookback, min_periods=lookback).std(ddof=0)
    data['z']    = (y - rolling_mean) / rolling_std.replace(0, np.nan)

    # ── Donchian channel ──────────────────────────────────────────────────────
    donchian_window = params.get('donchian_window', 10)
    donchian_lower  = data[price_col].rolling(donchian_window - 1).min().shift(1)
    donchian_upper  = data[price_col].rolling(donchian_window - 1).max().shift(1)

    # ── ADX (trend strength) ──────────────────────────────────────────────────
    adx_period    = params.get('adx_period', 14)
    adx_threshold = params.get('adx_threshold', 22.0)
    adx_indicator = ADXIndicator(high=data['High'], low=data['Low'],
                                  close=data[price_col], window=adx_period)
    data['ADX'] = adx_indicator.adx()

    # ── ATR (dynamic stops) ───────────────────────────────────────────────────
    atr_period = params.get('atr_period', 14)
    high_low    = data['High'] - data['Low']
    high_prev   = (data['High'] - data[price_col].shift(1)).abs()
    low_prev    = (data['Low']  - data[price_col].shift(1)).abs()
    true_range  = pd.concat([high_low, high_prev, low_prev], axis=1).max(axis=1)
    data['ATR'] = true_range.rolling(window=atr_period).mean()

    # ── MFI ───────────────────────────────────────────────────────────────────
    mfi_window = params.get('mfi_window', 14)
    mfi_series = MFIIndicator(
        high=data['High'], low=data['Low'],
        close=data[price_col], volume=data['Volume'],
        window=mfi_window
    ).money_flow_index()
    data['MFI'] = mfi_series

    # ── Tunable thresholds ────────────────────────────────────────────────────
    threshold       = params.get('threshold',       0.01)   # base pct move
    atr_sl_mult     = params.get('atr_sl_mult',     1.5)    # ATR stop-loss multiplier
    atr_tp_mult     = params.get('atr_tp_mult',     2.5)    # ATR take-profit multiplier
    mfi_long_enter  = params.get('mfi_long_enter',  55.0)   # MFI > x → bullish
    mfi_short_enter = params.get('mfi_short_enter', 45.0)   # MFI < x → bearish
    mfi_long_exit   = params.get('mfi_long_exit',   40.0)
    mfi_short_exit  = params.get('mfi_short_exit',  60.0)
    z_max_long      = params.get('z_max_long',       1.5)   # don't buy if z too high
    z_min_short     = params.get('z_min_short',     -1.5)   # don't short if z too low
    macd_long_ratio = params.get('macd_long_ratio', -0.02)  # MACD/price for bounce long
    macd_flip_ratio = params.get('macd_flip_ratio', -0.02)  # MACD/price to flip short→long
    swing_threshold = params.get('swing_threshold',  0.05)  # 5 % swing for actual_regime
    donchian_z_max  = params.get('donchian_z_max',   0.5)   # |z| to exit donchian short
    max_hold        = params.get('max_hold',          60)    # bars, cap longest trades
    golden_cross_confirm = params.get('golden_cross_confirm', 1.01)

    # ── State variables ───────────────────────────────────────────────────────
    pos            = 0
    entry_price    = np.nan
    entry_i        = None
    hold_bar       = 0
    prev_pos       = 0
    position       = []

    prev_ma_short  = None
    prev_ma_long   = None

    actual_regime  = 0
    peak_p         = float(data[price_col].iloc[0])
    trough_p       = float(data[price_col].iloc[0])
    bars_since_peak = 0
    bars_since_peak_max = params.get('bars_since_peak_max', 10)

    prev_long_profit  = 0.0
    prev_short_profit = 0.0
    long_by_bounce    = False      # entered long on MACD bounce
    short_by_donchian = False      # entered short on Donchian break

    for i in range(n):
        price_i = float(data[price_col].iloc[i])

        # Guard: wait until all indicators are warm
        if i < max(W2, lookback, adx_period + 1, atr_period + 1, mfi_window + 1):
            position.append(0)
            prev_ma_short = data['MA_short'].iloc[i]
            prev_ma_long  = data['MA_long'].iloc[i]
            continue

        ma_short = data['MA_short'].iloc[i]
        ma_long  = data['MA_long'].iloc[i]
        macd_i   = data['MACD'].iloc[i]
        z_i      = data['z'].iloc[i]
        adx_i    = data['ADX'].iloc[i]
        atr_i    = data['ATR'].iloc[i]
        mfi_i    = data['MFI'].iloc[i]
        d_lower  = donchian_lower.iloc[i]
        d_upper  = donchian_upper.iloc[i]
        price_i  = float(data[price_col].iloc[i])

        # ── Peak / trough update (swing-based actual_regime, no ML) ──────────
        if price_i > peak_p:
            peak_p = price_i
            bars_since_peak = 0
        else:
            bars_since_peak += 1
        if price_i < trough_p:
            trough_p = price_i

        if actual_regime >= 0 and price_i <= peak_p * (1 - swing_threshold):
            actual_regime = -1
            trough_p = price_i
        elif actual_regime <= 0 and price_i >= trough_p * (1 + swing_threshold):
            actual_regime = 1
            peak_p = price_i

        # ── Golden / death cross detection ────────────────────────────────────
        golden_cross = (
            prev_ma_short is not None and
            prev_ma_long  is not None and
            prev_ma_short <= prev_ma_long and
            ma_short > ma_long
        )
        death_cross = (
            prev_ma_short is not None and
            prev_ma_long  is not None and
            prev_ma_short >= prev_ma_long and
            ma_short < ma_long
        )

        # ── Entry logic ───────────────────────────────────────────────────────
        if pos == 0:
            sl = atr_i * atr_sl_mult if np.isfinite(atr_i) else price_i * threshold

            # ① Golden cross + ADX confirms trend + MFI bullish + z not extreme
            if (golden_cross and
                    adx_i > adx_threshold and
                    mfi_i > mfi_long_enter and
                    z_i < z_max_long):
                pos = 1
                entry_price = price_i
                entry_i = i
                long_by_bounce = False

            # ② MACD deeply negative → mean-reversion bounce long
            elif (actual_regime >= 0 and
                    np.isfinite(macd_i) and
                    macd_i / price_i <= macd_long_ratio and
                    mfi_i > mfi_long_enter):
                pos = 1
                entry_price = price_i
                entry_i = i
                long_by_bounce = True

            # ③ Golden cross in oversold zone (z low) even without ADX
            elif (golden_cross and
                    z_i < 0 and
                    data[price_col].iloc[i - 2] > data[price_col].iloc[i - 1] * golden_cross_confirm):
                pos = 1
                entry_price = price_i
                entry_i = i
                long_by_bounce = True

            # ④ Death cross + ADX + MFI bearish + z not extreme low
            elif (death_cross and
                    adx_i > adx_threshold and
                    mfi_i < mfi_short_enter and
                    z_i > z_min_short):
                pos = -1
                entry_price = price_i
                entry_i = i
                short_by_donchian = False

            # ⑤ Donchian lower-band breakdown (actual downtrend confirmed)
            elif (actual_regime == -1 and
                    np.isfinite(d_lower) and
                    price_i < d_lower and
                    z_i > z_min_short and
                    prev_long_profit > 0):
                pos = -1
                entry_price = price_i
                entry_i = i
                short_by_donchian = True

            # ⑥ Donchian upper-band breakout after prior long loss → fade rally
            elif (prev_long_profit < 0 and
                    np.isfinite(d_upper) and
                    price_i > d_upper and
                    price_i > trough_p * (1 + swing_threshold) and
                    price_i > d_lower * 1.02):
                pos = -1
                entry_price = price_i
                entry_i = i
                short_by_donchian = True

            # ⑦ Death cross near recent peak (bearish exhaustion) after long loss
            elif (prev_long_profit < 0 and
                    bars_since_peak <= bars_since_peak_max and
                    price_i > peak_p * 0.99 and
                    death_cross):
                pos = -1
                entry_price = price_i
                entry_i = i
                short_by_donchian = False

        # ── Exit long ─────────────────────────────────────────────────────────
        elif pos == 1:
            atr_i_safe = atr_i if np.isfinite(atr_i) and atr_i > 0 else price_i * threshold
            tp = entry_price + atr_tp_mult * atr_i_safe
            sl = entry_price - atr_sl_mult * atr_i_safe

            if long_by_bounce:
                # Tight take-profit / stop for bounce longs
                if price_i >= tp:
                    pos = 0
                    prev_long_profit = price_i - entry_price
                    long_by_bounce = False
                elif price_i <= sl:
                    pos = 0
                    prev_long_profit = price_i - entry_price
                    long_by_bounce = False
                elif hold_bar >= max_hold:
                    pos = 0
                    prev_long_profit = price_i - entry_price
                    long_by_bounce = False
            else:
                # Trend-following long: flip when death cross + momentum wanes
                if death_cross and mfi_i < mfi_long_exit:
                    pos = -1                          # immediate crossover flip
                    prev_long_profit = price_i - entry_price
                elif price_i >= tp:
                    # Take profit, then wait on sideline
                    pos = 0
                    prev_long_profit = price_i - entry_price
                elif price_i <= sl:
                    pos = 0
                    prev_long_profit = price_i - entry_price
                elif hold_bar >= max_hold:
                    pos = 0
                    prev_long_profit = price_i - entry_price

        # ── Exit short ────────────────────────────────────────────────────────
        elif pos == -1:
            atr_i_safe = atr_i if np.isfinite(atr_i) and atr_i > 0 else price_i * threshold
            sl_short = entry_price + atr_sl_mult * atr_i_safe
            tp_short = entry_price - atr_tp_mult * atr_i_safe

            if short_by_donchian:
                # Donchian short: exit if price recovers above Donchian upper or z cools
                if (np.isfinite(d_upper) and price_i > d_upper and
                        abs(z_i) <= donchian_z_max):
                    pos = 0
                    short_by_donchian = False
                    prev_short_profit = entry_price - price_i
                elif price_i <= tp_short:
                    pos = 0
                    short_by_donchian = False
                    prev_short_profit = entry_price - price_i
                elif price_i >= sl_short:
                    pos = 0
                    short_by_donchian = False
                    prev_short_profit = entry_price - price_i
                elif hold_bar >= max_hold:
                    pos = 0
                    short_by_donchian = False
                    prev_short_profit = entry_price - price_i
            else:
                # MA-crossover short
                # Flip to long on golden cross + MACD reversal
                if (golden_cross and
                        np.isfinite(macd_i) and
                        macd_i / price_i <= macd_flip_ratio):
                    pos = 1
                    entry_price = price_i
                    entry_i = i
                    long_by_bounce = True
                    prev_short_profit = entry_price - price_i
                elif golden_cross and mfi_i > mfi_short_exit:
                    pos = 1
                    entry_price = price_i
                    entry_i = i
                    long_by_bounce = False
                    prev_short_profit = entry_price - price_i
                elif price_i <= tp_short:
                    pos = 0
                    prev_short_profit = entry_price - price_i
                elif price_i >= sl_short:
                    pos = 0
                    prev_short_profit = entry_price - price_i
                elif hold_bar >= max_hold:
                    pos = 0
                    prev_short_profit = entry_price - price_i

        # ── Expiration rules ──────────────────────────────────────────────────
        current_time = data['Date'].iloc[i]
        if hasattr(current_time, 'time'):
            if current_time.time() == datetime.time(14, 45):
                if pos != 0 and current_time.date() in expiration_date:
                    pos = 0

        # ── End-of-bar bookkeeping ────────────────────────────────────────────
        prev_ma_short = ma_short
        prev_ma_long  = ma_long
        hold_bar = hold_bar + 1 if prev_pos == pos else 0
        prev_pos = pos
        position.append(pos)

    data['pos'] = position
    return data


def adx_strategy(data, params):
    """
    ADX as supportive condition
    ADX > Threshold: trending market (normally 25)
    ADX < Threshold: not trending market
    
    Combined with MA crossover for entry signals
    
    params: {'adx_period': ADX period, 'adx_threshold': ADX threshold, 
             'W1': short MA, 'W2': long MA}
    """
    data = data.copy()
    adx_period = params.get('adx_period', 14)
    adx_threshold = params.get('adx_threshold', 25)
    W1 = params.get('W1', 10)
    W2 = params.get('W2', 20)
    
    expiration_date = read_expiration_date()
    
    # Calculate ADX
    adx_indicator = ADXIndicator(high=data['High'], low=data['Low'], 
                                   close=data['Close'], window=adx_period)
    data['ADX'] = adx_indicator.adx()
    
    # Calculate moving averages
    data['MA_short'] = data['Close'].rolling(window=W1).mean()
    data['MA_long'] = data['Close'].rolling(window=W2).mean()
    
    pos = 0
    position = []
    prev_ma_short = None
    prev_ma_long = None
    
    for i in range(len(data)):
        if i < max(adx_period, W2):
            position.append(0)
            continue
        
        adx = data['ADX'].iloc[i]
        ma_short = data['MA_short'].iloc[i]
        ma_long = data['MA_long'].iloc[i]
        
        # Only trade in trending market
        if adx > adx_threshold:
            if prev_ma_short is not None and prev_ma_long is not None:
                if pos == 0 or pos == -1:
                    # Long: short MA crosses above long MA in trending market
                    if prev_ma_short <= prev_ma_long and ma_short > ma_long:
                        pos = 1
                
                if pos == 0 or pos == 1:
                    # Short: short MA crosses below long MA in trending market
                    if prev_ma_short >= prev_ma_long and ma_short < ma_long:
                        pos = -1
        else:
            # Exit positions in non-trending market
            if pos != 0:
                pos = 0
        
        prev_ma_short = ma_short
        prev_ma_long = ma_long
        
        # Close position at 14:25
        if data['Date'].iloc[i].time() == datetime.time(14, 25):
            if pos == -1:
                pos = 0
        
        # Reset position at 14:45 on expiration date
        if data['Date'].iloc[i].time() == datetime.time(14, 45):
            if len(position) > 0 and data['Date'].iloc[i].date() in expiration_date:
                pos = 0
        
        position.append(pos)
    
    data['pos'] = position
    return data

def strategy_sar(data: pd.DataFrame, params=None):
    if params is None:
        params = {}
        
    expiration_date = read_expiration_date()
    
    threshold = params.get("threshold", 0.01)
    price_col = params.get("price_col", "Close")
    initial_af = params.get("initial_af", 0.02)
    step_af = params.get("step_af", 0.02)
    end_af = params.get("end_af", 0.2)
    
    df = data.copy()
    n = len(df)
    
    df['trend'] = 0
    df['sar'] = 0.0
    df['real_sar'] = 0.0
    df['ep'] = 0.0
    df['af'] = 0.0
    
    if n > 1:
        df.loc[1, 'trend'] = 1 if df[price_col].iloc[1] > df[price_col].iloc[0] else -1
        df.loc[1, 'sar'] = df['Low'].iloc[0] if df.loc[1, 'trend'] > 0 else df['High'].iloc[0]
        df.loc[1, 'real_sar'] = df.loc[1, 'sar']
        df.loc[1, 'ep'] = df['High'].iloc[1] if df.loc[1, 'trend'] > 0 else df['Low'].iloc[1]
        df.loc[1, 'af'] = initial_af
        
    for i in range(2, n):
        # Calculate SAR for current period
        temp_sar = df['sar'].iloc[i-1] + df['af'].iloc[i-1] * (df['ep'].iloc[i-1] - df['sar'].iloc[i-1])
        
        # Trend switching and SAR constraints
        if df['trend'].iloc[i-1] < 0: # Previous Downward Trend
            curr_sar = max(temp_sar, df['High'].iloc[i-1], df['High'].iloc[i-2])
            new_trend = 1 if curr_sar < df['High'].iloc[i] else df['trend'].iloc[i-1] - 1
        else: # Previous Upward Trend
            curr_sar = min(temp_sar, df['Low'].iloc[i-1], df['Low'].iloc[i-2])
            new_trend = -1 if curr_sar > df['Low'].iloc[i] else df['trend'].iloc[i-1] + 1
        
        df.at[i, 'sar'] = curr_sar
        df.at[i, 'trend'] = new_trend
        
        # Extreme Point (EP) update
        if new_trend < 0:
            new_ep = min(df['Low'].iloc[i], df['ep'].iloc[i-1]) if new_trend != -1 else df['Low'].iloc[i]
        else:
            new_ep = max(df['High'].iloc[i], df['ep'].iloc[i-1]) if new_trend != 1 else df['High'].iloc[i]
        df.at[i, 'ep'] = new_ep
        
        # Acceleration Factor (AF) update
        if abs(new_trend) == 1:
            df.at[i, 'real_sar'] = df['ep'].iloc[i-1] # Reset on switch
            df.at[i, 'af'] = initial_af
        else:
            df.at[i, 'real_sar'] = curr_sar
            if new_ep == df['ep'].iloc[i-1]:
                df.at[i, 'af'] = df['af'].iloc[i-1]
            else:
                df.at[i, 'af'] = min(end_af, df['af'].iloc[i-1] + step_af)

    # --- 3. Trading Strategy Loop ---
    position = []
    pos = 0
    entry_price = np.nan
    expiration_date = params.get("expiration_dates", []) # Assume passed via params
    
    # Pre-fetch values for performance
    real_sar_vals = df['real_sar'].values
    price_vals = df[price_col].values
    # regime_vals = df['regime_pred'].values if 'regime_pred' in df.columns else np.ones(n)
    date_vals = df['Date'] if 'Date' in df.columns else df.index

    for i in range(n):
        price_i = price_vals[i]
        sar_i = real_sar_vals[i]
        # regime_i = regime_vals[i]
        
        # Logic: Long if Price > SAR, Short if Price < SAR
        # We combine this with your regime and threshold logic
        if pos == 0:
            if price_i > sar_i:
                # if regime_i == 1:
                    pos = 1
                    entry_price = price_i
            elif price_i < sar_i:
                pos = -1
                entry_price = price_i
                
        elif pos == 1:
            # Exit long if SAR flips or threshold/regime conditions met
            if price_i < sar_i:
                pos = 0
                
        elif pos == -1:
            # Exit short if SAR flips or price hits stop threshold
            if price_i > sar_i:
                pos = 0

        # --- Expiration Date Handling ---
        # try:
        current_time = date_vals[i]
        if hasattr(current_time, 'time') and current_time.time() == datetime.time(14, 45):
            if pos != 0 and current_time.date() in expiration_date:
                pos = 0
        # except:
        #     pass
            
        position.append(pos)
        
    df['pos'] = position
    return df
    
def smma_vectorized(series, n):
    output = np.zeros(len(series))
    output[0] = series[0]
    for i in range(1, len(series)):
        output[i] = (output[i-1] * (n - 1) + series[i]) / n
    return output

def rsi_strategy(data: pd.DataFrame, params=None):
    if params is None:
        params = {}
    
    df = data.copy()
    n_len = len(df)
    price_col = params.get("price_col", "Close")
    rsi_window = params.get("rsi_window", 14)
    
    # Overbought/Oversold Thresholds
    upper_bound = params.get("upper_bound", 70)
    lower_bound = params.get("lower_bound", 30)
    
    # Pattern Recognition Parameters
    period = params.get("pattern_period", 25)
    delta = params.get("delta", 0.2)
    head_mult = params.get("head_multiplier", 1.1)
    shoulder_mult = params.get("shoulder_multiplier", 1.1)
    
    # Exit Parameters
    exit_days_limit = params.get("exit_days", 5)
    exit_rsi_delta = params.get("exit_rsi_delta", 4)
    
    # --- 2. RSI Calculation (SMMA Method) ---
    delta_price = df[price_col].diff()
    up = np.where(delta_price > 0, delta_price, 0)
    down = np.where(delta_price < 0, -delta_price, 0)
    
    # Ensure we don't divide by zero
    rs_up = smma_vectorized(up[1:], rsi_window)
    rs_down = smma_vectorized(down[1:], rsi_window)
    rs = np.divide(rs_up, rs_down, out=np.zeros_like(rs_up), where=rs_down!=0)
    
    df['rsi'] = 0.0
    df.iloc[rsi_window:, df.columns.get_loc('rsi')] = 100 - (100 / (1 + rs[rsi_window-1:]))

    # --- 3. Strategy Loop ---
    position = []
    pos = 0
    counter = 0
    entry_rsi = 0.0
    expiration_date = read_expiration_date()
    
    prices = df[price_col].values
    rsi_vals = df['rsi'].values
    
    for i in range(n_len):
        if i < (period + rsi_window):
            position.append(0)
            continue
            
        moveon = False
        
        # --- ENTRY LOGIC ---
        if pos == 0:
            # A. Simple Mean Reversion (Overbought/Oversold)
            if rsi_vals[i] < lower_bound:
                pos = 1
                entry_rsi = rsi_vals[i]
            elif rsi_vals[i] > upper_bound:
                pos = -1
                entry_rsi = rsi_vals[i]
            
            # B. RSI Head-and-Shoulders Pattern (Short Entry)
            # else:
            #     # Find Head (j)
            #     lookback_slice = prices[i-period:i]
            #     j_idx = np.argmax(lookback_slice) + (i - period)
                
            #     if abs(prices[j_idx] - prices[i]) > (head_mult * delta):
            #         bottom_val = prices[i]
                    
            #         # Search for Node K (between j and i)
            #         for k in range(j_idx, i):
            #             if abs(prices[k] - bottom_val) < delta:
            #                 # Search for Node L (left of j)
            #                 for l in range(j_idx, i-period, -1):
            #                     if abs(prices[l] - bottom_val) < delta:
            #                         # Search for Node M (left of l)
            #                         for m in range(i-period, l):
            #                             if abs(prices[m] - bottom_val) < delta:
            #                                 # Validate Shoulder Node N
            #                                 shoulder_slice = prices[m:l]
            #                                 n_idx = np.argmax(shoulder_slice) + m
            #                                 if (prices[n_idx] - bottom_val > shoulder_mult * delta) and \
            #                                    (prices[j_idx] - prices[n_idx] > shoulder_mult * delta):
            #                                     pos = -1 # Pattern signals top
            #                                     entry_rsi = rsi_vals[i]
            #                                     break
        
        # --- EXIT LOGIC ---
        else:
            counter += 1
            # Time-based exit or RSI reversal exit
            if (abs(rsi_vals[i] - entry_rsi) > exit_rsi_delta) or (counter >= exit_days_limit):
                pos = 0
                counter = 0
                entry_rsi = 0

        # --- Expiration & Dates ---
        if 'Date' in df.columns:
            curr_dt = df['Date'].iloc[i]
            if curr_dt.time() == datetime.time(14, 45):
                if pos != 0 and curr_dt.date() in expiration_date:
                    pos = 0

        position.append(pos)

    df['pos'] = position
    return df

def calculate_fisher_transform(data: pd.DataFrame, period: int = 10):
    # 1. Corrected Average Price (Equation 3)
    # Your previous code had a typo in parentheses: (High + Low / 2)
    avg_price = (data['High'] + data['Low']) / 2 # [cite: 142, 227]
    
    p_max = avg_price.rolling(window=period).max()
    p_min = avg_price.rolling(window=period).min()
    
    # Coefficients from the paper's MQL/Pine Script logic
    # 0.33 * 2 equals 0.66, beta is 0.5, delta is 0.67
    alpha = 0.33 * 2 # 
    beta = 0.5       # 
    delta = 0.67     # 
    
    n = len(data)
    value = np.zeros(n)
    fisher = np.zeros(n)
    
    for i in range(1, n):
        if i < period:
            continue
            
        # 2. Prevent Division by Zero
        # If price hasn't moved, the denominator is zero. 
        diff = p_max.iloc[i] - p_min.iloc[i]
        if diff == 0:
            raw_value = 0 + delta * value[i-1]
        else:
            # Equation 4: Price transformation to the [-1, 1] interval
            raw_value = alpha * ((avg_price.iloc[i] - p_min.iloc[i]) / diff - beta) + \
                        delta * value[i-1] # [cite: 146, 228]
        
        # 3. Strict Clipping (Equation 1/228)
        # We must stay away from 1 and -1 to avoid log(0) or log(inf)
        value[i] = max(min(raw_value, 0.999), -0.999) # [cite: 228]
        
        # 4. Fisher Calculation with Smoothing
        # Source uses 0.5 for the current log and 0.5 for the last Fisher value
        current_log = 0.5 * np.log((1 + value[i]) / (1 - value[i])) # 
        fisher[i] = current_log + 0.5 * fisher[i-1] # [cite: 228]
        
    return pd.Series(fisher, index=data.index)

def calculate_pcy(data: pd.DataFrame, period: int = 14):
    avg_price = (data['High'] + data['Low']) / 2
    
    ma = avg_price.rolling(window=period).mean()
    
    raw_pcy = avg_price - ma
    
    rolling_std = raw_pcy.rolling(window=period).std()
    
    pcy = raw_pcy / rolling_std
    
    return pcy.fillna(0)

def fisher_transform_strategy(data: pd.DataFrame, params=None):
    if params is None:
        params ={
            'xi': 0.10,
            'rho': 0.50,
            'phi': 5.0,
            'threshold': 0.01,
            'use_cyclicality': True,
            'fisher_period': 10,
        }
        
    df = data.copy()
    n = len(df)
    
    fisher_period = params.get('fisher_period', 14)
    pcy_period = params.get('pcy_period', 14)
    df['fisher'] = calculate_fisher_transform(df, period=fisher_period)
    # df['fisher'] = df['fisher_14']
    df['pcy'] = calculate_pcy(df, period=pcy_period)
    fisher = df['fisher'].astype(float)
    pcy = df['pcy'].astype(float) if 'pcy' in df.columns else pd.Series(0, index=df.index)
    price = df['Close'].astype(float)
    
    position = []
    pos = 0
    entry_price = 0.0
    
    # Extract params
    xi = params.get('xi', 0.10)
    rho = params.get('rho', 0.50)
    phi = params.get('phi', 5.0)
    threshold = params.get('threshold', 0.01)
    use_cyclicality = params.get('use_cyclicality', True)
    
    for i in range(n):
        if i < fisher_period+2:
            position.append(0)
            continue
        # Fisher values
        f_i = fisher.values[i]
        f_prev1 = fisher.values[i-1] if i > 0 else np.nan
        f_prev2 = fisher.values[i-2] if i > 1 else np.nan
        
        # PCY values
        pcy_i = pcy.values[i]
        pcy_prev1 = pcy.values[i-1] if i > 0 else np.nan
        pcy_prev2 = pcy.values[i-2] if i > 1 else np.nan
        
        # 1. Fisher Buy Signal (Equation 6) [cite: 264]
        # Gradient increase + Rho interval check
        is_fisher_buy = (f_i > f_prev1 + xi) and (f_prev1 > f_prev2 + xi) and (f_i > -rho) and (f_i < rho)
        
        # 2. Fisher Zero-Crossing Buy Signal (Equation 8) 
        # Crosses 0 ascending + Rho interval check
        is_zero_cross_buy = (f_i > 0) and (f_prev1 < 0) and (f_i > -rho) and (f_i < rho)
        
        # 3. Fisher Cyclicality Buy Signal (Equation 9) [cite: 294]
        # Fisher logic + PCY ascending + PCY Trust Interval check [-phi, phi]
        is_cyclicality_buy = False
        if use_cyclicality:
            is_cyclicality_buy = (is_fisher_buy and 
                                (pcy_i > pcy_prev1) and (pcy_prev1 > pcy_prev2) and 
                                (pcy_i > -phi) and (pcy_i < phi))

        # --- Position Management ---
        if pos == 0:
            # Open Long [cite: 283, 294]
            if is_fisher_buy or is_zero_cross_buy or is_cyclicality_buy:
                pos = 1
                entry_price = price.values[i]
                
        elif pos == 1:
            # 1. Exit on fixed target (simplified from the paper's target of 10 points) [cite: 335]
            if price.values[i] >= entry_price * (1 + threshold):
                pos = 0
            
            # 2. Exit on Fisher Sell Signal (Equation 8 - Crosses 0 descending) 
            # Or Sell Signal (Equation 7 - Descending interval) [cite: 272]
            is_zero_cross_sell = (f_i < 0) and (f_prev1 > 0) and (f_i > -rho) and (f_i < rho)
            is_fisher_sell = (f_i < f_prev1 - xi) and (f_prev1 < f_prev2 - xi) and (f_i > -rho) and (f_i < rho)
            
            if is_zero_cross_sell or is_fisher_sell:
                pos = 0

        position.append(pos)

    df['pos'] = position
    return df


def optimize_parameter(strategy_func, data, params_to_optimize, test_values, base_params, fee=0.3, verbose=True):
    """
    Optimize one or multiple parameters for a given strategy function by testing
    different value combinations, using Profit_per_year() from F4.BacktestInformation
    as metric.
    
    Parameters:
    -----------
    strategy_func : callable
        Hàm strategy nhận (data, params) và trả về DataFrame có cột 'Date', 'pos', 'Close'.

    data : pd.DataFrame
        Dữ liệu input cho strategy.

    params_to_optimize : str or list of str
        Single parameter name or list of parameter names to optimize
        Examples: 
        - 'entry_z_long'
        - ['entry_z_long', 'entry_z_short']
    
    test_values : list or list of lists
        Values to test for the parameter(s)
        Examples:
        - [0.5, 1.0, 1.5] for single parameter
        - [[0.5, 1.0, 1.5], [-1.0, -1.5, -2.0]] for multiple parameters
    
    base_params : dict
        Dictionary chứa các tham số cố định khác (làm “default”), sẽ được
        copy rồi override bởi các giá trị trong test_values.
        
    Returns:
    --------
    dict with:
        - 'best_params': Complete parameter dict with best values
        - 'best_metrics': Performance metrics for best combination
        - 'results': DataFrame with all test results
    """
    
    # Handle single parameter vs multiple parameters
    if isinstance(params_to_optimize, str):
        params_to_optimize = [params_to_optimize]
        test_values = [test_values]
    
    # Validate inputs
    if len(params_to_optimize) != len(test_values):
        raise ValueError("Number of parameters must match number of value lists")
    
    print("\n" + "=" * 80)
    print("PARAMETER OPTIMIZATION")
    print("=" * 80)
    print(f"Optimizing parameters: {params_to_optimize}")
    print(f"Base params: {base_params}")
    print("=" * 80)
    
    # Generate all combinations
    from itertools import product
    combinations = list(product(*test_values))
    
    print(f"Testing {len(combinations)} combinations...\n")
    
    results = []
    best_profit_per_year = -np.inf
    best_params_full = None
    
    for i, combo in enumerate(combinations, 1):
        # Create test params
        test_params = base_params.copy()
        for param_name, param_value in zip(params_to_optimize, combo):
            test_params[param_name] = param_value
        
        # Display current test
        param_str = ", ".join([f"{name}={val}" for name, val in zip(params_to_optimize, combo)])
        
        try:
            # Run strategy (generic)
            result_df = strategy_func(data.copy(), params=test_params)

            # Backtest and compute Profit_per_year metric
            backtestInfo = BacktestInformation(result_df['Date'], result_df['pos'], result_df['Close'], fee=fee)
            current_profit_per_year = float(backtestInfo.Profit_per_year())

            # Store results
            results.append({
                **test_params,
                'profit_per_year': current_profit_per_year,
            })

            if verbose:
                print(f"[{i:>3}/{len(combinations)}] {param_str:<40} -> Profit/year: {current_profit_per_year:.2f}")

            # Update best if better
            if current_profit_per_year > best_profit_per_year:
                best_profit_per_year = current_profit_per_year
                best_params_full = test_params.copy()

        except Exception as e:
            if verbose:
                print(f"[{i:>3}/{len(combinations)}] {param_str:<40} -> ERROR: {str(e)}")
            results.append({
                **test_params,
                'profit_per_year': np.nan,
            })

    # Build results DataFrame sorted by Profit_per_year
    results_df = pd.DataFrame(results)
    if not results_df.empty:
        results_df = results_df.sort_values('profit_per_year', ascending=False)

    return {
        'best_params': best_params_full,
        'best_profit_per_year': best_profit_per_year,
        'results': results_df,
    }

def _minmax_normalise(df: pd.DataFrame, window: int = 200) -> pd.DataFrame:
    # out = df.copy()
    # for col in out.columns:
    #     mn, mx = out[col].min(), out[col].max()
    #     rng = mx - mn
    #     out[col] = (out[col] - mn) / rng if rng > 1e-12 else 0.0
    # return out
    # Lấy Min và Max trong quá khứ (Rolling)
    roll_min = df.rolling(window=window, min_periods=1).min()
    roll_max = df.rolling(window=window, min_periods=1).max()
    
    # Tránh chia cho 0 nếu max == min
    denom = roll_max - roll_min
    denom[denom == 0] = 1.0
    
    return (df - roll_min) / denom

def williams_strategy(data, params=None):
    """
    Implements the GP rule: IF ta_WilliamsR_14 > 0.5 THEN Long(+1) ELSE Short(-1).

    Uses compute_ta_indicators() from genetic.py so that the WilliamsR_14 values
    are normalised with the exact same rolling min-max (window=200, quantile clip)
    that the GP model was trained on.  The threshold 0.5 matches GPTree.predict()
    which checks: condition.evaluate() > 0.5.

    The strategy is always in the market (±1), consistent with the GP tree which
    never returns 0.
    """
    if params is None:
        params = {}

    df = data.copy()
    expiration_date = read_expiration_date()

    # ── Compute TA indicators using the same pipeline as genetic.py ──────────
    ta = compute_ta_indicators(df)          # rolling min-max normalised, window=200
    williams_r = ta["WilliamsR_14"]        # values in [0, 1] after normalisation

    # ── GP rule: WilliamsR_14 > 0.5  →  Long(+1), else Short(-1) ───────────
    # Always in market; no flat position (matches GP tree behaviour).
    pos = 0
    position = []
    hold_bar = 0
    max_hold_bar = 10
    prev_pos = None
    for i in range(len(data)):
        if pos == 0:
            if williams_r.iloc[i] > 0.5:
                pos = 1
            else:
                pos = -1
        elif pos == 1:
            if williams_r.iloc[i] < 0.5:
                pos = 0
        elif pos == -1:
            if williams_r.iloc[i] > 0.5:
                pos = 0
        if data['Date'].iloc[i].time() == datetime.time(14, 45):
            if pos != 0 and data['Date'].iloc[i].date() in expiration_date:
                pos = 0
        if prev_pos and prev_pos == pos:
            hold_bar += 1
        else:
            hold_bar = 0
        prev_pos = pos
        position.append(pos)

    

    df["WilliamsR_14_norm"] = williams_r
    df["pos"] = position
    return df


def bb_atr_breakout_strategy(data: pd.DataFrame, params=None):
    """
    Volatility-Driven Bollinger Band Breakout Strategy
    ====================================================
    Based on the PyQuantLab blog: "Volatility-Driven Breakouts: Scaling Ethereum Strategy Logic"

    Entry Logic
    -----------
    Long  : Close > Upper BB  AND  ATR has risen over the last `atr_diff_period` bars
    Short : Close < Lower BB  AND  ATR has risen over the last `atr_diff_period` bars

    Exit Logic (checked bar-by-bar inside the trade)
    -------------------------------------------------
    Stop Loss  : pct_sl × entry price  (percentage distance from entry)
    Take Profit: pct_tp × entry price  (percentage distance from entry)
    Time Exit  : Forced flat after `max_hold` bars if neither SL/TP is triggered

    Costs
    -----
    fee + slip applied symmetrically on both entry and exit.
    Long  entry pays  mid × (1 + cost); exit receives mid × (1 - cost).
    Short entry receives mid × (1 - cost); exit pays  mid × (1 + cost).

    Parameters (via `params` dict)
    ------------------------------
    bb_period       : Bollinger Band lookback window           (default 7)
    bb_std          : Std-dev multiplier for BB width          (default 1.0)
    atr_period      : ATR lookback window                      (default 7)
    atr_diff_period : Bars over which ATR must have risen      (default 3)
    pct_sl_long     : Stop-loss % of entry price – long        (default 0.01)
    pct_sl_short    : Stop-loss % of entry price – short       (default 0.01)
    pct_tp_long     : Take-profit % of entry price – long      (default 0.03)
    pct_tp_short    : Take-profit % of entry price – short     (default 0.03)
    pct_revert      : Max favourable pct-change from entry     (default 0.002)
                      If close is on the profitable side of entry but within
                      this distance, the trade is closed (false-breakout guard).
                      E.g. 0.002 → exit long when 0 < (close−entry)/entry ≤ 0.2 %.
                      Set to 0 to disable.
    max_hold        : Maximum bars to hold a trade             (default 7)
    fee             : Exchange/broker fee per side             (default 0.001)
    slip            : Slippage per side                        (default 0.0005)
    price_col       : Column name for close prices             (default "Close")

    Returns
    -------
    pd.DataFrame : copy of `data` with additional columns:
        bb_upper, bb_mid, bb_lower, atr_bb, pos
    """
    if params is None:
        params = {}

    df = data.copy()
    n  = len(df)

    # ── Parameters ────────────────────────────────────────────────────────────
    bb_period       = int(params.get("bb_period",       7))
    bb_std          =     params.get("bb_std",           1.0)
    atr_period      = int(params.get("atr_period",       7))
    atr_diff_period = int(params.get("atr_diff_period",  3))
    pct_sl_long     =     params.get("pct_sl_long",      params.get("pct_sl", 0.01))  # SL % of entry price – long
    pct_sl_short    =     params.get("pct_sl_short",     params.get("pct_sl", 0.01))  # SL % of entry price – short
    pct_tp_long     =     params.get("pct_tp_long",      params.get("pct_tp", 0.03))  # TP % of entry price – long
    pct_tp_short    =     params.get("pct_tp_short",     params.get("pct_tp", 0.03))  # TP % of entry price – short
    pct_revert      =     params.get("pct_revert",       0.02)  # false-breakout reversion guard
    max_hold        = int(params.get("max_hold",         7))
    chop_period     = int(params.get("chop_period",      14))   
    chop_threshold  =     params.get("chop_threshold",   38.2)  
    
    # fee             =     params.get("fee",              0.001)
    # slip            =     params.get("slip",             0.0005)
    price_col       =     params.get("price_col",        "Close")
    # cost            = fee + slip          # total half-cost per side

    expiration_date = read_expiration_date()

    # ── Indicator calculation ─────────────────────────────────────────────────
    close = df[price_col].astype(float)
    high  = df["High"].astype(float)
    low   = df["Low"].astype(float)

    # Bollinger Bands  (population std, ddof=0, matching talib default)
    bb_mid_s   = close.rolling(bb_period).mean()
    bb_sigma_s = close.rolling(bb_period).std(ddof=0)
    bb_upper_s = bb_mid_s + bb_std * bb_sigma_s
    bb_lower_s = bb_mid_s - bb_std * bb_sigma_s

    df["bb_upper"] = bb_upper_s
    df["bb_mid"]   = bb_mid_s
    df["bb_lower"] = bb_lower_s

    # ATR — reuse the existing _atr() helper in this file
    atr_s = _atr(df, period=atr_period)
    df["atr_bb"] = atr_s

    # Volatility-rising filter: ATR(t) > ATR(t - atr_diff_period)
    atr_rising_s = atr_s.diff(atr_diff_period) > 0

    # Choppiness Index (CHOP) — measures trending vs. ranging market
    # Formula: 100 × log10(sum_ATR_n / (HH_n − LL_n)) / log10(n)
    # Low CHOP (< chop_threshold) → trending; high CHOP (> ~61.8) → choppy
    atr_true_range = pd.concat([                         # true range per bar
        high - low,
        (high - df[price_col].astype(float).shift(1)).abs(),
        (low  - df[price_col].astype(float).shift(1)).abs(),
    ], axis=1).max(axis=1)
    sum_atr_n  = atr_true_range.rolling(chop_period).sum()
    highest_n  = high.rolling(chop_period).max()
    lowest_n   = low.rolling(chop_period).min()
    price_range = (highest_n - lowest_n).replace(0, np.nan)   # avoid div/0
    chop_s = 100.0 * np.log10(sum_atr_n / price_range) / np.log10(chop_period)
    df["chop"] = chop_s

    # ── Numpy arrays cho loop nhanh ───────────────────────────────────────────
    close_v     = close.values
    high_v      = high.values
    low_v       = low.values
    atr_v       = atr_s.values
    bb_upper_v  = bb_upper_s.values
    bb_lower_v  = bb_lower_s.values
    rising_v    = atr_rising_s.values

    # ── Main loop: template pos == 0 / -1 / 1 + thoát khi đáo hạn ────────────
    pos_list    = [0] * n
    pos         = 0
    entry_price = np.nan
    entry_idx   = -1

    for i in range(n):
        c_i   = float(close_v[i])
        atr_i = float(atr_v[i])
        hi_i  = float(high_v[i])
        lo_i  = float(low_v[i])

        atr_valid = np.isfinite(atr_i) and atr_i > 0 and bool(rising_v[i])

        # ── Entry / quản lý lệnh theo trạng thái pos ─────────────────────────
        if pos == 0:
            # chỉ tìm tín hiệu khi ATR hợp lệ và đang tăng
            if atr_valid:
                if c_i > float(bb_upper_v[i]) and c_i < float(bb_upper_v[i] + atr_i):
                    pos         = 1
                    entry_price = c_i
                    entry_idx   = i
                elif c_i < float(bb_lower_v[i]) and c_i > float(bb_lower_v[i] - atr_i):
                    pos         = -1
                    entry_price = c_i
                    entry_idx   = i

        elif pos == 1:
            # Long: SL/TP theo ATR * hệ số + max_hold + false-breakout guard
            if np.isfinite(entry_price):
                sl_mid        = entry_price * (1 - pct_sl_long)
                tp_mid        = entry_price * (1 + pct_tp_long)
                bars_in_trade = i - entry_idx

                sl_hit     = lo_i <= sl_mid
                tp_hit     = hi_i >= tp_mid
                time_exit  = bars_in_trade >= max_hold
                revert_exit = (bars_in_trade <= 20) and (c_i >= entry_price * (1.0 + pct_revert))

                if sl_hit or tp_hit or time_exit or revert_exit:
                    pos         = 0
                    entry_price = np.nan
                    entry_idx   = -1

        elif pos == -1:
            # Short: SL/TP theo ATR * hệ số + max_hold + false-breakout guard
            if np.isfinite(entry_price):
                sl_mid        = entry_price * (1 + pct_sl_short)
                tp_mid        = entry_price * (1 - pct_tp_short)
                bars_in_trade = i - entry_idx

                sl_hit     = hi_i >= sl_mid
                tp_hit     = lo_i <= tp_mid
                time_exit  = bars_in_trade >= max_hold
                revert_exit = (bars_in_trade <= 20) and (c_i <= entry_price * (1.0 - pct_revert))

                if sl_hit or tp_hit or time_exit or revert_exit:
                    pos         = 0
                    entry_price = np.nan
                    entry_idx   = -1

        # ── Thoát khi đáo hạn (14:45, ngày đáo hạn) ───────────────────────────
        if "Date" in df.columns:
            curr_dt = df["Date"].iloc[i]
            if hasattr(curr_dt, "time"):
                if curr_dt.time() == datetime.time(14, 45) and curr_dt.date() in expiration_date:
                    pos         = 0
                    entry_price = np.nan
                    entry_idx   = -1

        pos_list[i] = pos

    df["pos"] = pos_list
    return df


def ao_twinpeaks_msb_atrtrail_strategy(data: pd.DataFrame, params=None):
    """
    AO Twin-Peaks + Market Structure Break + ATR Trailing Stop Strategy
    ====================================================================
    Based on the PyQuantLab blog (VectorBT chapter).

    Three-component system
    ----------------------
    1. **AO Twin-Peaks** – detects bearish/bullish momentum divergence:
       - Bearish armed: price higher-high while AO forms a lower-high
       - Bullish armed: price lower-low while AO forms a higher-low
    2. **MSB (Market Structure Break)** – entry trigger once an armed signal
       is in place and price breaks the most recently confirmed swing level:
       - Short: Close < last confirmed swing low
       - Long:  Close > last confirmed swing high
    3. **ATR Trailing Stop** – adaptive exit:
       - Long:  trail = max(trail, highest_high − ATR * multiplier); exit when Close < trail
       - Short: trail = min(trail, lowest_low  + ATR * multiplier); exit when Close > trail

    Swing level confirmation
    ------------------------
    Swing highs/lows are detected using a centered rolling window of
    (2 * swing_period + 1).  Each detection is shifted forward by
    swing_period bars and forward-filled to represent the latest
    *confirmed* structure, preventing look-ahead bias.

    Parameters (via `params` dict)
    ------------------------------
    ao_fast        : Fast SMA period for Awesome Oscillator     (default 7)
    ao_slow        : Slow SMA period for Awesome Oscillator     (default 30)
    swing_period   : Half-width of swing detection window       (default 7)
    atr_period     : ATR Wilder smoothing period                (default 7)
    atr_stop_mult  : ATR multiplier for trailing stop           (default 3.0)
    price_col      : Column name for close prices               (default "Close")

    Returns
    -------
    pd.DataFrame : copy of `data` with additional columns:
        ao, swing_high, swing_low, atr_ao, pos
    """
    if params is None:
        params = {}

    df = data.copy()
    n  = len(df)

    # ── Parameters ────────────────────────────────────────────────────────────
    ao_fast       = int(params.get("ao_fast",       7))
    ao_slow       = int(params.get("ao_slow",       30))
    swing_period  = int(params.get("swing_period",  7))
    atr_period    = int(params.get("atr_period",    7))
    atr_stop_mult =     params.get("atr_stop_mult", 3.0)
    price_col     =     params.get("price_col",     "Close")

    expiration_date = read_expiration_date()

    # ── Indicators ────────────────────────────────────────────────────────────
    close = df[price_col].astype(float)
    high  = df["High"].astype(float)
    low   = df["Low"].astype(float)

    # Awesome Oscillator  (SMA of median price: fast − slow)
    median = (high + low) / 2.0
    ao     = median.rolling(ao_fast).mean() - median.rolling(ao_slow).mean()
    df["ao"] = ao

    # Confirmed swing highs/lows (centered window, shifted to avoid look-ahead)
    ws            = 2 * swing_period + 1
    swing_high_s  = high.where(high == high.rolling(ws, center=True).max())
    swing_low_s   = low.where(low  == low.rolling(ws, center=True).min())
    swing_high    = swing_high_s.shift(swing_period).ffill()
    swing_low     = swing_low_s.shift(swing_period).ffill()
    df["swing_high"] = swing_high
    df["swing_low"]  = swing_low

    # ATR (Wilder) — reuse existing _atr() helper
    atr_s = _atr(df, period=atr_period)
    df["atr_ao"] = atr_s

    # ── Numpy arrays for fast loop ────────────────────────────────────────────
    ao_v  = ao.values
    h_v   = high.values
    l_v   = low.values
    c_v   = close.values
    sh_v  = swing_high.values
    sl_v  = swing_low.values
    atr_v = atr_s.values

    # ── Strategy state ────────────────────────────────────────────────────────
    position  = [0] * n
    pos       = 0             # 1=long, -1=short, 0=flat
    trail     = np.nan        # trailing stop price level
    hi_since  = -np.inf       # highest high since long entry
    lo_since  =  np.inf       # lowest low since short entry

    bear_armed = False
    bull_armed = False

    # Rolling last-two AO peaks / troughs (3-point local extremum at i-1)
    ao_peaks,   px_peaks   = [], []   # AO values and price highs at peaks
    ao_troughs, px_troughs = [], []   # AO values and price lows at troughs

    # ── Main loop (starts at i=2 to allow 3-point pattern detection) ─────────
    for i in range(n):
        if i < 2:
            position[i] = 0
            continue

        # ── Detect local AO peak/trough at bar i-1 ────────────────────────────
        a_prev2, a_prev1, a_curr = float(ao_v[i-2]), float(ao_v[i-1]), float(ao_v[i])
        if np.isfinite(a_prev2) and np.isfinite(a_prev1) and np.isfinite(a_curr):
            # Local AO peak:  i-1 is higher than both neighbours
            if a_prev2 < a_prev1 > a_curr:
                ao_peaks.append(a_prev1)
                px_peaks.append(float(h_v[i-1]))
                ao_peaks = ao_peaks[-2:]
                px_peaks = px_peaks[-2:]
            # Local AO trough: i-1 is lower than both neighbours
            if a_prev2 > a_prev1 < a_curr:
                ao_troughs.append(a_prev1)
                px_troughs.append(float(l_v[i-1]))
                ao_troughs = ao_troughs[-2:]
                px_troughs = px_troughs[-2:]

        # ── Arm on divergence (twin-peaks logic) ──────────────────────────────
        # Bearish: price higher-high but AO lower-high  → bear_armed
        if len(ao_peaks) == 2 and px_peaks[1] > px_peaks[0] and ao_peaks[1] < ao_peaks[0]:
            bear_armed = True
            bull_armed = False
            ao_peaks.clear()
            px_peaks.clear()

        # Bullish: price lower-low but AO higher-low  → bull_armed
        if len(ao_troughs) == 2 and px_troughs[1] < px_troughs[0] and ao_troughs[1] > ao_troughs[0]:
            bull_armed = True
            bear_armed = False
            ao_troughs.clear()
            px_troughs.clear()

        # ── Entry on MSB (use confirmed swing level from prior bar) ───────────
        if pos == 0:
            sl_prev = float(sl_v[i-1]) if np.isfinite(sl_v[i-1]) else np.nan
            sh_prev = float(sh_v[i-1]) if np.isfinite(sh_v[i-1]) else np.nan
            c_i     = float(c_v[i])
            atr_i   = float(atr_v[i])

            # Short: bear armed + Close breaks below last confirmed swing low
            if bear_armed and np.isfinite(sl_prev) and c_i < sl_prev:
                pos        = -1
                bear_armed = False
                lo_since   = float(l_v[i])
                trail      = (lo_since + atr_i * atr_stop_mult) if np.isfinite(atr_i) else np.nan

            # Long: bull armed + Close breaks above last confirmed swing high
            elif bull_armed and np.isfinite(sh_prev) and c_i > sh_prev:
                pos        = 1
                bull_armed = False
                hi_since   = float(h_v[i])
                trail      = (hi_since - atr_i * atr_stop_mult) if np.isfinite(atr_i) else np.nan

        # ── ATR trailing stop exits ───────────────────────────────────────────
        elif pos == 1:
            hi_since = max(hi_since, float(h_v[i]))
            atr_i    = float(atr_v[i])
            if np.isfinite(atr_i):
                new_trail = hi_since - atr_i * atr_stop_mult
                trail = max(trail, new_trail) if np.isfinite(trail) else new_trail
            if np.isfinite(trail) and float(c_v[i]) < trail:
                pos        = 0
                trail      = np.nan
                bear_armed = False
                bull_armed = False

        elif pos == -1:
            lo_since = min(lo_since, float(l_v[i]))
            atr_i    = float(atr_v[i])
            if np.isfinite(atr_i):
                new_trail = lo_since + atr_i * atr_stop_mult
                trail = min(trail, new_trail) if np.isfinite(trail) else new_trail
            if np.isfinite(trail) and float(c_v[i]) > trail:
                pos        = 0
                trail      = np.nan
                bear_armed = False
                bull_armed = False

        # ── Expiration-date override ──────────────────────────────────────────
        if "Date" in df.columns:
            curr_dt = df["Date"].iloc[i]
            if hasattr(curr_dt, "time"):
                if curr_dt.time() == datetime.time(14, 45):
                    if pos != 0 and curr_dt.date() in expiration_date:
                        pos   = 0
                        trail = np.nan

        position[i] = pos

    df["pos"] = position
    return df


def engulfing_rsi_trail_strategy(data: pd.DataFrame, params=None):
    """
    Engulfing Pattern + RSI Confirmation + Trailing Stop Strategy
    ==============================================================
    Based on the PyQuantLab blog: "Engulfing Pattern + RSI in Backtrader:
    A Practical Reversal Strategy (ETH-USD, 1h)"

    Entry Logic
    -----------
    Bullish Engulfing  (long entry) — all of the following:
      • Previous bar is bearish  (prev_close < prev_open)
      • Current bar is bullish   (curr_close > curr_open)
      • Current open  < previous close   (opens inside prior body)
      • Current close > previous open    (closes above prior body)
      • RSI < rsi_oversold

    Bearish Engulfing  (short entry) — all of the following:
      • Previous bar is bullish  (prev_close > prev_open)
      • Current bar is bearish   (curr_close < curr_open)
      • Current open  > previous close   (opens inside prior body)
      • Current close < previous open    (closes below prior body)
      • RSI > rsi_overbought

    Optional body-size filter (min_body_ratio):
      Requires |curr_close − curr_open| ≥ min_body_ratio × |prev_close − prev_open|
      to avoid tiny "noise" engulfings. Set to 0 to disable.

    Exit Logic
    ----------
    Percent trailing stop — mirrors Backtrader's StopTrail behaviour:
      Long:  stop = max(stop, curr_close × (1 − trail_pct)); exit when close < stop
      Short: stop = min(stop, curr_close × (1 + trail_pct)); exit when close > stop

    Cooldown
    --------
    After an exit the strategy waits `cooldown_bars` bars before re-entering
    to avoid immediate re-entries on volatile candles (blog improvement #2).

    Parameters (via `params` dict)
    ------------------------------
    rsi_period      : RSI smoothing window (Wilder/SMMA)        (default 24)
    rsi_oversold    : RSI threshold for bullish engulf entry     (default 30)
    rsi_overbought  : RSI threshold for bearish engulf entry     (default 70)
    trail_pct       : Trailing stop distance as a fraction       (default 0.01)
    min_body_ratio  : Min current body / previous body ratio     (default 0.0)
    cooldown_bars   : Bars to wait flat after an exit            (default 0)
    price_col       : Column used for trailing stop comparison   (default "Close")

    Returns
    -------
    pd.DataFrame : copy of `data` with additional columns:
        rsi_engulf, pos
    """
    if params is None:
        params = {}

    df = data.copy()
    n  = len(df)

    # ── Parameters ────────────────────────────────────────────────────────────
    rsi_period     = int(params.get("rsi_period",     24))
    rsi_oversold   =     params.get("rsi_oversold",   30)
    rsi_overbought =     params.get("rsi_overbought", 70)
    trail_pct      =     params.get("trail_pct",      0.01)
    min_body_ratio =     params.get("min_body_ratio", 0.0)
    cooldown_bars  = int(params.get("cooldown_bars",  0))
    price_col      =     params.get("price_col",      "Close")

    expiration_date = read_expiration_date()

    # ── RSI (Wilder / SMMA — same method as rsi_strategy in this file) ────────
    close_s = df[price_col].astype(float)
    delta   = close_s.diff()
    up_arr  = np.where(delta > 0, delta, 0.0)
    dn_arr  = np.where(delta < 0, -delta, 0.0)

    # smma_vectorized is already defined earlier in this file
    rs_up   = smma_vectorized(up_arr[1:], rsi_period)
    rs_dn   = smma_vectorized(dn_arr[1:], rsi_period)
    rs      = np.divide(rs_up, rs_dn, out=np.zeros_like(rs_up), where=rs_dn != 0)

    rsi_arr = np.zeros(n)
    rsi_arr[rsi_period:] = 100.0 - (100.0 / (1.0 + rs[rsi_period - 1:]))
    df["rsi_engulf"] = rsi_arr

    # ── OHLC numpy arrays ─────────────────────────────────────────────────────
    o_v = df["Open"].astype(float).values
    h_v = df["High"].astype(float).values
    l_v = df["Low"].astype(float).values
    c_v = close_s.values

    # ── Strategy loop ─────────────────────────────────────────────────────────
    position = [0] * n
    pos      = 0        # 1=long, -1=short, 0=flat
    stop     = np.nan   # current trailing stop level
    cooldown = 0        # bars remaining before re-entry allowed

    for i in range(n):
        if i < rsi_period + 1:
            position[i] = 0
            continue

        rsi_i    = rsi_arr[i]
        c_i      = c_v[i]
        o_i      = o_v[i]
        c_prev   = c_v[i - 1]
        o_prev   = o_v[i - 1]

        # ── Update trailing stop (while in a position) ────────────────────────
        if pos == 1:
            new_stop = c_i * (1.0 - trail_pct)
            stop = max(stop, new_stop) if np.isfinite(stop) else new_stop
            if c_i < stop:                          # trailing stop hit
                pos      = 0
                stop     = np.nan
                cooldown = cooldown_bars

        elif pos == -1:
            new_stop = c_i * (1.0 + trail_pct)
            stop = min(stop, new_stop) if np.isfinite(stop) else new_stop
            if c_i > stop:                          # trailing stop hit
                pos      = 0
                stop     = np.nan
                cooldown = cooldown_bars

        # ── Expiration-date override ──────────────────────────────────────────
        if "Date" in df.columns:
            curr_dt = df["Date"].iloc[i]
            if hasattr(curr_dt, "time"):
                if curr_dt.time() == datetime.time(14, 45):
                    if pos != 0 and curr_dt.date() in expiration_date:
                        pos      = 0
                        stop     = np.nan
                        cooldown = cooldown_bars

        # ── Entry logic (only when flat and cooldown expired) ─────────────────
        if pos == 0:
            if cooldown > 0:
                cooldown -= 1
            else:
                prev_body = abs(c_prev - o_prev)
                curr_body = abs(c_i    - o_i)

                # Body-size filter: current engulf body must be large enough
                body_ok = (prev_body == 0) or (curr_body >= min_body_ratio * prev_body)

                # Bullish Engulfing
                prev_bear  = c_prev < o_prev
                curr_bull  = c_i    > o_i
                bull_engulf = (o_i < c_prev) and (c_i > o_prev)
                oversold    = rsi_i < rsi_oversold

                if prev_bear and curr_bull and bull_engulf and oversold and body_ok:
                    pos  = 1
                    stop = c_i * (1.0 - trail_pct)

                else:
                    # Bearish Engulfing
                    prev_bull  = c_prev > o_prev
                    curr_bear  = c_i    < o_i
                    bear_engulf = (o_i > c_prev) and (c_i < o_prev)
                    overbought  = rsi_i > rsi_overbought

                    if prev_bull and curr_bear and bear_engulf and overbought and body_ok:
                        pos  = -1
                        stop = c_i * (1.0 + trail_pct)

        position[i] = pos

    df["pos"] = position
    return df



def adaptive_regime_bb_strategy(data, params=None):
    """
    Adaptive Regime Strategy: Mean-Reversion (Range) + Breakout (Trend)
    =====================================================================
    Based on the PyQuantLab blog:
    "Building an Adaptive Crypto Strategy: Combining Mean Reversion and Momentum"

    Regime Detection
    ----------------
    The blog uses talib.HT_TRENDMODE (Hilbert Transform Trend Mode).
    Since talib is not available here, ADX is used as a direct regime proxy --
    the concept is identical: low ADX = ranging, high ADX = trending.

        ADX < adx_threshold  =>  RANGE mode  (mean-reversion logic)
        ADX >= adx_threshold =>  TREND mode  (breakout logic)

    Entry Logic
    -----------
    RANGE mode -- mean reversion via Bollinger Bands:
      Long:  prev_close < lower_bb  AND  curr_close > lower_bb  (bounce off lower)
      Short: prev_close > upper_bb  AND  curr_close < upper_bb  (fade from upper)

    TREND mode -- breakout via Bollinger Bands:
      Long:  prev_close <= upper_bb  AND  curr_close > upper_bb  (upper break)
      Short: prev_close >= lower_bb  AND  curr_close < lower_bb  (lower break)

    Exit Logic
    ----------
    Fixed percentage Stop-Loss and Take-Profit from entry price:
      Long:   exit if close <= entry*(1-sl_pct)  or  close >= entry*(1+tp_pct)
      Short:  exit if close >= entry*(1+sl_pct)  or  close <= entry*(1-tp_pct)

    Parameters (via `params` dict)
    ------------------------------
    bb_period      : Bollinger Band lookback window            (default 7)
    bb_std         : Std-dev multiplier for BB width           (default 1.0)
    adx_period     : ADX lookback for regime detection         (default 14)
    adx_threshold  : ADX level separating range from trend     (default 25)
    sl_pct         : Stop-loss fraction from entry             (default 0.01)
    tp_pct         : Take-profit fraction from entry           (default 0.03)
    price_col      : Column name for close prices              (default "Close")

    Returns
    -------
    pd.DataFrame : copy of `data` with additional columns:
        bb_upper_ar, bb_mid_ar, bb_lower_ar, adx_ar, regime, pos
        (columns suffixed with _ar to avoid name collisions)
    """
    if params is None:
        params = {}

    df = data.copy()
    n  = len(df)

    # -- Parameters -----------------------------------------------------------
    bb_period     = int(params.get("bb_period",     7))
    bb_std        =     params.get("bb_std",        1.0)
    adx_period    = int(params.get("adx_period",    14))
    adx_threshold =     params.get("adx_threshold", 25)
    sl_pct        =     params.get("sl_pct",        0.01)
    tp_pct        =     params.get("tp_pct",        0.03)
    price_col     =     params.get("price_col",     "Close")

    expiration_date = read_expiration_date()

    # -- Indicators -----------------------------------------------------------
    close = df[price_col].astype(float)

    # Bollinger Bands (SMA +/- bb_std x rolling population std, ddof=0)
    bb_mid_s   = close.rolling(bb_period).mean()
    bb_sigma_s = close.rolling(bb_period).std(ddof=0)
    bb_upper_s = bb_mid_s + bb_std * bb_sigma_s
    bb_lower_s = bb_mid_s - bb_std * bb_sigma_s

    df["bb_upper_ar"] = bb_upper_s
    df["bb_mid_ar"]   = bb_mid_s
    df["bb_lower_ar"] = bb_lower_s

    # ADX -- reuse _adx() helper already defined in this file
    adx_s = _adx(df, period=adx_period)
    df["adx_ar"] = adx_s

    # Regime: shift ADX by 1 bar (mirror blog's shift(1) anti-lookahead)
    adx_lag  = adx_s.shift(1)
    regime_s = (adx_lag >= adx_threshold).astype(int)
    df["regime"] = regime_s

    # -- Pre-compute vectorised entry signals then read in the loop -----------
    c_prev = close.shift(1)
    u_prev = bb_upper_s.shift(1)
    l_prev = bb_lower_s.shift(1)

    is_range = (regime_s == 0)
    is_trend = (regime_s == 1)

    # Range: mean reversion
    long_mr  = is_range & (c_prev < l_prev) & (close > bb_lower_s)
    short_mr = is_range & (c_prev > u_prev) & (close < bb_upper_s)

    # Trend: breakout
    long_bk  = is_trend & (c_prev <= u_prev) & (close > bb_upper_s)
    short_bk = is_trend & (c_prev >= l_prev) & (close < bb_lower_s)

    long_v  = (long_mr  | long_bk).values
    short_v = (short_mr | short_bk).values
    c_v     = close.values

    # -- Strategy loop --------------------------------------------------------
    position    = [0] * n
    pos         = 0
    entry_price = np.nan
    warmup      = max(bb_period, adx_period) + 2

    for i in range(n):
        if i < warmup:
            position[i] = 0
            continue

        c_i = float(c_v[i])

        # Exit existing position via SL / TP
        if pos == 1:
            if c_i <= entry_price * (1.0 - sl_pct) or c_i >= entry_price * (1.0 + tp_pct):
                pos         = 0
                entry_price = np.nan

        elif pos == -1:
            if c_i >= entry_price * (1.0 + sl_pct) or c_i <= entry_price * (1.0 - tp_pct):
                pos         = 0
                entry_price = np.nan

        # Expiration-date override
        if "Date" in df.columns:
            curr_dt = df["Date"].iloc[i]
            if hasattr(curr_dt, "time"):
                if curr_dt.time() == __import__("datetime").time(14, 45):
                    if pos != 0 and curr_dt.date() in expiration_date:
                        pos         = 0
                        entry_price = np.nan

        # Entry (flat only)
        if pos == 0:
            if long_v[i]:
                pos         = 1
                entry_price = c_i
            elif short_v[i]:
                pos         = -1
                entry_price = c_i

        position[i] = pos

    df["pos"] = position
    return df


def hmm_alpha(data: pd.DataFrame, params: dict | None = None) -> pd.DataFrame:
    """
    Alpha thuần dựa trên tín hiệu regime từ HMM (VotingModel.predict_hmm).

    Logic:
        regime_pred == +1  →  Long
        regime_pred == -1  →  Short
        regime_pred ==  0  →  Flat

    Yêu cầu:
        - Cột ``regime_pred`` đã được tính trước (Int8: -1, 0, 1) và có trong ``data``.
          Thường được tạo bằng ``VotingModel.predict_hmm(X_features)``.

    Params (tất cả tuỳ chọn):
        price_col       : tên cột giá (default "Close")
        regime_col      : tên cột regime (default "regime_pred")
        shift           : số bar shift tín hiệu để tránh look-ahead (default 1)
        sl_pct_long     : stop-loss % cho lệnh long  (default 0.02 → 2%)
        sl_pct_short    : stop-loss % cho lệnh short (default 0.02 → 2%)
        tp_pct_long     : take-profit % cho lệnh long  (default 0.04 → 4%)
        tp_pct_short    : take-profit % cho lệnh short (default 0.04 → 4%)
        eod_exit_time   : giờ phút thoát cuối ngày  (default datetime.time(14, 25))
        force_flat_time : giờ phút ép flat bắt buộc (default datetime.time(14, 45))
        use_expiry      : có thoát khi đáo hạn không (default True)

    Returns:
        df với cột ``pos`` ∈ {-1, 0, 1}.
    """
    if params is None:
        params = {}

    df = data.copy()

    price_col       = params.get("price_col",       "Close")
    regime_col      = params.get("regime_col",      "regime_pred")
    shift           = int(params.get("shift",       1))
    sl_pct_long     = float(params.get("sl_pct_long",  params.get("sl_pct", 0.02)))
    sl_pct_short    = float(params.get("sl_pct_short", params.get("sl_pct", 0.02)))
    tp_pct_long     = float(params.get("tp_pct_long",  params.get("tp_pct", 0.04)))
    tp_pct_short    = float(params.get("tp_pct_short", params.get("tp_pct", 0.04)))
    eod_exit_time   = params.get("eod_exit_time",   datetime.time(14, 25))
    force_flat_time = params.get("force_flat_time", datetime.time(14, 45))
    use_expiry      = bool(params.get("use_expiry", True))

    if regime_col not in df.columns:
        raise ValueError(
            f"Cột '{regime_col}' không tồn tại trong data. "
            "Hãy chạy VotingModel.predict_hmm() trước và lưu kết quả vào DataFrame."
        )

    # Shift tín hiệu để không dùng thông tin tương lai
    regime = df[regime_col].shift(shift).fillna(0).astype(int)

    expiration_date = read_expiration_date() if use_expiry else set()

    price_arr = df[price_col].values
    n         = len(df)
    position  = [0] * n
    pos        = 0
    entry_price = np.nan

    for i in range(n):
        reg_i   = int(regime.iat[i])
        price_i = float(price_arr[i])

        # ── Exit logic: SL / TP trước khi xét tín hiệu mới ─────────────────
        if pos == 1:
            sl_hit = price_i <= entry_price * (1.0 - sl_pct_long)
            tp_hit = price_i >= entry_price * (1.0 + tp_pct_long)
            if sl_hit or tp_hit:
                pos         = 0
                entry_price = np.nan

        elif pos == -1:
            sl_hit = price_i >= entry_price * (1.0 + sl_pct_short)
            tp_hit = price_i <= entry_price * (1.0 - tp_pct_short)
            if sl_hit or tp_hit:
                pos         = 0
                entry_price = np.nan

        # ── Entry / đổi chiều theo regime ───────────────────────────────────
        if pos == 0:
            if reg_i == 1:
                pos         = 1
                entry_price = price_i
            elif reg_i == -1:
                pos         = -1
                entry_price = price_i
        # else:
        #     # Tín hiệu regime đổi chiều → thoát ngay (không đợi SL/TP)
        #     if reg_i == 0:
        #         pos         = 0
        #         entry_price = np.nan
        #     elif reg_i != pos:          # đảo chiều
        #         pos         = reg_i
        #         entry_price = price_i

        # ── Thoát cuối ngày (EOD) ────────────────────────────────────────────
        if "Date" in df.columns:
            curr_dt = df["Date"].iloc[i]
            if hasattr(curr_dt, "time"):
                if curr_dt.time() == eod_exit_time:
                    pos         = 0
                    entry_price = np.nan
                if curr_dt.time() == force_flat_time:
                    if use_expiry and curr_dt.date() in expiration_date:
                        pos         = 0
                        entry_price = np.nan

        position[i] = pos

    df["pos"] = position
    return df


def hmm_strategy(data: pd.DataFrame, params=None):
    if params is None:
        params = {}

    expiration_date = read_expiration_date()
    df = data.copy()
    price_col = params.get("price_col", "Close")
    n = len(df)
    position = []

    data['MFI'] = data['mfi_14']

    y = data[price_col].astype(float)

    # ── z-score params ──────────────────────────────────────────────────────
    threshold       = params.get("threshold",       0.01)
    entry_z_long    = params.get("entry_z_long",    1.0)
    entry_z_short   = params.get("entry_z_short",  -1.0)
    exit_z_long     = params.get("exit_z_long",     0.2)
    lookback        = params.get("lookback",        252)
    swing_threshold = params.get("swing_threshold", 0.05)

    ma = y.rolling(window=lookback, min_periods=lookback).mean()
    sd = y.rolling(window=lookback, min_periods=lookback).std(ddof=0)
    z  = (y - ma) / sd
    data["z"]  = z
    data['sd'] = sd
    data['ma'] = ma

    # ── MA / MACD ────────────────────────────────────────────────────────────
    W1 = params.get('W1', 10)
    W2 = params.get('W2', 20)
    data['MA_short'] = data['Close'].rolling(window=W1).mean()
    data['MA_long']  = data['Close'].rolling(window=W2).mean()
    data['MACD']     = data['MA_short'] - data['MA_long']

    # ── Donchian ─────────────────────────────────────────────────────────────
    donchian_window  = params.get("donchian_window", 10)
    lower = data[price_col].rolling(donchian_window - 1).min().shift(1)
    upper = data[price_col].rolling(donchian_window - 1).max().shift(1)

    # ── Entry / exit multiplier thresholds (all tunable) ────────────────────
    donchian_break_pct   = params.get("donchian_break_pct",   1.02)
    peak_min_ratio       = params.get("peak_min_ratio",       0.95)
    donchian_z_max       = params.get("donchian_z_max",       0.5)
    macd_long_ratio      = params.get("macd_long_ratio",     -0.03)
    golden_cross_confirm = params.get("golden_cross_confirm", 1.01)
    trough_break_pct     = params.get("trough_break_pct",     1.05)
    lower_break_pct      = params.get("lower_break_pct",      1.02)
    peak_near_ratio      = params.get("peak_near_ratio",      0.99)
    long_tp_mult         = params.get("long_tp_mult",         1.5)
    short_sl_mult        = params.get("short_sl_mult",        1.3)
    regime1_tp_mult      = params.get("regime1_tp_mult",      2.0)
    macd_flip_ratio      = params.get("macd_flip_ratio",     -0.02)
    regime1_stop         = params.get("regime1_stop",         0.03)

    # ── Hold-bar limits ──────────────────────────────────────────────────────
    max_hold        = params.get("max_hold",        12)
    max_hold_regime1 = params.get("max_hold_regime1", 20)

    # ── Peak / trough tracking ───────────────────────────────────────────────
    peak_p   = df['Close'].values[0]
    trough_p = df['Close'].values[0]
    bars_since_peak     = 0
    bars_since_peak_max = params.get('bars_since_peak_max', 10)
    actual_regime       = 0

    # ── Regime==1 block tracking ─────────────────────────────────────────────
    regime_confirm_x      = params.get("regime_confirm_x",      1.02)
    min_regime1_bars      = params.get("min_regime1_bars",       5)
    regime1_fast_threshold = params.get("regime1_fast_threshold", 1.02)

    regime1_start_price      = np.nan
    regime1_fast_start_price = np.nan
    in_regime1_block         = False
    regime1_bar_count        = 0

    # ── Position state ───────────────────────────────────────────────────────
    entry_price            = np.nan
    pos                    = 0
    prev_price             = np.nan
    prev_ma_short          = None
    prev_ma_long           = None
    prev_regime            = 0
    point                  = 0
    hold_bar               = 0
    prev_pos               = 0

    prev_long_profit       = 0
    prev_short_profit      = 0
    long_by_short_profit   = False
    short_by_donchian      = False
    take_profit_by_donchian = False
    short_by_regime1       = False

    entry_i = None
    short_by_point = False
    short_by_v = False

    trough_i = 0
    peak_i = 0
    exit_price = 0

    next_pos = 0
    for i in range(n):
        regime   = df['regime_pred'].values[i]
        price_i  = df[price_col].values[i]
        mfi_i    = data['MFI'].values[i]
        z_i      = data['z'].values[i]
        ma_short = data['MA_short'].iloc[i]
        ma_long  = data['MA_long'].iloc[i]

        # ── Peak / trough update ─────────────────────────────────────────────
        if price_i > peak_p:
            peak_p = price_i
            bars_since_peak = 0
        else:
            bars_since_peak += 1
        if price_i < trough_p:
            trough_p = price_i

        # ── Actual regime (swing-based) ──────────────────────────────────────
        if actual_regime >= 0 and price_i <= peak_p * (1 - swing_threshold):
            actual_regime = -1
            trough_p = price_i
            trough_i = i
        elif actual_regime <= 0 and price_i >= trough_p * (1 + swing_threshold):
            actual_regime = 1
            peak_p = price_i
            peak_i = i

        # ── Regime change point ──────────────────────────────────────────────
        if regime != prev_regime:
            point = i
            prev_regime = regime

        # ── Strictly-consecutive regime==1 block tracking ────────────────────
        if regime == 1:
            if not in_regime1_block:
                regime1_start_price = price_i
                in_regime1_block = True
        else:
            in_regime1_block = False

        # ── Entry logic ──────────────────────────────────────────────────────
        if pos == 0:

            if regime == 1 and z_i >= entry_z_long and mfi_i > params['t3']:
                entry_price = price_i
                entry_i = i
                pos = 1
                long_by_short_profit = False

            elif regime == 1 and price_i > df[price_col].values[point] * donchian_break_pct and price_i > peak_p * peak_min_ratio:
                pos = -1
                entry_price = price_i
                entry_i = i
                short_by_donchian = True

            elif regime == -1 and i == point and take_profit_by_donchian:
                pos = -1
                entry_price = price_i
                entry_i = i
                short_by_donchian = True

            elif z_i <= entry_z_short:
                if data["MACD"].values[i] / price_i <= macd_long_ratio:
                    entry_price = price_i
                    entry_i = i
                    pos = 1
                    long_by_short_profit = True
                elif prev_ma_short <= prev_ma_long and ma_short > ma_long and data[price_col].values[i - 2] > data[price_col].values[i - 1] * golden_cross_confirm:
                    entry_price = price_i
                    entry_i = i
                    pos = 1
                    long_by_short_profit = True
                elif mfi_i < params['t2']:
                    entry_price = price_i
                    entry_i = i
                    pos = -1

            elif regime == -1 and price_i < lower.values[i] and actual_regime == 1 and prev_long_profit > 0:
                pos = -1
                entry_i = i
                entry_price = price_i

            elif prev_long_profit < 0 and price_i > upper.values[i] and price_i > trough_p * trough_break_pct and price_i > lower.values[i] * lower_break_pct:
                pos = -1
                entry_i = i
                entry_price = price_i

            elif prev_long_profit < 0 and bars_since_peak <= bars_since_peak_max and price_i > peak_p * peak_near_ratio and prev_ma_short >= prev_ma_long and ma_short < ma_long:
                pos = -1
                entry_i = i
                entry_price = price_i

            elif (regime == -1
                  and np.isfinite(regime1_start_price)
                  and price_i > regime1_start_price * regime_confirm_x):
                pos = -1
                entry_i = i
                entry_price = price_i
                short_by_regime1 = True

                short_by_regime1 = True

            elif (regime == -1
                  and np.isfinite(regime1_fast_start_price)
                  and regime1_bar_count <= min_regime1_bars
                  and price_i > regime1_fast_start_price * regime1_fast_threshold):
                pos = -1
                entry_i = i
                entry_price = price_i
                short_by_regime1 = True

            elif prev_short_profit < -price_i * 0.04 and regime == -1:
                pos = -1
                entry_i = i
                entry_price = price_i

            elif prev_short_profit < -price_i * 0.02 and regime == -1 and price_i > exit_price * 0.99:
                pos = -1
                entry_i = i
                entry_price = price_i
                short_by_v = True

        # ── Exit long ────────────────────────────────────────────────────────
        elif pos == 1:
            if long_by_short_profit:
                if price_i > entry_price * (1 + 7 * threshold) and abs(z_i) <= exit_z_long:
                    pos = 0
                    long_by_short_profit = False
                elif hold_bar >= 120:
                    pos = 0
                    long_by_short_profit = False
            else:
                if price_i > entry_price * (1 + 10*threshold) and i - entry_i <= 240:
                    pos = -1
                    prev_long_profit = price_i - entry_price
                elif regime != 1 and abs(z_i) <= exit_z_long and price_i > entry_price * (1 + threshold):
                    pos = 0
                    prev_long_profit = price_i - entry_price
                elif price_i > entry_price * (1 + 7*threshold) and i - entry_i <= 120:
                    pos = -1
                    prev_long_profit = price_i - entry_price
                elif regime != 1 and price_i < entry_price * (1 - threshold):
                    pos = 0
                    prev_long_profit = price_i - entry_price

        # ── Exit short ───────────────────────────────────────────────────────
        elif pos == -1:
            if short_by_v:
                if price_i > entry_price * 1.05:
                    pos = 0
                    short_by_v = False
                    prev_short_profit = entry_price - price_i
                elif price_i < entry_price * 0.93:
                    pos = 0
                    short_by_v = False
                    prev_short_profit = entry_price - price_i
            elif short_by_donchian:
                if price_i > entry_price * (1 + threshold) and abs(z_i) < donchian_z_max:
                    pos = 0
                    short_by_donchian = False
                    take_profit_by_donchian = False
                    prev_short_profit = entry_price - price_i
                elif price_i < entry_price * (1 - short_sl_mult * threshold):
                    take_profit_by_donchian = True
                    pos = 0
                    short_by_donchian = False
                    prev_short_profit = entry_price - price_i

            elif short_by_regime1:
                if regime == 1 and price_i < entry_price * (1 - regime1_tp_mult * threshold):
                    pos = 0
                    short_by_regime1 = False
                    prev_short_profit = entry_price - price_i
                elif price_i > entry_price * (1 + regime1_stop):
                    pos = 0
                    short_by_regime1 = False
                    prev_short_profit = entry_price - price_i
                elif hold_bar >= max_hold_regime1:
                    pos = 0
                    short_by_regime1 = False
                    prev_short_profit = entry_price - price_i
            else:
                if data["MACD"].values[i] / price_i <= macd_flip_ratio:
                    entry_price = price_i
                    pos = 1
                    entry_i = i
                    long_by_short_profit = True
                    prev_short_profit = entry_price - price_i
                elif price_i > entry_price * (1 + threshold):
                    pos = 0
                    prev_short_profit = entry_price - price_i
                elif price_i < entry_price * (1 - short_sl_mult * threshold):
                    pos = 0
                    prev_short_profit = entry_price - price_i

        # ── Expiration ───────────────────────────────────────────────────────

        if data['Date'].iloc[i].time() == datetime.time(14, 45):
            if pos != 0 and data['Date'].iloc[i].date() in expiration_date:
                pos = 0

        # ── End-of-bar state updates ─────────────────────────────────────────
        prev_price    = price_i
        prev_ma_short = ma_short
        prev_ma_long  = ma_long
        prev_regime   = regime

        if regime == 1:
            if regime1_bar_count == 0:
                regime1_fast_start_price = price_i
            regime1_bar_count += 1
        else:
            regime1_bar_count = 0

        if pos != prev_pos:
            exit_price = price_i

        hold_bar = hold_bar + 1 if prev_pos == pos else 0
        prev_pos = pos

        position.append(pos)

    df['pos'] = position
    return df


def hmm_ao_strategy(data: pd.DataFrame, params=None):
    """
    Kết hợp hmm_strategy + AO Twin-Peaks MSB short.

    Logic:
    ─────
    Entry long / short chính: giống ``hmm_strategy`` (dựa trên regime_pred, z-score,
    MFI, Donchian, MACD …).

    Entry short bổ sung (AO Twin-Peaks):
      Khi đang flat (pos == 0) và bear_armed == True và Close phá xuống dưới
      swing_low đã được xác nhận → vào short, dùng ATR trailing stop để exit.
      Điều kiện này hoạt động **độc lập** với tín hiệu regime, nên bắt được
      đúng lần short mà hmm_strategy bỏ qua.

    Exit short từ AO: ATR trailing stop (lo_since + atr * atr_stop_mult).
    Exit các lệnh còn lại: giống hmm_strategy gốc (threshold, z-score, hold_bar).

    Params bổ sung (ngoài tất cả params của hmm_strategy):
        ao_fast       : Fast SMA period AO   (default 7)
        ao_slow       : Slow SMA period AO   (default 30)
        swing_period  : Half-width swing window (default 7)
        atr_period    : ATR Wilder period       (default 7)
        atr_stop_mult : ATR trailing multiplier (default 3.0)
    """
    if params is None:
        params = {}

    expiration_date = read_expiration_date()
    df = data.copy()
    price_col = params.get("price_col", "Close")
    n = len(df)
    position = []

    data['MFI'] = data['mfi_14']
    y = data[price_col].astype(float)

    # ── z-score ──────────────────────────────────────────────────────────────
    threshold       = params.get("threshold",       0.01)
    entry_z_long    = params.get("entry_z_long",    1.0)
    entry_z_short   = params.get("entry_z_short",  -1.0)
    exit_z_long     = params.get("exit_z_long",     0.2)
    lookback        = params.get("lookback",        252)
    swing_threshold = params.get("swing_threshold", 0.05)

    ma = y.rolling(window=lookback, min_periods=lookback).mean()
    sd = y.rolling(window=lookback, min_periods=lookback).std(ddof=0)
    z  = (y - ma) / sd
    data["z"]  = z
    data['sd'] = sd
    data['ma'] = ma

    # ── MA / MACD ─────────────────────────────────────────────────────────────
    W1 = params.get('W1', 10)
    W2 = params.get('W2', 20)
    data['MA_short'] = data['Close'].rolling(window=W1).mean()
    data['MA_long']  = data['Close'].rolling(window=W2).mean()
    data['MACD']     = data['MA_short'] - data['MA_long']

    # ── Donchian ──────────────────────────────────────────────────────────────
    donchian_window  = params.get("donchian_window", 10)
    lower = data[price_col].rolling(donchian_window - 1).min().shift(1)
    upper = data[price_col].rolling(donchian_window - 1).max().shift(1)

    # ── hmm_strategy thresholds ───────────────────────────────────────────────
    donchian_break_pct    = params.get("donchian_break_pct",   1.02)
    peak_min_ratio        = params.get("peak_min_ratio",       0.95)
    donchian_z_max        = params.get("donchian_z_max",       0.5)
    macd_long_ratio       = params.get("macd_long_ratio",     -0.03)
    golden_cross_confirm  = params.get("golden_cross_confirm", 1.01)
    trough_break_pct      = params.get("trough_break_pct",     1.05)
    lower_break_pct       = params.get("lower_break_pct",      1.02)
    peak_near_ratio       = params.get("peak_near_ratio",      0.99)
    long_tp_mult          = params.get("long_tp_mult",         1.5)
    short_sl_mult         = params.get("short_sl_mult",        1.3)
    regime1_tp_mult       = params.get("regime1_tp_mult",      2.0)
    macd_flip_ratio       = params.get("macd_flip_ratio",     -0.02)
    regime1_stop          = params.get("regime1_stop",         0.03)
    max_hold              = params.get("max_hold",             12)
    max_hold_regime1      = params.get("max_hold_regime1",     20)
    bars_since_peak_max   = params.get('bars_since_peak_max',  10)
    regime_confirm_x      = params.get("regime_confirm_x",     1.02)
    min_regime1_bars      = params.get("min_regime1_bars",      5)
    regime1_fast_threshold = params.get("regime1_fast_threshold", 1.02)

    # ── AO Twin-Peaks params ──────────────────────────────────────────────────
    ao_fast       = int(params.get("ao_fast",       7))
    ao_slow       = int(params.get("ao_slow",       30))
    swing_period  = int(params.get("swing_period",  7))
    atr_period    = int(params.get("atr_period",    7))
    atr_stop_mult    =     params.get("atr_stop_mult",    3.0)
    min_hold_bars_ao = int(params.get("min_hold_bars_ao", 20))  # bars trước khi ATR trail kích hoạt
    # Pullback params: giá phải tăng >= ao_pullback_pct từ trigger, rồi giảm >= ao_drop_pct từ đỉnh
    ao_pullback_pct  = float(params.get("ao_pullback_pct", 0.003))  # tăng tối thiểu 0.3% từ trigger
    ao_drop_pct      = float(params.get("ao_drop_pct",     0.002))  # sau đó giảm ít nhất 0.2% từ đỉnh

    # ── AO indicators ─────────────────────────────────────────────────────────
    close  = df[price_col].astype(float)
    high   = df["High"].astype(float)
    low_s  = df["Low"].astype(float)
    median = (high + low_s) / 2.0
    ao     = median.rolling(ao_fast).mean() - median.rolling(ao_slow).mean()
    df["ao"] = ao

    ws           = 2 * swing_period + 1
    swing_high_s = high.where(high == high.rolling(ws, center=True).max())
    swing_low_s  = low_s.where(low_s == low_s.rolling(ws, center=True).min())
    swing_high   = swing_high_s.shift(swing_period).ffill()
    swing_low    = swing_low_s.shift(swing_period).ffill()
    df["swing_high"] = swing_high
    df["swing_low"]  = swing_low

    atr_s = _atr(df, period=atr_period)
    df["atr_ao"] = atr_s

    ao_v  = ao.values
    h_v   = high.values
    l_v   = low_s.values
    c_v   = close.values
    sh_v  = swing_high.values
    sl_v  = swing_low.values
    atr_v = atr_s.values

    # ── Peak / trough state ───────────────────────────────────────────────────
    peak_p   = df['Close'].values[0]
    trough_p = df['Close'].values[0]
    bars_since_peak = 0
    actual_regime   = 0

    regime1_start_price      = np.nan
    regime1_fast_start_price = np.nan
    in_regime1_block         = False
    regime1_bar_count        = 0

    # ── Position state ────────────────────────────────────────────────────────
    entry_price             = np.nan
    pos                     = 0
    prev_price              = np.nan
    prev_ma_short           = None
    prev_ma_long            = None
    prev_regime_val         = 0
    point                   = 0
    hold_bar                = 0
    prev_pos                = 0
    prev_long_profit        = 0
    prev_short_profit       = 0
    long_by_short_profit    = False
    short_by_donchian       = False
    take_profit_by_donchian = False
    short_by_regime1        = False
    short_by_v              = False
    entry_i                 = None
    exit_price              = 0

    # ── AO state ─────────────────────────────────────────────────────────────
    bear_armed       = False
    bull_armed       = False
    short_by_ao      = False          # lệnh short được mở bởi AO twin-peaks
    long_by_ao       = False          # lệnh long được mở bởi AO twin-peaks
    ao_hold_bar      = 0              # số bar đã giữ lệnh AO short
    ao_long_hold_bar = 0              # số bar đã giữ lệnh AO long
    trail            = np.nan
    lo_since         =  np.inf
    hi_since         = -np.inf
    ao_peaks,   px_peaks   = [], []
    ao_troughs, px_troughs = [], []

    trough_i = 0
    peak_i   = 0

    # ── AO pullback state (short) ───────────────────────────────────────────────
    ao_triggered         = False   # True sau khi giá phá swing_low, chờ pullback
    ao_trigger_price     = np.nan  # giá tại thời điểm trigger
    ao_max_since_trigger = np.nan  # giá cao nhất kể từ trigger

    # ── AO pullback state (long) ────────────────────────────────────────────────
    ao_bull_triggered        = False   # True sau khi giá phá swing_high, chờ pullback
    ao_bull_trigger_price    = np.nan  # giá tại thời điểm trigger
    ao_min_since_trigger     = np.nan  # giá thấp nhất kể từ trigger

    for i in range(n):
        regime   = df['regime_pred'].values[i]
        price_i  = float(df[price_col].values[i])
        mfi_i    = data['MFI'].values[i]
        z_i      = data['z'].values[i]
        ma_short = data['MA_short'].iloc[i]
        ma_long  = data['MA_long'].iloc[i]

        # ── AO peak/trough detection at bar i-1 ──────────────────────────────
        if i >= 2:
            a2, a1, ac = float(ao_v[i-2]), float(ao_v[i-1]), float(ao_v[i])
            if np.isfinite(a2) and np.isfinite(a1) and np.isfinite(ac):
                if a2 < a1 > ac:
                    ao_peaks.append(a1);   px_peaks.append(float(h_v[i-1]))
                    ao_peaks = ao_peaks[-2:]; px_peaks = px_peaks[-2:]
                if a2 > a1 < ac:
                    ao_troughs.append(a1); px_troughs.append(float(l_v[i-1]))
                    ao_troughs = ao_troughs[-2:]; px_troughs = px_troughs[-2:]

        # Bearish twin-peaks arm
        if len(ao_peaks) == 2 and px_peaks[1] > px_peaks[0] and ao_peaks[1] < ao_peaks[0]:
            bear_armed = True
            bull_armed = False
            ao_peaks.clear(); px_peaks.clear()
        # Bullish twin-peaks arm
        if len(ao_troughs) == 2 and px_troughs[1] < px_troughs[0] and ao_troughs[1] > ao_troughs[0]:
            bull_armed = True
            bear_armed = False
            ao_troughs.clear(); px_troughs.clear()

        # ── Peak / trough update ──────────────────────────────────────────────
        if price_i > peak_p:
            peak_p = price_i; bars_since_peak = 0
        else:
            bars_since_peak += 1
        if price_i < trough_p:
            trough_p = price_i

        # ── Actual regime ─────────────────────────────────────────────────────
        if actual_regime >= 0 and price_i <= peak_p * (1 - swing_threshold):
            actual_regime = -1; trough_p = price_i; trough_i = i
        elif actual_regime <= 0 and price_i >= trough_p * (1 + swing_threshold):
            actual_regime = 1;  peak_p   = price_i; peak_i   = i

        # ── Regime change point ───────────────────────────────────────────────
        if regime != prev_regime_val:
            point = i; prev_regime_val = regime

        # ── Regime==1 block tracking ──────────────────────────────────────────
        if regime == 1:
            if not in_regime1_block:
                regime1_start_price = price_i
                in_regime1_block = True
        else:
            in_regime1_block = False

        # ====================================================================
        # EXIT logic
        # ====================================================================

        # ── Exit short opened by AO (ATR trailing stop) ───────────────────────
        if pos == -1 and short_by_ao:
            ao_hold_bar += 1
            lo_since = min(lo_since, float(l_v[i]))
            atr_i_v  = float(atr_v[i])
            if np.isfinite(atr_i_v):
                new_trail = lo_since + atr_i_v * atr_stop_mult
                trail = min(trail, new_trail) if np.isfinite(trail) else new_trail
            # Chỉ kích hoạt trailing stop sau min_hold_bars_ao bars
            if ao_hold_bar >= min_hold_bars_ao and np.isfinite(trail) and price_i > trail:
                pos         = 0
                trail       = np.nan
                short_by_ao = False
                ao_hold_bar = 0
                bear_armed  = False; bull_armed = False
        
        elif pos == 1 and long_by_ao:
            ao_hold_bar += 1
            hi_since = max(hi_since, float(h_v[i]))
            atr_i    = float(atr_v[i])
            if np.isfinite(atr_i):
                new_trail = hi_since - atr_i * atr_stop_mult
                trail = max(trail, new_trail) if np.isfinite(trail) else new_trail
            # Chỉ kích hoạt trailing stop sau min_hold_bars_ao bars
            if ao_hold_bar >= 20 and np.isfinite(trail) and price_i < trail:
                pos         = 0
                trail       = np.nan
                long_by_ao = False
                ao_hold_bar = 0
                bear_armed  = False; bull_armed = False

        # ── Exit long ─────────────────────────────────────────────────────────
        elif pos == 1:
            if long_by_short_profit:
                if price_i > entry_price * (1 + 7 * threshold) and abs(z_i) <= exit_z_long:
                    pos = 0; long_by_short_profit = False
                elif hold_bar >= 120:
                    pos = 0; long_by_short_profit = False
            else:
                if price_i > entry_price * (1 + 10*threshold) and i - entry_i <= 240:
                    pos = -1; prev_long_profit = price_i - entry_price
                elif regime != 1 and abs(z_i) <= exit_z_long and price_i > entry_price * (1 + threshold):
                    pos = 0; prev_long_profit = price_i - entry_price
                elif price_i > entry_price * (1 + 7*threshold) and i - entry_i <= 120:
                    pos = -1; prev_long_profit = price_i - entry_price
                elif regime != 1 and price_i < entry_price * (1 - threshold):
                    pos = 0; prev_long_profit = price_i - entry_price

        # ── Exit short (regime-based) ─────────────────────────────────────────
        elif pos == -1 and not short_by_ao:
            if short_by_v:
                if price_i > entry_price * 1.05:
                    pos = 0; short_by_v = False; prev_short_profit = entry_price - price_i
                elif price_i < entry_price * 0.93:
                    pos = 0; short_by_v = False; prev_short_profit = entry_price - price_i
            elif short_by_donchian:
                if price_i > entry_price * (1 + threshold) and abs(z_i) < donchian_z_max:
                    pos = 0; short_by_donchian = False; take_profit_by_donchian = False
                    prev_short_profit = entry_price - price_i
                elif price_i < entry_price * (1 - short_sl_mult * threshold):
                    take_profit_by_donchian = True; pos = 0; short_by_donchian = False
                    prev_short_profit = entry_price - price_i
            elif short_by_regime1:
                if regime == 1 and price_i < entry_price * (1 - regime1_tp_mult * threshold):
                    pos = 0; short_by_regime1 = False; prev_short_profit = entry_price - price_i
                elif price_i > entry_price * (1 + regime1_stop):
                    pos = 0; short_by_regime1 = False; prev_short_profit = entry_price - price_i
                elif hold_bar >= max_hold_regime1:
                    pos = 0; short_by_regime1 = False; prev_short_profit = entry_price - price_i
            else:
                if data["MACD"].values[i] / price_i <= macd_flip_ratio:
                    entry_price = price_i; pos = 1; entry_i = i
                    long_by_short_profit = True; prev_short_profit = entry_price - price_i
                elif price_i > entry_price * (1 + threshold):
                    pos = 0; prev_short_profit = entry_price - price_i
                elif price_i < entry_price * (1 - short_sl_mult * threshold):
                    pos = 0; prev_short_profit = entry_price - price_i

        # ====================================================================
        # ENTRY logic  (chỉ khi flat)
        # ====================================================================
        elif pos == 0:
            sl_prev = float(sl_v[i-1]) if i >= 1 and np.isfinite(sl_v[i-1]) else np.nan
            atr_i_v = float(atr_v[i])

            # ── AO short entry (ưu tiên cao) ──────────────────────────────────
            # Chỉ kích hoạt khi lệnh long trước đó lỗ (prev_long_profit < 0)
            # → thị trường không còn uptrend, mới dùng AO short
            ao_long_loss_filter = prev_long_profit < 0

            # Bước 1: phát hiện điều kiện gốc (bear_armed + giá phá swing_low)
            #         → đặt trạng thái chờ pullback (chỉ khi long trước bị lỗ)
            if not ao_triggered and bear_armed and np.isfinite(sl_prev) and price_i < sl_prev and ao_long_loss_filter:
                ao_triggered         = True
                ao_trigger_price     = price_i
                ao_max_since_trigger = price_i
                # KHÔNG vào short ngay, chỉ đánh dấu đang chờ

            # Bước 2: trong trạng thái chờ, cập nhật giá cao nhất
            if ao_triggered:
                ao_max_since_trigger = max(ao_max_since_trigger, price_i)
                # Bước 3: khi giá đã tăng đủ ao_pullback_pct từ trigger_price,
                #         sau đó giảm ao_drop_pct từ đỉnh → vào short
                pulled_up  = ao_max_since_trigger >= ao_trigger_price * (1 + ao_pullback_pct)
                dropped    = np.isfinite(ao_max_since_trigger) and price_i <= ao_max_since_trigger * (1 - ao_drop_pct)
                if pulled_up and dropped:
                    atr_i_v = float(atr_v[i])
                    pos         = -1
                    short_by_ao = True
                    bear_armed  = False
                    ao_triggered         = False
                    ao_trigger_price     = np.nan
                    ao_max_since_trigger = np.nan
                    entry_price = price_i
                    entry_i     = i
                    lo_since    = float(l_v[i])
                    trail       = (lo_since + atr_i_v * atr_stop_mult) if np.isfinite(atr_i_v) else np.nan

            # ── AO long entry (ưu tiên cao) ──────────────────────────────────
            # Chỉ kích hoạt khi lệnh short trước đó lỗ (prev_short_profit < 0)
            # → thị trường không còn downtrend, mới dùng AO long
            ao_short_loss_filter = prev_short_profit < 0

            # Bước 1: giá phá lên trên swing_high (chỉ khi short trước bị lỗ)
            sh_prev = float(sh_v[i-1]) if i >= 1 and np.isfinite(sh_v[i-1]) else np.nan
            if not ao_bull_triggered and bull_armed and np.isfinite(sh_prev) and price_i > sh_prev:
                ao_bull_triggered     = True
                ao_bull_trigger_price = price_i
                ao_min_since_trigger  = price_i
                # KHÔNG vào long ngay, chỉ đánh dấu đang chờ

            # Bước 2: cập nhật giá thấp nhất kể từ trigger
            if ao_bull_triggered:
                ao_min_since_trigger = min(ao_min_since_trigger, price_i)
                # Bước 3: giá đã giảm đủ ao_pullback_pct từ trigger_price,
                #         sau đó tăng lại ao_drop_pct từ đáy → vào long
                pulled_down = ao_min_since_trigger <= ao_bull_trigger_price * (1 - ao_pullback_pct)
                bounced     = np.isfinite(ao_min_since_trigger) and price_i >= ao_min_since_trigger * (1 + ao_drop_pct)
                if pulled_down and bounced:
                    atr_i_v = float(atr_v[i])
                    pos              = 1
                    long_by_ao       = True
                    bull_armed       = False
                    ao_bull_triggered        = False
                    ao_bull_trigger_price    = np.nan
                    ao_min_since_trigger     = np.nan
                    entry_price      = price_i
                    entry_i          = i
                    hi_since         = float(h_v[i])
                    trail            = (hi_since - atr_i_v * atr_stop_mult) if np.isfinite(atr_i_v) else np.nan

            # ── hmm_strategy entries ──────────────────────────────────────────
            if regime == 1 and z_i >= entry_z_long and mfi_i > params['t3']:
                entry_price = price_i; entry_i = i; pos = 1
                long_by_short_profit = False

            elif regime == 1 and price_i > df[price_col].values[point] * donchian_break_pct and price_i > peak_p * peak_min_ratio:
                pos = -1; entry_price = price_i; entry_i = i; short_by_donchian = True

            elif regime == -1 and i == point and take_profit_by_donchian:
                pos = -1; entry_price = price_i; entry_i = i; short_by_donchian = True

            elif z_i <= entry_z_short:
                if data["MACD"].values[i] / price_i <= macd_long_ratio:
                    entry_price = price_i; entry_i = i; pos = 1; long_by_short_profit = True
                elif prev_ma_short <= prev_ma_long and ma_short > ma_long and data[price_col].values[i - 2] > data[price_col].values[i - 1] * golden_cross_confirm:
                    entry_price = price_i; entry_i = i; pos = 1; long_by_short_profit = True
                elif mfi_i < params['t2']:
                    entry_price = price_i; entry_i = i; pos = -1

            elif regime == -1 and price_i < lower.values[i] and actual_regime == 1 and prev_long_profit > 0:
                pos = -1; entry_i = i; entry_price = price_i

            elif prev_long_profit < 0 and price_i > upper.values[i] and price_i > trough_p * trough_break_pct and price_i > lower.values[i] * lower_break_pct:
                pos = -1; entry_i = i; entry_price = price_i

            elif prev_long_profit < 0 and bars_since_peak <= bars_since_peak_max and price_i > peak_p * peak_near_ratio and prev_ma_short >= prev_ma_long and ma_short < ma_long:
                pos = -1; entry_i = i; entry_price = price_i

            elif (regime == -1 and np.isfinite(regime1_start_price)
                  and price_i > regime1_start_price * regime_confirm_x):
                pos = -1; entry_i = i; entry_price = price_i; short_by_regime1 = True

            elif (regime == -1 and np.isfinite(regime1_fast_start_price)
                  and regime1_bar_count <= min_regime1_bars
                  and price_i > regime1_fast_start_price * regime1_fast_threshold):
                pos = -1; entry_i = i; entry_price = price_i; short_by_regime1 = True

            elif prev_short_profit < -price_i * 0.04 and regime == -1:
                pos = -1; entry_i = i; entry_price = price_i

            elif prev_short_profit < -price_i * 0.02 and regime == -1 and price_i > exit_price * 0.99:
                pos = -1; entry_i = i; entry_price = price_i; short_by_v = True

            # (AO short entry được xử lý ở trên, trong khối pos == 0 entry)

        # ── Reset ao_triggered nếu đã vào lệnh bởi nguyên nhân khác ─────────
        if ao_triggered and pos != 0:
            ao_triggered         = False
            ao_trigger_price     = np.nan
            ao_max_since_trigger = np.nan

        # ── Expiration ────────────────────────────────────────────────────────
        if data['Date'].iloc[i].time() == datetime.time(14, 45):
            if pos != 0 and data['Date'].iloc[i].date() in expiration_date:
                pos = 0; trail = np.nan; short_by_ao = False
            ao_triggered = False; ao_trigger_price = np.nan; ao_max_since_trigger = np.nan

        # ── End-of-bar state updates ──────────────────────────────────────────
        prev_price    = price_i
        prev_ma_short = ma_short
        prev_ma_long  = ma_long

        if regime == 1:
            if regime1_bar_count == 0:
                regime1_fast_start_price = price_i
            regime1_bar_count += 1
        else:
            regime1_bar_count = 0

        if pos != prev_pos:
            exit_price = price_i

        hold_bar = hold_bar + 1 if prev_pos == pos else 0
        prev_pos = pos

        position.append(pos)

    df['pos'] = position
    return df

def light_gbm_strategy(data: pd.DataFrame, params=None):
    if not params:
        params = {}
        
    long_sig = params.get('long_sig', 0.5)
    short_sig = params.get('short_sig', 0.5)
    expiration_date = read_expiration_date()
    
    pos = 0
    position = []
    
    for i in range(len(data)):
        prob = data['prob'].iloc[i]
        if prob > long_sig:
            pos = 1
        elif prob < short_sig:
            pos = -1

        if data['Date'].iloc[i].time() == datetime.time(14, 45):
            if len(position) > 0:
                #reset vị thế ngày đáo hạn
                if data['Date'].iloc[i].date() in expiration_date:
                    pos = 0
        position.append(pos)

    data['pos'] = position
    return data

def svm_strategy(data: pd.DataFrame, params=None):
    if not params:
        params = {}
        
    long_sig = params.get('long_sig', 0.5)
    short_sig = params.get('short_sig', 0.5)
    expiration_date = read_expiration_date()

    y = data['Close']
    ma = y.rolling(window=63, min_periods=63).mean()
    sd = y.rolling(window=63, min_periods=63).std(ddof=0)
    z = (y - ma) / sd
    data["z"] = z
    data['sd'] = sd
    data['ma'] = ma
    
    pos = 0
    position = []
    hold_bar = 0
    max_hold_bar = params.get('max_hold_bar', 5)
    prev_pos = 0
    
    for i in range(len(data)):
        prob = data['prob'].iloc[i]
        zi = data['z'].values[i]

        if prob > long_sig:
            pos = 1
        elif prob < short_sig:
            pos = -1
        elif hold_bar > max_hold_bar:
            pos = 0
            hold_bar = 0

        if data['Date'].iloc[i].time() == datetime.time(14, 45):
            if len(position) > 0:
                #reset vị thế ngày đáo hạn
                if data['Date'].iloc[i].date() in expiration_date:
                    pos = 0

        if prev_pos == pos:
            hold_bar += 1
        
        prev_pos = pos
        position.append(pos)

    data['pos'] = position
    return data