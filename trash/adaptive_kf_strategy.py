import numpy as np
import pandas as pd
import datetime
from alpha import read_expiration_date, _atr, _adx, lowpass_filter
from ta.volume import MFIIndicator

def adaptive_kf_strategy(data: pd.DataFrame, params: dict = None) -> pd.DataFrame:
    """
    Adaptive Kalman Filter Strategy based on the State-Space Model.
    
    Params:
    - min_process_noise (q_min): lower bound for q (process noise)
    - max_process_noise (q_max): upper bound for q (process noise)
    - min_measurement_noise (r_min): lower bound for r (measurement noise)
    - max_measurement_noise (r_max): upper bound for r (measurement noise)
    - smoothing_factor (alpha): smoothing factor controlling adaptation speed
    - atr_period: ATR window length
    - atr_sma_period: SMA window length for average ATR calculation
    - trail_percent: Trailing stop percentage
    """
    if params is None:
        params = {}
        
    expiration_date = read_expiration_date()
        
    q_min = params.get('min_process_noise', 0.001)
    q_max = params.get('max_process_noise', 0.1)
    r_min = params.get('min_measurement_noise', 0.001)
    r_max = params.get('max_measurement_noise', 0.1)
    smoothing_factor = params.get('smoothing_factor', 1.0)
    
    atr_period = int(params.get('atr_period', 14))
    atr_sma_period = int(params.get('atr_sma_period', 50))
    trail_percent = float(params.get('trail_percent', 0.02))
    price_col = params.get('price_col', 'Close')
    
    df = data.copy()
    
    # Calculate ATR and its SMA
    atr = _atr(df, period=atr_period)
    avg_atr = atr.rolling(window=atr_sma_period, min_periods=1).mean()
    
    # Avoid division by zero
    avg_atr_safe = avg_atr.replace(0, np.nan)
    atr_norm = (atr / avg_atr_safe).fillna(1.0).values
    
    # MFI calculations
    t1 = params.get('t1', 0.75)
    w1 = params.get('w1', 14)
    data['Close_filtered'] = pd.Series(lowpass_filter(df['Close'], t1))
    data['MFI'] = MFIIndicator(high = df['High'], low = df['Low'], close = data['Close_filtered'], volume = df['Volume'], window=w1).money_flow_index()
    mfi_values = data['MFI'].values
    
    # Z-score calculations
    min_lookback = int(params.get('min_lookback', 10))
    max_lookback = int(params.get('max_lookback', 252))
    use_log = params.get('use_log', True)
    
    y = df[price_col].astype(float)
    if use_log:
        y = np.log(y.replace(0, np.nan)).ffill()
    else:
        y = np.log(y.pct_change()).replace([np.inf, -np.inf], np.nan).ffill()
    
    ylag = y.shift(1)
    delta = y - ylag
    
    valid = ylag.notna() & delta.notna()
    x_val = ylag[valid].values
    dy = delta[valid].values
    
    lam = np.nan
    if len(x_val) >= 20:
        # OLS with intercept: dy = lam * x + c
        X_mat = np.column_stack([x_val, np.ones_like(x_val)])
        beta, *_ = np.linalg.lstsq(X_mat, dy, rcond=None)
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
    z_scores = (y - ma) / sd
    z_values = z_scores.values
    data['zscore'] = z_scores
    
    prices = df[price_col].astype(float).values
    n = len(prices)
    
    # --- ADX for trend strength filter ---
    adx_period = int(params.get('adx_period', 14))
    adx_min    = float(params.get('adx_min', 20.0))
    adx_values = _adx(df, period=adx_period).values
    
    # --- Swing regime params ---
    swing_threshold = float(params.get('swing_threshold', 0.03))
    
    # Arrays to store states
    kf_price = np.zeros(n)
    kf_velocity = np.zeros(n)
    
    # Initialize Kalman variables
    x = np.array([[prices[0] if np.isfinite(prices[0]) else 0.0], [0.0]])
    P = np.eye(2)
    F = np.array([[1.0, 1.0], [0.0, 1.0]])
    H = np.array([[1.0, 0.0]])
    I = np.eye(2)
    
    pos = 0
    position_arr = np.zeros(n, dtype=int)
    
    highest_price = 0.0
    lowest_price = 0.0

    v_entry_long  = params.get('v_entry_long',  0.2)
    v_entry_short = params.get('v_entry_short', -0.2)
    trail_percent_long  = params.get('trail_percent_long',  0.02)
    trail_percent_short = params.get('trail_percent_short', 0.02)
    entry_z_long  = float(params.get('entry_z_long',  1.0))
    entry_z_short = float(params.get('entry_z_short', -1.3))

    # Swing regime state
    peak_p   = prices[0] if np.isfinite(prices[0]) else 0.0
    trough_p = prices[0] if np.isfinite(prices[0]) else 0.0
    actual_regime = 0  # 1 = upswing, -1 = downswing

    entry_price = 0.0
    vs = []
    for i in range(n):
        current_price = prices[i]
        MFI   = mfi_values[i]
        zi    = z_values[i]
        adx_i = adx_values[i]
        if not np.isfinite(current_price):
            position_arr[i] = pos
            continue

        # --- Update swing peak / trough ---
        if current_price > peak_p:
            peak_p = current_price
        if current_price < trough_p:
            trough_p = current_price

        # --- Determine actual swing regime ---
        if actual_regime >= 0 and current_price <= peak_p * (1 - swing_threshold):
            actual_regime = -1
            trough_p = current_price
        elif actual_regime <= 0 and current_price >= trough_p * (1 + swing_threshold):
            actual_regime = 1
            peak_p = current_price
            
        # Adaptive noise calculation
        current_atr_normalized = atr_norm[i]
        
        q_val = q_min + (q_max - q_min) * (1 - np.exp(-smoothing_factor * current_atr_normalized))
        r_val = r_min + (r_max - r_min) * (1 - np.exp(-smoothing_factor * current_atr_normalized))
        
        # Build Q and R matrices
        Q = np.array([[(q_val**2)/4, (q_val**2)/2], 
                      [(q_val**2)/2, q_val**2]])
        R = np.array([[r_val**2]])
        
        z = np.array([[current_price]])
        
        # Prediction Step
        x_pred = F @ x
        P_pred = (F @ P @ F.T) + Q
        
        # Update Step
        y = z - (H @ x_pred)
        S = (H @ P_pred @ H.T) + R
        K = P_pred @ H.T @ np.linalg.inv(S)
        
        x = x_pred + (K @ y)
        P = (I - K @ H) @ P_pred
        
        kf_price[i] = x[0, 0]
        estimated_velocity = x[1, 0]
        vs.append(estimated_velocity)
        kf_velocity[i] = estimated_velocity
        
        # Trading logic
        if pos == 0:
            trending      = np.isfinite(adx_i) and adx_i >= adx_min
            velocity_ok_long  = estimated_velocity > v_entry_long
            velocity_ok_short = estimated_velocity < v_entry_short

            if trending and velocity_ok_long and MFI > params.get('t3', 81) and (np.isfinite(zi) and zi >= entry_z_long):
                pos = 1
                highest_price = current_price
                entry_price = current_price
            elif trending and velocity_ok_short and MFI < params.get('t2', 13) and (np.isfinite(zi) and zi <= entry_z_short):
                pos = -1
                lowest_price = current_price
                entry_price = current_price
        elif pos == 1:
            highest_price = max(highest_price, current_price)
            if current_price <= highest_price * (1.0 - trail_percent_long) and MFI < params.get('t5', 37):
                pos = 0
        elif pos == -1:
            lowest_price = min(lowest_price, current_price)
            if current_price >= lowest_price * (1.0 + trail_percent_short) and MFI > params.get('t4', 59):
                pos = 0
                
        if data['Date'].iloc[i].time() == datetime.time(14, 25):
            if pos == - 1:
                pos = 0
        # Expiration date condition
        if pos != 0 and 'Date' in df.columns:
            dt_val = df['Date'].iloc[i]
            if hasattr(dt_val, "time"):
                # Commonly use 14:45 or EOD to flatten
                if dt_val.time() == datetime.time(14, 45):
                    if dt_val.date() in expiration_date:
                        pos = 0
            else:
                if dt_val.date() in expiration_date:
                    pos = 0
                    
        position_arr[i] = pos
        
    # df['vs'] = vs
    df['kf_price'] = kf_price
    df['kf_velocity'] = kf_velocity
    df['pos'] = position_arr
    
    return df


def ao_kf_strategy(data: pd.DataFrame, params: dict = None) -> pd.DataFrame:
    """
    AO TwinPeaks + MSB Entry  WITH  Kalman Filter Trailing Stop Exit.

    - Entry  : AO Twin-Peaks divergence (bullish/bearish) + Market Structure Break (MSB)
               → identical to ao_twinpeaks_msb_atrtrail_strategy
    - Exit   : KF velocity-aware percentage trailing stop + MFI filter
               → holds trade longer than the original ATR stop

    Params
    ------
    AO / MSB:
        ao_fast        (7)     Fast AO SMA period
        ao_slow        (30)    Slow AO SMA period
        swing_period   (7)     Half-width of swing detection window
    MFI:
        t1             (0.75)  Lowpass filter ratio for MFI
        w1             (14)    MFI window
        t4             (59)    MFI threshold to exit short
        t5             (37)    MFI threshold to exit long
    KF trailing stop:
        min_process_noise / max_process_noise / min_measurement_noise / max_measurement_noise / smoothing_factor
        atr_period     (14)    ATR period for adaptive KF noise
        atr_sma_period (50)    SMA period for ATR normalisation
        trail_percent_long  (0.02)
        trail_percent_short (0.02)
    """
    if params is None:
        params = {}

    df = data.copy()
    expiration_date = read_expiration_date()

    price_col = params.get('price_col', 'Close')
    n = len(df)

    # ── AO TwinPeaks indicators ───────────────────────────────────────────────
    ao_fast      = int(params.get('ao_fast',      7))
    ao_slow      = int(params.get('ao_slow',      30))
    swing_period = int(params.get('swing_period', 7))

    close  = df[price_col].astype(float)
    high   = df['High'].astype(float)
    low    = df['Low'].astype(float)

    median    = (high + low) / 2.0
    ao        = median.rolling(ao_fast).mean() - median.rolling(ao_slow).mean()
    df['ao']  = ao

    ws         = 2 * swing_period + 1
    swing_high = high.where(high == high.rolling(ws, center=True).max()).shift(swing_period).ffill()
    swing_low  = low.where(low   == low.rolling(ws,  center=True).min()).shift(swing_period).ffill()
    df['swing_high'] = swing_high
    df['swing_low']  = swing_low

    ao_v  = ao.values
    h_v   = high.values
    l_v   = low.values
    c_v   = close.values
    sh_v  = swing_high.values
    sl_v  = swing_low.values

    # ── MFI ──────────────────────────────────────────────────────────────────
    t1 = params.get('t1', 0.75)
    w1 = int(params.get('w1', 14))
    df['Close_filtered'] = pd.Series(lowpass_filter(df['Close'], t1), index=df.index)
    df['MFI'] = MFIIndicator(
        high=df['High'], low=df['Low'],
        close=df['Close_filtered'], volume=df['Volume'], window=w1
    ).money_flow_index()
    mfi_v = df['MFI'].values

    # ── Kalman Filter (adaptive noise via normalised ATR) ─────────────────────
    q_min           = params.get('min_process_noise',     0.001)
    q_max           = params.get('max_process_noise',     0.1)
    r_min           = params.get('min_measurement_noise', 0.001)
    r_max           = params.get('max_measurement_noise', 0.1)
    smoothing_factor= params.get('smoothing_factor',      1.0)
    atr_period      = int(params.get('atr_period',        14))
    atr_sma_period  = int(params.get('atr_sma_period',    50))

    atr_s       = _atr(df, period=atr_period)
    avg_atr     = atr_s.rolling(window=atr_sma_period, min_periods=1).mean()
    atr_norm    = (atr_s / avg_atr.replace(0, np.nan)).fillna(1.0).values

    prices = df[price_col].astype(float).values

    kf_price    = np.zeros(n)
    kf_velocity = np.zeros(n)
    x  = np.array([[prices[0] if np.isfinite(prices[0]) else 0.0], [0.0]])
    P  = np.eye(2)
    F  = np.array([[1.0, 1.0], [0.0, 1.0]])
    H  = np.array([[1.0, 0.0]])
    I2 = np.eye(2)

    # ── Exit params ───────────────────────────────────────────────────────────
    trail_percent_long  = float(params.get('trail_percent_long',  0.02))
    trail_percent_short = float(params.get('trail_percent_short', 0.02))
    t4 = params.get('t4', 59)  # MFI exit threshold for short
    t5 = params.get('t5', 37)  # MFI exit threshold for long

    # ── State ─────────────────────────────────────────────────────────────────
    pos           = 0
    position_arr  = np.zeros(n, dtype=int)
    highest_price = 0.0
    lowest_price  = 0.0
    entry_price   = 0.0

    bear_armed = False
    bull_armed = False
    ao_peaks,   px_peaks   = [], []
    ao_troughs, px_troughs = [], []

    # ── Main loop ─────────────────────────────────────────────────────────────
    for i in range(n):
        current_price = prices[i]
        MFI_i = float(mfi_v[i]) if np.isfinite(mfi_v[i]) else 50.0

        # ── KF update ─────────────────────────────────────────────────────────
        if np.isfinite(current_price):
            an   = atr_norm[i]
            q_v  = q_min + (q_max - q_min) * (1 - np.exp(-smoothing_factor * an))
            r_v  = r_min + (r_max - r_min) * (1 - np.exp(-smoothing_factor * an))
            Q    = np.array([[(q_v**2)/4, (q_v**2)/2], [(q_v**2)/2, q_v**2]])
            R    = np.array([[r_v**2]])
            z_kf = np.array([[current_price]])

            x_pred = F @ x
            P_pred = (F @ P @ F.T) + Q
            innov  = z_kf - (H @ x_pred)
            S      = (H @ P_pred @ H.T) + R
            K      = P_pred @ H.T @ np.linalg.inv(S)
            x      = x_pred + (K @ innov)
            P      = (I2 - K @ H) @ P_pred

            kf_price[i]    = x[0, 0]
            kf_velocity[i] = x[1, 0]

        if i < 2:
            position_arr[i] = 0
            continue

        # ── Detect AO peak / trough at bar i-1 ───────────────────────────────
        a2, a1, a0 = float(ao_v[i-2]), float(ao_v[i-1]), float(ao_v[i])
        if np.isfinite(a2) and np.isfinite(a1) and np.isfinite(a0):
            if a2 < a1 > a0:          # AO peak
                ao_peaks.append(a1);   px_peaks.append(float(h_v[i-1]))
                ao_peaks = ao_peaks[-2:]; px_peaks = px_peaks[-2:]
            if a2 > a1 < a0:          # AO trough
                ao_troughs.append(a1); px_troughs.append(float(l_v[i-1]))
                ao_troughs = ao_troughs[-2:]; px_troughs = px_troughs[-2:]

        # ── Arm on divergence ─────────────────────────────────────────────────
        if len(ao_peaks)   == 2 and px_peaks[1]   > px_peaks[0]   and ao_peaks[1]   < ao_peaks[0]:
            bear_armed = True;  bull_armed = False
            ao_peaks.clear();   px_peaks.clear()
        if len(ao_troughs) == 2 and px_troughs[1] < px_troughs[0] and ao_troughs[1] > ao_troughs[0]:
            bull_armed = True;  bear_armed = False
            ao_troughs.clear(); px_troughs.clear()

        # ── Entry on MSB ──────────────────────────────────────────────────────
        if pos == 0:
            sl_prev = float(sl_v[i-1]) if np.isfinite(sl_v[i-1]) else np.nan
            sh_prev = float(sh_v[i-1]) if np.isfinite(sh_v[i-1]) else np.nan
            c_i     = float(c_v[i])

            if bear_armed and np.isfinite(sl_prev) and c_i < sl_prev:
                pos         = -1
                bear_armed  = False
                lowest_price = c_i
                entry_price  = c_i
            elif bull_armed and np.isfinite(sh_prev) and c_i > sh_prev:
                pos           = 1
                bull_armed    = False
                highest_price = c_i
                entry_price   = c_i

        # ── Exit: KF percentage trailing stop + MFI filter ───────────────────
        elif pos == 1:
            highest_price = max(highest_price, current_price)
            # Hold longer: only exit when trailing stop is hit AND MFI confirms weakness
            if current_price <= highest_price * (1.0 - trail_percent_long) and MFI_i < t5:
                pos = 0

        elif pos == -1:
            lowest_price = min(lowest_price, current_price)
            # Hold longer: only exit when trailing stop is hit AND MFI confirms strength
            if current_price >= lowest_price * (1.0 + trail_percent_short) and MFI_i > t4:
                pos = 0

        # ── EOD / Expiration exits ────────────────────────────────────────────
        if 'Date' in df.columns:
            dt = df['Date'].iloc[i]
            if hasattr(dt, 'time'):
                if dt.time() == datetime.time(14, 25) and pos == -1:
                    pos = 0
                if dt.time() == datetime.time(14, 45) and pos != 0:
                    if dt.date() in expiration_date:
                        pos = 0

        position_arr[i] = pos

    df['kf_price']    = kf_price
    df['kf_velocity'] = kf_velocity
    df['pos']         = position_arr
    return df
