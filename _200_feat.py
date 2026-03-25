import pandas as pd
import numpy as np
from scipy import stats
from scipy.fft import fft
import warnings
warnings.filterwarnings('ignore')

# ─────────────────────────────────────────────
# UTILITIES
# ─────────────────────────────────────────────

def safe_div(a, b, fill=0.0):
    """Safe division, avoids ZeroDivisionError."""
    res = np.where(b != 0, a / b, fill)
    if isinstance(a, pd.Series):
        return pd.Series(res, index=a.index)
    elif isinstance(b, pd.Series):
        return pd.Series(res, index=b.index)
    return res

def rolling_apply(series, window, func):
    return series.rolling(window).apply(func, raw=True)

def ema(series, span):
    return series.ewm(span=span, adjust=False).mean()

def sma(series, window):
    return series.rolling(window).mean()

def stdev(series, window):
    return series.rolling(window).std()


# ════════════════════════════════════════════════════════════
# TABLE 1 — TECHNICAL INDICATORS (~80 features)
# ════════════════════════════════════════════════════════════

def build_table1_technical(df: pd.DataFrame) -> pd.DataFrame:
    """
    Input df must have columns: Open, High, Low, Close, Volume
    Assumes data is already sorted ascending by time.
    """
    out = pd.DataFrame(index=df.index)
    c = df['Close']
    o = df['Open']
    h = df['High']
    l = df['Low']
    v = df['Volume']

    # ── PRICE ──────────────────────────────────────────────
    # TEC_PR_01 — Close log return (1-bar)
    out['TEC_PR_01'] = np.log(c / c.shift(1))

    # TEC_PR_02 — Open gap return (open vs prev close)
    out['TEC_PR_02'] = np.log(o / c.shift(1))

    # TEC_PR_03 — High-Low range as % of close
    out['TEC_PR_03'] = (h - l) / c

    # TEC_PR_04 — Close location within candle (0=at low, 1=at high)
    out['TEC_PR_04'] = safe_div(c - l, h - l)

    # ── MOVING AVERAGES ────────────────────────────────────
    sma10  = sma(c, 10)
    ema20  = ema(c, 20)
    sma50  = sma(c, 50)
    sma200 = sma(c, 200)

    # TEC_MA_01 — Distance from SMA10 (z-score normalised)
    dist_sma10 = (c - sma10) / stdev(c, 10)
    out['TEC_MA_01'] = dist_sma10

    # TEC_MA_02 — Distance from EMA20 (z-score)
    dist_ema20 = (c - ema20) / stdev(c, 20)
    out['TEC_MA_02'] = dist_ema20

    # TEC_MA_03 — Distance from SMA50 (z-score)
    dist_sma50 = (c - sma50) / stdev(c, 50)
    out['TEC_MA_03'] = dist_sma50

    # TEC_MA_04 — Distance from SMA200 (z-score)
    dist_sma200 = (c - sma200) / stdev(c, 200)
    out['TEC_MA_04'] = dist_sma200

    # TEC_MA_05 — Golden Cross: 1 if SMA50 > SMA200
    out['TEC_MA_05'] = (sma50 > sma200).astype(int)

    # TEC_MA_06 — Death Cross: 1 if SMA50 < SMA200
    out['TEC_MA_06'] = (sma50 < sma200).astype(int)

    # TEC_MA_07 — HMA50 slope
    # Hull MA = WMA(2*WMA(n/2) - WMA(n), sqrt(n))
    def wma(s, n):
        weights = np.arange(1, n + 1, dtype=float)
        return s.rolling(n).apply(lambda x: np.dot(x, weights) / weights.sum(), raw=True)

    hma50 = wma(2 * wma(c, 25) - wma(c, 50), 7)
    out['TEC_MA_07'] = hma50 - hma50.shift(1)

    # TEC_MA_08 — KAMA distance (Kaufman Adaptive MA)
    def kama(series, n=10, fast=2, slow=30):
        fast_sc = 2 / (fast + 1)
        slow_sc = 2 / (slow + 1)
        kama_vals = series.copy() * np.nan
        kama_prev = series.iloc[n]
        for i in range(n, len(series)):
            direction = abs(series.iloc[i] - series.iloc[i - n])
            volatility = sum(abs(series.iloc[j] - series.iloc[j - 1])
                             for j in range(i - n + 1, i + 1))
            er = safe_div(direction, volatility) if volatility != 0 else 0
            sc = (er * (fast_sc - slow_sc) + slow_sc) ** 2
            kama_prev = kama_prev + sc * (series.iloc[i] - kama_prev)
            kama_vals.iloc[i] = kama_prev
        return kama_vals

    kama_series = kama(c)
    out['TEC_MA_08'] = (c - kama_series) / c  # normalised distance

    # ── RSI ─────────────────────────────────────────────────
    def rsi(series, period=14):
        delta = series.diff()
        gain = delta.clip(lower=0).rolling(period).mean()
        loss = (-delta.clip(upper=0)).rolling(period).mean()
        rs = safe_div(gain, loss)
        return 100 - 100 / (1 + rs)

    rsi14 = rsi(c, 14)

    # TEC_RSI_01 — RSI14 / 100
    out['TEC_RSI_01'] = rsi14 / 100

    # TEC_RSI_02 — RSI Smooth (SMA3 of RSI14) / 100
    out['TEC_RSI_02'] = sma(rsi14, 3) / 100

    # TEC_RSI_03 — RSI Divergence: +1 bull div, -1 bear div, 0 none
    # Simplified: compare price slope vs RSI slope over 5 bars
    price_slope = c - c.shift(5)
    rsi_slope   = rsi14 - rsi14.shift(5)
    conditions = [
        (price_slope < 0) & (rsi_slope > 0),
        (price_slope > 0) & (rsi_slope < 0),
    ]
    out['TEC_RSI_03'] = np.select(conditions, [1, -1], default=0)

    # ── MACD ────────────────────────────────────────────────
    macd_line   = ema(c, 12) - ema(c, 26)
    macd_signal = ema(macd_line, 9)
    macd_hist   = macd_line - macd_signal

    # TEC_MAC_01 — MACD Line (scaled by close)
    out['TEC_MAC_01'] = macd_line / c

    # TEC_MAC_02 — MACD Histogram (scaled by close)
    out['TEC_MAC_02'] = macd_hist / c

    # TEC_MAC_03 — MACD Zero Cross binary
    out['TEC_MAC_03'] = (
        (macd_line > 0) & (macd_line.shift(1) <= 0) |
        (macd_line < 0) & (macd_line.shift(1) >= 0)
    ).astype(int)

    # ── BOLLINGER BANDS ─────────────────────────────────────
    bb_mid   = sma(c, 20)
    bb_std   = stdev(c, 20)
    bb_upper = bb_mid + 2 * bb_std
    bb_lower = bb_mid - 2 * bb_std

    # TEC_BB_01 — Distance to upper band (scaled)
    out['TEC_BB_01'] = (bb_upper - c) / c

    # TEC_BB_02 — Distance to lower band (scaled)
    out['TEC_BB_02'] = (c - bb_lower) / c

    # TEC_BB_03 — Bandwidth (log scale)
    bb_width = (bb_upper - bb_lower) / bb_mid
    out['TEC_BB_03'] = np.log1p(bb_width)

    # TEC_BB_04 — %B (0 to 1 position within bands)
    out['TEC_BB_04'] = safe_div(c - bb_lower, bb_upper - bb_lower)

    # ── STOCHASTIC ──────────────────────────────────────────
    low14  = l.rolling(14).min()
    high14 = h.rolling(14).max()
    stoch_k = safe_div(c - low14, high14 - low14) * 100
    stoch_d = sma(stoch_k, 3)

    # TEC_STO_01 — %K / 100
    out['TEC_STO_01'] = stoch_k / 100

    # TEC_STO_02 — %D / 100
    out['TEC_STO_02'] = stoch_d / 100

    # ── CCI ─────────────────────────────────────────────────
    typical_price = (h + l + c) / 3
    cci_ma = sma(typical_price, 20)
    cci_mad = rolling_apply(typical_price, 20,
                            lambda x: np.mean(np.abs(x - np.mean(x))))
    cci = safe_div(typical_price - cci_ma, 0.015 * cci_mad)

    # TEC_CCI_01 — CCI scaled
    out['TEC_CCI_01'] = cci / 200  # roughly -1 to 1

    # ── ADX ─────────────────────────────────────────────────
    def adx_components(high, low, close, period=14):
        tr = pd.concat([
            high - low,
            (high - close.shift(1)).abs(),
            (low  - close.shift(1)).abs()
        ], axis=1).max(axis=1)

        plus_dm  = np.where((high.diff() > 0) & (high.diff() > -low.diff()),
                            high.diff(), 0)
        minus_dm = np.where((low.diff()  < 0) & (-low.diff() > high.diff()),
                            -low.diff(), 0)

        atr_s   = pd.Series(tr).ewm(alpha=1/period, adjust=False).mean()
        pdm_s   = pd.Series(plus_dm).ewm(alpha=1/period, adjust=False).mean()
        mdm_s   = pd.Series(minus_dm).ewm(alpha=1/period, adjust=False).mean()

        pdi = safe_div(pdm_s, atr_s) * 100
        mdi = safe_div(mdm_s, atr_s) * 100
        dx  = safe_div(np.abs(pdi - mdi), pdi + mdi) * 100
        adx_val = pd.Series(dx).ewm(alpha=1/period, adjust=False).mean()
        return adx_val, pdi, mdi

    adx_val, pdi, mdi = adx_components(h, l, c)

    # TEC_ADX_01 — ADX / 100
    out['TEC_ADX_01'] = adx_val / 100

    # TEC_ADX_02 — PDI - MDI direction
    out['TEC_ADX_02'] = (pdi - mdi) / 100

    # ── ICHIMOKU ────────────────────────────────────────────
    tenkan  = (h.rolling(9).max()  + l.rolling(9).min())  / 2
    kijun   = (h.rolling(26).max() + l.rolling(26).min()) / 2
    span_a  = ((tenkan + kijun) / 2).shift(26)
    span_b  = ((h.rolling(52).max() + l.rolling(52).min()) / 2).shift(26)
    chikou  = c.shift(-26)

    # TEC_ICH_01 — Distance to Tenkan (scaled)
    out['TEC_ICH_01'] = (c - tenkan) / c

    # TEC_ICH_02 — Distance to Kijun (scaled)
    out['TEC_ICH_02'] = (c - kijun) / c

    # TEC_ICH_03 — Cloud position: +1 above, -1 below
    cloud_top = pd.concat([span_a, span_b], axis=1).max(axis=1)
    cloud_bot = pd.concat([span_a, span_b], axis=1).min(axis=1)
    out['TEC_ICH_03'] = np.where(c > cloud_top, 1,
                         np.where(c < cloud_bot, -1, 0))

    # TEC_ICH_04 — Cloud thickness (abs log of span difference)
    out['TEC_ICH_04'] = np.log1p((span_a - span_b).abs() / c)

    # TEC_ICH_05 — Chikou position vs price 26 bars ago
    out['TEC_ICH_05'] = np.where(chikou > c, 1, -1)

    # ── PARABOLIC SAR ───────────────────────────────────────
    # Simplified: price vs lagged highest high / lowest low proxy
    psar_proxy = sma(c, 5)
    out['TEC_PAR_01'] = (c > psar_proxy).astype(int)

    # ── ATR ─────────────────────────────────────────────────
    tr_series = pd.concat([
        h - l,
        (h - c.shift(1)).abs(),
        (l - c.shift(1)).abs()
    ], axis=1).max(axis=1)

    atr14 = tr_series.ewm(alpha=1/14, adjust=False).mean()

    # TEC_ATR_01 — ATR14 (scaled by close)
    out['TEC_ATR_01'] = atr14 / c

    # TEC_ATR_02 — NATR (Normalised ATR) = ATR/Close
    out['TEC_ATR_02'] = atr14 / c  # identical to above, kept for naming

    # ── MFI ─────────────────────────────────────────────────
    tp = (h + l + c) / 3
    raw_mf = tp * v
    pos_mf = raw_mf.where(tp > tp.shift(1), 0).rolling(14).sum()
    neg_mf = raw_mf.where(tp < tp.shift(1), 0).rolling(14).sum()
    mfi = 100 - 100 / (1 + safe_div(pos_mf, neg_mf))

    # TEC_MFI_01 — MFI / 100
    out['TEC_MFI_01'] = mfi / 100

    # ── OBV ─────────────────────────────────────────────────
    obv = (np.sign(c.diff()) * v).cumsum()
    obv_slope = obv - obv.shift(5)

    # TEC_OBV_01 — OBV slope (scaled)
    out['TEC_OBV_01'] = (obv_slope - obv_slope.rolling(20).mean()) / \
                         (obv_slope.rolling(20).std() + 1e-9)

    # ── CMF ─────────────────────────────────────────────────
    mfv = safe_div((c - l) - (h - c), h - l) * v
    cmf = mfv.rolling(20).sum() / v.rolling(20).sum()

    # TEC_CMF_01
    out['TEC_CMF_01'] = cmf

    # ── VWAP DISTANCE ───────────────────────────────────────
    vwap = (tp * v).rolling(20).sum() / v.rolling(20).sum()
    out['TEC_VWAP_01'] = (c - vwap) / c

    # ── ROC ─────────────────────────────────────────────────
    out['TEC_ROC_01'] = (c - c.shift(12)) / c.shift(12)

    # ── WILLIAMS %R ─────────────────────────────────────────
    will_r = safe_div(h.rolling(14).max() - c,
                      h.rolling(14).max() - l.rolling(14).min()) * -100
    out['TEC_WIL_01'] = will_r / 100  # normalise to -1..0

    # ── ULTIMATE OSCILLATOR ─────────────────────────────────
    def ultimate_osc(high, low, close, p1=7, p2=14, p3=28):
        prev_c = close.shift(1)
        bp = close - pd.concat([low, prev_c], axis=1).min(axis=1)
        tr_ = (pd.concat([high, prev_c], axis=1).max(axis=1) -
               pd.concat([low,  prev_c], axis=1).min(axis=1))
        avg1 = bp.rolling(p1).sum() / tr_.rolling(p1).sum()
        avg2 = bp.rolling(p2).sum() / tr_.rolling(p2).sum()
        avg3 = bp.rolling(p3).sum() / tr_.rolling(p3).sum()
        return (4 * avg1 + 2 * avg2 + avg3) / 7

    out['TEC_ULT_01'] = ultimate_osc(h, l, c) / 100

    # ── KELTNER CHANNEL POSITION ────────────────────────────
    kc_mid   = ema(c, 20)
    kc_upper = kc_mid + 2 * atr14
    kc_lower = kc_mid - 2 * atr14
    out['TEC_KEL_01'] = safe_div(c - kc_lower, kc_upper - kc_lower)

    # ── DONCHIAN CHANNELS ───────────────────────────────────
    don_high = h.rolling(20).max()
    don_low  = l.rolling(20).min()

    out['TEC_DON_01'] = (don_high - c) / c   # distance to 20-period high
    out['TEC_DON_02'] = (c - don_low)  / c   # distance to 20-period low

    # ── PIVOT POINTS (daily classic) ────────────────────────
    pivot = (h.shift(1) + l.shift(1) + c.shift(1)) / 3
    r1    = 2 * pivot - l.shift(1)
    s1    = 2 * pivot - h.shift(1)

    out['TEC_PIV_01'] = (c - pivot) / c
    out['TEC_PIV_02'] = (c - r1)    / c
    out['TEC_PIV_03'] = (c - s1)    / c

    # ── VOLUME ──────────────────────────────────────────────
    v_log_ret = np.log(v / v.shift(1))
    out['TEC_OLV_01'] = v_log_ret

    vol_ma20 = sma(v, 20)
    out['TEC_VOL_02'] = safe_div(v, vol_ma20)  # volume MA ratio

    # ── CANDLESTICK PATTERNS ────────────────────────────────
    body    = (c - o).abs()
    rng     = h - l
    upper_shadow = h - pd.concat([c, o], axis=1).max(axis=1)
    lower_shadow = pd.concat([c, o], axis=1).min(axis=1) - l

    out['TEC_PAT_01'] = (body < 0.001 * c).astype(int)           # Doji
    out['TEC_PAT_02'] = (lower_shadow > 2 * body).astype(int)     # Hammer
    out['TEC_PAT_03'] = (upper_shadow > 2 * body).astype(int)     # Shooting Star

    # Engulfing
    bull_engulf = (c > o) & (c.shift(1) < o.shift(1)) & \
                  (c > o.shift(1)) & (o < c.shift(1))
    bear_engulf = (c < o) & (c.shift(1) > o.shift(1)) & \
                  (c < o.shift(1)) & (o > c.shift(1))
    out['TEC_PAT_04'] = np.where(bull_engulf, 1, np.where(bear_engulf, -1, 0))

    # Inside Bar
    out['TEC_PAT_05'] = ((h < h.shift(1)) & (l > l.shift(1))).astype(int)

    # ── Z-SCORE ─────────────────────────────────────────────
    out['TEC_ZSC_01'] = (c - sma(c, 20)) / (stdev(c, 20) + 1e-9)

    # ── STATISTICAL MOMENTS ─────────────────────────────────
    ret = np.log(c / c.shift(1))

    out['TEC_SKE_01'] = rolling_apply(ret, 20, lambda x: stats.skew(x))
    out['TEC_KUR_01'] = rolling_apply(ret, 20, lambda x: stats.kurtosis(x))

    # ── ENTROPY ─────────────────────────────────────────────
    def shannon_entropy(x):
        x = x[~np.isnan(x)]
        if len(x) == 0:
            return np.nan
        counts, _ = np.histogram(x, bins=10)
        probs = counts / counts.sum()
        probs = probs[probs > 0]
        return -np.sum(probs * np.log2(probs))

    out['TEC_NTE_01'] = rolling_apply(ret, 30, shannon_entropy)

    # ── HURST EXPONENT ──────────────────────────────────────
    def hurst(x):
        x = x[~np.isnan(x)]
        n = len(x)
        if n < 20:
            return np.nan
        lags = range(2, min(n // 2, 20))
        tau  = [np.std(np.subtract(x[lag:], x[:-lag])) for lag in lags]
        if len(tau) < 2 or np.std(np.log(lags)) == 0:
            return np.nan
        reg = np.polyfit(np.log(lags), np.log(tau), 1)
        return reg[0]

    out['TEC_HUR_01'] = rolling_apply(ret, 100, hurst)

    return out


# ════════════════════════════════════════════════════════════
# TABLE 2 — MICROSTRUCTURE (proxy from OHLCV)
# ════════════════════════════════════════════════════════════

def build_table2_microstructure(df: pd.DataFrame) -> pd.DataFrame:
    """
    True microstructure requires tick/order book data.
    We proxy all variables using OHLCV where tick data is unavailable.
    """
    out = pd.DataFrame(index=df.index)
    c = df['Close']
    o = df['Open']
    h = df['High']
    l = df['Low']
    v = df['Volume']
    ret = np.log(c / c.shift(1))

    # ── OPEN INTEREST PROXIES ───────────────────────────────
    # True OI requires exchange data; proxy with volume accumulation
    out['MIC_OI_100'] = np.log1p(v.rolling(5).sum())          # Total OI proxy
    out['MIC_OI_200'] = v.diff()  / (v.rolling(5).mean() + 1) # OI Change proxy
    out['MIC_OI_300'] = safe_div(v, v.rolling(20).mean())      # OI PC Ratio proxy

    # ── BID-ASK SPREAD PROXIES ──────────────────────────────
    # Corwin-Schultz spread estimator from high-low
    def corwin_schultz_spread(high, low):
        beta = (np.log(high / low) ** 2 +
                np.log(high.shift(1) / low.shift(1)) ** 2)
        gamma = np.log(
            pd.concat([high, high.shift(1)], axis=1).max(axis=1) /
            pd.concat([low,  low.shift(1)],  axis=1).min(axis=1)
        ) ** 2
        alpha = (np.sqrt(2 * beta) - np.sqrt(beta)) / (3 - 2 * np.sqrt(2)) - \
                np.sqrt(gamma / (3 - 2 * np.sqrt(2)))
        spread = 2 * (np.exp(alpha) - 1) / (1 + np.exp(alpha))
        return spread.clip(lower=0)

    cs_spread = corwin_schultz_spread(h, l)
    out['MIC_PRS_01'] = cs_spread
    out['MIC_PRS_02'] = sma(cs_spread, 100)  # Spread MA

    # ── ORDER BOOK DEPTH PROXIES ────────────────────────────
    # Proxy bid depth: volume when close > open (buying pressure)
    bid_vol = v.where(c >= o, v * safe_div(c - o, h - l + 1e-9))
    ask_vol = v.where(c <  o, v * safe_div(o - c, h - l + 1e-9))

    out['MIC_DEP_01'] = np.log1p(bid_vol)
    out['MIC_DEP_02'] = np.log1p(ask_vol)
    out['MIC_DEP_03'] = np.log1p(bid_vol.rolling(5).sum())
    out['MIC_DEP_04'] = np.log1p(ask_vol.rolling(5).sum())

    # ── ORDER BOOK IMBALANCE ────────────────────────────────
    obi_l1 = safe_div(bid_vol - ask_vol, bid_vol + ask_vol + 1e-9)
    out['MIC_IMB_01'] = obi_l1
    out['MIC_IMB_02'] = sma(obi_l1, 5)

    # ── BOOK SLOPE (PROXY) ───────────────────────────────────
    # Slope of buying interest using OHLC internals
    buy_slope  = safe_div(c - l, h - c + 1e-9)
    sell_slope = safe_div(h - c, c - l + 1e-9)
    out['MIC_LOS_01'] = np.log1p(buy_slope)
    out['MIC_LOS_02'] = np.log1p(sell_slope)

    # ── CANCEL RATE PROXIES (via gap between O-H/L-C) ───────
    # Proxy: large wicks relative to volume = potential spoofing
    total_wick = (h - pd.concat([c, o], axis=1).max(axis=1)) + \
                 (pd.concat([c, o], axis=1).min(axis=1) - l)
    out['MIC_CAN_01'] = safe_div(total_wick, h - l + 1e-9)
    out['MIC_CAN_02'] = sma(out['MIC_CAN_01'], 5)

    # ── TRADE ACTIVITY ──────────────────────────────────────
    out['MIC_TRD_01'] = np.log1p(v)                             # Num trades proxy
    out['MIC_TRD_02'] = safe_div(v, v.rolling(20).mean())       # Avg trade size ratio

    # ── LARGE LOT / SMALL LOT PROXIES ───────────────────────
    v_zscore = (v - sma(v, 20)) / (stdev(v, 20) + 1e-9)
    out['MIC_TRD_03'] = np.log1p(v.where(v_zscore > 1.5, 0))   # Large lot vol
    out['MIC_TRD_04'] = np.log1p(v.where(v_zscore < -0.5, 0))  # Small lot vol

    # ── FOREIGN FLOW PROXIES ─────────────────────────────────
    # In absence of foreign data, use volume deviation patterns
    net_buy = bid_vol - ask_vol
    out['MIC_FOR_01'] = (net_buy - net_buy.rolling(20).mean()) / \
                        (net_buy.rolling(20).std() + 1e-9)
    out['MIC_FOR_02'] = safe_div(bid_vol, v + 1e-9)
    out['MIC_FOR_03'] = safe_div(ask_vol, v + 1e-9)
    out['MIC_FOR_04'] = net_buy.rolling(20).sum() / \
                        (v.rolling(20).sum() + 1e-9)

    # ── PROP FLOW (PROXY) ────────────────────────────────────
    out['MIC_PRO_01'] = (c - o) / (h - l + 1e-9)  # intraday directional bias

    # ── AGGRESSOR (TICK RULE PROXY) ──────────────────────────
    tick_rule = np.sign(ret)
    out['MIC_AGG_01'] = v.where(tick_rule > 0, 0)  # aggressive buy volume
    out['MIC_AGG_02'] = v.where(tick_rule < 0, 0)  # aggressive sell volume

    # CVD — Cumulative Volume Delta
    cvd = (out['MIC_AGG_01'] - out['MIC_AGG_02']).cumsum()
    out['MIC_AGG_03'] = (cvd - cvd.rolling(20).mean()) / \
                        (cvd.rolling(20).std() + 1e-9)

    # ── AMIHUD ILLIQUIDITY ───────────────────────────────────
    out['MIC_IQL_01'] = safe_div(ret.abs(), v * c) * 1e6

    # ── HUI-HEUBEL LIQUIDITY RATIO ───────────────────────────
    out['MIC_IQL_02'] = safe_div(
        (h - l) / l,
        v / (sma(v, 5) * c)
    )

    # ── SESSION PROXIES ──────────────────────────────────────
    out['MIC_ESS_01'] = out['TEC_PR_02'] if 'TEC_PR_02' in out.columns \
                        else np.log(o / c.shift(1))  # ATO impact
    out['MIC_ESS_02'] = (c - o) / o  # ATC impact proxy

    # ── TIME TO EXPIRY PROXY ─────────────────────────────────
    # Cyclical: simulate days-to-expiry within a 30-day cycle
    out['MIC_TTT_01'] = (30 - (pd.Series(range(len(df)), index=df.index) % 30))

    # ── VOLUME PROFILE PROXIES ───────────────────────────────
    # POC: price level with highest volume in rolling 20 bars
    poc_price = rolling_apply(
        pd.Series(c.values * v.values, index=c.index), 20,
        lambda x: x[-1]
    )
    out['MIC_VP_01'] = (c - poc_price.rolling(20).mean()) / c    # POC distance
    out['MIC_VP_02'] = (c - c.rolling(20).quantile(0.85)) / c    # Value Area High
    out['MIC_VP_03'] = (c - c.rolling(20).quantile(0.15)) / c    # Value Area Low

    # T+0 Flow estimate
    out['MIC_TT_01'] = ret.rolling(3).sum() * v.rolling(3).mean() / \
                       (v.rolling(20).mean() + 1e-9)

    # ── NOISE RATIO ─────────────────────────────────────────
    out['MIC_NOI_01'] = safe_div(
        ret.rolling(5).std(),
        (h - l).rolling(5).mean() / c
    )

    # ── TRADE VELOCITY & PRICE ACCELERATION ─────────────────
    out['MIC_ELV_01'] = ret / (tr_series := pd.concat([
        h - l,
        (h - c.shift(1)).abs(),
        (l - c.shift(1)).abs()
    ], axis=1).max(axis=1) + 1e-9)

    out['MIC_ELV_02'] = ret.diff()  # price acceleration

    # ── PIN / VPIN PROXY (ORDER FLOW TOXICITY) ───────────────
    # Simplified: abs(CVD change) / total volume
    buy_vol_roll  = out['MIC_AGG_01'].rolling(50).sum()
    sell_vol_roll = out['MIC_AGG_02'].rolling(50).sum()
    total_roll    = v.rolling(50).sum()
    out['MIC_PIN_01'] = safe_div((buy_vol_roll - sell_vol_roll).abs(), total_roll)
    out['MIC_VPI_01'] = out['MIC_PIN_01'].rolling(10).mean()  # VPIN smoothed

    # ── L1 QUOTE LIFETIME PROXY ──────────────────────────────
    # Proxy: inverse of tick frequency (large bar + high vol = short life)
    out['MIC_IVL_01'] = 1 / (np.log1p(v) * out['MIC_NOI_01'].abs() + 1e-9)

    # ── WAP PRICE ────────────────────────────────────────────
    out['MIC_WAP_01'] = (c - (h * bid_vol + l * ask_vol) /
                         (v + 1e-9)) / c

    # ── DEEP MARKET BIAS / ICEBERG / SPOOFING PROXIES ───────
    out['MIC_DMB_01'] = obi_l1.rolling(5).mean() - obi_l1  # hidden intent proxy
    out['MIC_ICE_01'] = (v_zscore > 2).astype(int)         # iceberg detection
    out['MIC_SPO_01'] = out['MIC_CAN_01'] * (1 - obi_l1.abs())  # spoofing index

    # ── ARBITRAGE OPPORTUNITY COUNT ──────────────────────────
    basis_proxy = c - (o + h + l) / 3
    out['MIC_ARB_01'] = (basis_proxy.abs() > basis_proxy.abs().rolling(20).mean()
                         + basis_proxy.abs().rolling(20).std()).astype(int).rolling(5).sum()

    return out


# ════════════════════════════════════════════════════════════
# TABLE 3 — MACRO (proxy features from price data)
# ════════════════════════════════════════════════════════════

def build_table3_macro(df: pd.DataFrame) -> pd.DataFrame:
    """
    True macro requires external data feeds.
    Here we build the feature SHELLS — when you join external data
    (SBV rates, FX, VIX, etc.) simply assign it to the matching column.
    Where possible, proxies are derived from OHLCV.
    """
    out = pd.DataFrame(index=df.index)
    c = df['Close']
    v = df['Volume']
    ret = np.log(c / c.shift(1))

    # ── FX PROXIES ───────────────────────────────────────────
    # Without real FX data: approximate USD/VND pressure via
    # high-return + high-volume → foreign buy; vice versa
    for col, fill in [
        ('MAC_FX_01', np.nan),  # SBV central rate — feed externally
        ('MAC_FX_02', np.nan),  # VCB spot        — feed externally
        ('MAC_FX_03', np.nan),  # Black market    — feed externally
        ('MAC_FX_04', np.nan),  # DXY Index       — feed externally
    ]:
        out[col] = fill

    # ── INTEREST RATE PROXIES ────────────────────────────────
    for col in ['MAC_IR_01', 'MAC_IR_02', 'MAC_IR_03', 'MAC_IR_04']:
        out[col] = np.nan  # interbank rates — feed externally

    # ── BOND YIELD PROXIES ───────────────────────────────────
    for col in ['MAC_BD_01', 'MAC_BD_02', 'MAC_BD_03', 'MAC_BD_04']:
        out[col] = np.nan

    # ── INFLATION / GDP / PMI ────────────────────────────────
    for col in ['MAC_CPI_01', 'MAC_GDP_01', 'MAC_PMI_01',
                'MAC_FDI_01', 'MAC_FDI_02', 'MAC_TRD_01',
                'MAC_CRE_01', 'MAC_M2_01']:
        out[col] = np.nan

    # ── GLOBAL MARKET PROXIES ────────────────────────────────
    for col in ['MAC_GLO_01', 'MAC_GLO_02', 'MAC_GLO_03', 'MAC_GLO_04']:
        out[col] = np.nan

    # ── COMMODITY PROXIES ────────────────────────────────────
    out['MAC_COM_01'] = np.nan  # Brent Oil
    out['MAC_COM_02'] = np.nan  # Gold

    # ── INTERNAL MARKET PROXIES (derived from price only) ───
    # Market momentum as proxy for VN30/VNI when only one ticker available
    out['MAC_VN3_01'] = ret.rolling(5).sum()   # Short-term momentum
    out['MAC_VN3_02'] = ret.rolling(20).sum()  # Medium-term momentum

    # ── SECTOR PROXIES ───────────────────────────────────────
    # Without sector data, use rolling return regimes
    out['MAC_SEC_01'] = np.nan  # Bank index     — feed externally
    out['MAC_SEC_02'] = np.nan  # Real Estate    — feed externally
    out['MAC_SEC_03'] = np.nan  # Retail index   — feed externally

    # ── CONSTITUENT STOCK PROXIES ────────────────────────────
    for col in ['MAC_STK_01', 'MAC_STK_02', 'MAC_STK_03',
                'MAC_STK_04', 'MAC_STK_05', 'MAC_STK_06',
                'MAC_STK_07', 'MAC_STK_08']:
        out[col] = np.nan

    # ── ETF PROXIES ──────────────────────────────────────────
    out['MAC_ETF_01'] = np.nan
    out['MAC_ETF_02'] = np.nan
    out['MAC_ETF_03'] = np.nan

    # ── FOREIGN OWNERSHIP / VALUATION ───────────────────────
    out['MAC_FOL_01'] = np.nan
    out['MAC_DIV_01'] = np.nan
    out['MAC_PE_01']  = np.nan
    out['MAC_PB_01']  = np.nan
    out['MAC_EPS_01'] = np.nan

    # ── CREDIT DEFAULT SWAP ──────────────────────────────────
    out['MAC_CDS_01'] = np.nan

    # ── EVENT DUMMIES ────────────────────────────────────────
    out['MAC_EVT_01'] = 0  # FOMC meeting dummy — fill from calendar
    out['MAC_EVT_02'] = 0  # VN30 rebalance dummy

    # ── DERIVED INTERNAL PROXIES (non-null) ──────────────────
    # Volatility regime as macro risk proxy
    vol_20 = ret.rolling(20).std() * np.sqrt(252)
    out['MAC_PROXY_VOL']    = vol_20
    out['MAC_PROXY_TREND']  = ret.rolling(60).sum()
    out['MAC_PROXY_REGIME'] = (vol_20 > vol_20.rolling(60).median()).astype(int)

    return out


# ════════════════════════════════════════════════════════════
# TABLE 4 — ADVANCED & ALTERNATIVE FEATURES
# ════════════════════════════════════════════════════════════

def build_table4_advanced(df: pd.DataFrame) -> pd.DataFrame:
    out = pd.DataFrame(index=df.index)
    c = df['Close']
    o = df['Open']
    h = df['High']
    l = df['Low']
    v = df['Volume']
    ret = np.log(c / c.shift(1))

    # ── NLP SENTIMENT (shells — fill from crawlers) ──────────
    out['ADV_NLP_01'] = np.nan  # CafeF sentiment
    out['ADV_NLP_02'] = np.nan  # VStock sentiment
    out['ADV_NLP_03'] = np.nan  # Panic keyword count
    out['ADV_NLP_04'] = np.nan  # Forum buzz count

    # ── GARCH CONDITIONAL VOLATILITY ─────────────────────────
    def garch11_volatility(returns, omega=1e-6, alpha=0.1, beta=0.85):
        """Simple GARCH(1,1) estimation via fixed params."""
        sigma2 = np.full(len(returns), returns.var())
        for t in range(1, len(returns)):
            r = returns.iloc[t - 1] if not np.isnan(returns.iloc[t - 1]) else 0
            sigma2[t] = omega + alpha * r**2 + beta * sigma2[t - 1]
        return pd.Series(np.sqrt(sigma2), index=returns.index)

    garch_sigma = garch11_volatility(ret)
    out['ADV_GCH_01'] = garch_sigma
    out['ADV_GCH_02'] = (ret - ret.rolling(5).mean()) / (garch_sigma + 1e-9)  # GARCH residuals

    # ── ARIMA COMPONENTS (AR(1) proxy) ───────────────────────
    ar1_coef = ret.rolling(20).apply(
        lambda x: np.polyfit(range(len(x) - 1), x[1:], 1)[0], raw=True
    )
    out['ADV_ARI_01'] = ar1_coef * c.shift(1) + c.shift(1)  # AR forecast
    out['ADV_ARI_02'] = ret - ar1_coef.shift(1) * ret.shift(1)  # AR residuals

    # ── FFT COMPONENTS ───────────────────────────────────────
    def fft_components(series, window=64):
        low_freq  = pd.Series(np.nan, index=series.index)
        high_freq = pd.Series(np.nan, index=series.index)
        vals = series.values
        for i in range(window, len(vals) + 1):
            segment = vals[i - window:i]
            if np.any(np.isnan(segment)):
                continue
            F = fft(segment)
            freqs = np.fft.fftfreq(window)
            # Low freq = bottom 10% of spectrum
            low_mask  = np.abs(freqs) < 0.1
            high_mask = np.abs(freqs) > 0.1
            F_low  = F.copy(); F_low[~low_mask]   = 0
            F_high = F.copy(); F_high[~high_mask] = 0
            low_freq.iloc[i - 1]  = np.real(np.fft.ifft(F_low)[-1])
            high_freq.iloc[i - 1] = np.real(np.fft.ifft(F_high)[-1])
        return low_freq, high_freq

    fft_low, fft_high = fft_components(c)
    out['ADV_FFT_01'] = fft_low
    out['ADV_FFT_02'] = fft_high

    # ── WAVELET PROXIES (using Haar-like decomposition) ──────
    def haar_decompose(series):
        vals = series.values.copy().astype(float)
        n = len(vals)
        detail   = np.full(n, np.nan)
        approx   = np.full(n, np.nan)
        for i in range(2, n):
            detail[i] = (vals[i] - vals[i - 1]) / np.sqrt(2)
            approx[i] = (vals[i] + vals[i - 1]) / np.sqrt(2)
        return (pd.Series(detail, index=series.index),
                pd.Series(approx,  index=series.index))

    wav_detail, wav_approx = haar_decompose(c)
    out['ADV_WAV_01'] = wav_detail
    out['ADV_WAV_02'] = wav_approx

    # ── LAG FEATURES ─────────────────────────────────────────
    out['ADV_LAG_01'] = ret.shift(1)   # lag-1 return
    out['ADV_LAG_02'] = ret.shift(2)   # lag-2 return
    out['ADV_LAG_03'] = np.log(v / v.shift(1)).shift(1)  # lag-1 volume return

    # ── INTERACTION FEATURES ─────────────────────────────────
    out['ADV_NTI_01'] = c * v / (c.rolling(20).mean() * v.rolling(20).mean())  # price×vol
    out['ADV_NTI_02'] = np.nan  # Basis × OI — needs external data
    out['ADV_NTI_03'] = np.nan  # FX × Foreign Flow — needs external data

    # ── BETA / CORRELATION (self-rolling, vs lagged) ─────────
    def rolling_beta(y, x, window=20):
        cov  = y.rolling(window).cov(x)
        varx = x.rolling(window).var()
        return safe_div(cov, varx)

    out['ADV_COR_01'] = ret.rolling(20).corr(ret.shift(1))     # autocorrelation
    out['ADV_COR_02'] = rolling_beta(ret, ret.rolling(20).mean().shift(1))  # beta proxy

    # ── STRUCTURAL DUMMIES ───────────────────────────────────
    out['ADV_SYS_01'] = (df.index >= '2025-05-05').astype(int)  # KRX switch
    out['ADV_SYS_02'] = 0  # T+2 settlement dummy (set to 1 for old regime)

    # ── SEASONAL / CALENDAR EFFECTS ──────────────────────────
    idx = df.index
    if hasattr(idx, 'month'):
        out['ADV_SEA_01'] = idx.month
        out['ADV_SEA_02'] = idx.dayofweek
        if hasattr(idx, 'hour'):
            out['ADV_SEA_03'] = idx.hour
        else:
            out['ADV_SEA_03'] = 0
    else:
        out['ADV_SEA_01'] = 0
        out['ADV_SEA_02'] = 0
        out['ADV_SEA_03'] = 0

    # ── ICHIMOKU COMPOSITE SCORE ─────────────────────────────
    tenkan  = (df['High'].rolling(9).max()  + df['Low'].rolling(9).min())  / 2
    kijun   = (df['High'].rolling(26).max() + df['Low'].rolling(26).min()) / 2
    span_a  = ((tenkan + kijun) / 2).shift(26)
    span_b  = ((df['High'].rolling(52).max() + df['Low'].rolling(52).min()) / 2).shift(26)

    ichi_score = (
        (c > tenkan).astype(int) +
        (c > kijun).astype(int) +
        (c > pd.concat([span_a, span_b], axis=1).max(axis=1)).astype(int) +
        (tenkan > kijun).astype(int)
    )
    out['ADV_ECT_01'] = ichi_score

    # ── TREND COMPOSITE SCORE ────────────────────────────────
    sma50  = c.rolling(50).mean()
    sma200 = c.rolling(200).mean()
    ema20  = c.ewm(span=20, adjust=False).mean()
    macd_l = c.ewm(span=12, adjust=False).mean() - c.ewm(span=26, adjust=False).mean()

    trend_score = (
        (c > sma50).astype(int) +
        (c > sma200).astype(int) +
        (c > ema20).astype(int) +
        (macd_l > 0).astype(int)
    )
    out['ADV_TEC_02'] = trend_score

    # ── RISK METRICS ─────────────────────────────────────────
    out['ADV_RIS_01'] = ret.rolling(252).apply(
        lambda x: np.percentile(x, 5), raw=True
    )  # Historical VaR 95%

    out['ADV_RIS_02'] = ret.rolling(252).apply(
        lambda x: x[x <= np.percentile(x, 5)].mean(), raw=True
    )  # Expected Shortfall

    # ── LIQUIDITY RISK ───────────────────────────────────────
    cs_spread = (2 * (df['High'] - df['Low'])) / (df['High'] + df['Low'] + 1e-9)
    out['ADV_LIQ_01'] = stdev(cs_spread, 20)

    # ── ACCOUNT GROWTH / MARGIN ──────────────────────────────
    out['ADV_ACC_01'] = np.nan  # New accounts — external
    out['ADV_MAR_01'] = np.nan  # Margin balance — external

    # ── FUND DISCOUNT TO NAV ─────────────────────────────────
    out['ADV_NAV_01'] = np.nan  # External fund data

    # ── FUTURES TERM STRUCTURE ───────────────────────────────
    out['ADV_FUT_01'] = np.nan  # Roll yield  — external
    out['ADV_FUT_02'] = np.nan  # OI rank     — external
    out['ADV_FUT_03'] = np.nan  # Basis rank  — external

    # ── ADVANCED VOLATILITY ESTIMATORS ──────────────────────
    # Yang-Zhang Volatility
    def yang_zhang_vol(open_, high, low, close, window=20):
        k = 0.34 / (1.34 + (window + 1) / (window - 1))
        cc = np.log(close / close.shift(1))
        co = np.log(open_ / close.shift(1))
        oc = np.log(close / open_)
        oh = np.log(high  / open_)
        ol = np.log(low   / open_)
        sigma_oc = stdev(oc, window)
        sigma_co = stdev(co, window)
        rs = (oh * (oh - oc) + ol * (ol - oc)).rolling(window).mean()
        return np.sqrt(sigma_co**2 + k * sigma_oc**2 + (1 - k) * rs)

    out['ADV_VOL_01'] = yang_zhang_vol(o, h, l, c)

    # Parkinson Volatility
    out['ADV_VOL_02'] = np.sqrt(
        np.log(h / l).pow(2).rolling(20).mean() / (4 * np.log(2))
    )

    # Garman-Klass Volatility
    out['ADV_VOL_03'] = np.sqrt(
        (0.5 * np.log(h / l).pow(2) -
         (2 * np.log(2) - 1) * np.log(c / o).pow(2)).rolling(20).mean()
    )

    # ── TAIL RATIO ───────────────────────────────────────────
    out['ADV_TAI_01'] = ret.rolling(252).apply(
        lambda x: np.percentile(x, 95) / abs(np.percentile(x, 5) + 1e-9),
        raw=True
    )

    return out


# ════════════════════════════════════════════════════════════
# MASTER BUILDER
# ════════════════════════════════════════════════════════════

def build_all_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Accepts a DataFrame with columns: Open, High, Low, Close, Volume
    Returns a wide DataFrame of ~200 engineered features.
    """
    df = df.copy()
    df.sort_index(inplace=True)

    # Validate required columns
    required = {'Open', 'High', 'Low', 'Close', 'Volume'}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Missing columns: {missing}")

    print("Building Table 1: Technical Indicators...")
    t1 = build_table1_technical(df)

    print("Building Table 2: Microstructure Proxies...")
    t2 = build_table2_microstructure(df)

    print("Building Table 3: Macro Features (shells)...")
    t3 = build_table3_macro(df)

    print("Building Table 4: Advanced & Alternative...")
    t4 = build_table4_advanced(df)

    result = pd.concat([t1, t2, t3, t4], axis=1)
    print(f"\n✓ Total features built: {result.shape[1]}")
    print(f"  Shape: {result.shape}")
    print(f"  NaN columns (external feeds needed): "
          f"{result.isna().all().sum()}")

    return result


# ════════════════════════════════════════════════════════════
# OPTIONAL: FILL EXTERNAL DATA
# ════════════════════════════════════════════════════════════

def fill_external_data(features: pd.DataFrame,
                       external: dict) -> pd.DataFrame:
    """
    Merge external time-series into the feature DataFrame.
    
    Parameters
    ----------
    features : DataFrame from build_all_features()
    external : dict mapping feature column names to pd.Series
               e.g. {'MAC_FX_01': usdvnd_series, 'MAC_VIX': vix_series}
    
    Returns
    -------
    Updated features DataFrame
    """
    out = features.copy()
    for col, series in external.items():
        if col in out.columns:
            aligned = series.reindex(out.index, method='ffill')
            out[col] = aligned
        else:
            print(f"Warning: {col} not found in features, skipping.")
    return out


# ════════════════════════════════════════════════════════════
# EXAMPLE USAGE
# ════════════════════════════════════════════════════════════

def test_table_building():
    # --- Generate synthetic OHLCV data for demo ---
    np.random.seed(42)
    n = 1000
    dates = pd.date_range('2022-01-01', periods=n, freq='B')

    close = 1200 + np.cumsum(np.random.randn(n) * 5)
    open_ = close + np.random.randn(n) * 2
    high  = np.maximum(close, open_) + np.abs(np.random.randn(n) * 3)
    low   = np.minimum(close, open_) - np.abs(np.random.randn(n) * 3)
    vol   = np.abs(np.random.randn(n) * 500_000 + 2_000_000)

    df_raw = pd.DataFrame({
        'Open':   open_,
        'High':   high,
        'Low':    low,
        'Close':  close,
        'Volume': vol
    }, index=dates)

    # Build all features
    features = build_all_features(df_raw)

    # Inspect
    print("\nFeature sample (first 5 non-null rows, first 10 cols):")
    print(features.dropna(how='all').head(5).iloc[:, :10].round(4))

    print("\nFeature groups summary:")
    tec_cols = [c for c in features.columns if c.startswith('TEC')]
    mic_cols = [c for c in features.columns if c.startswith('MIC')]
    mac_cols = [c for c in features.columns if c.startswith('MAC')]
    adv_cols = [c for c in features.columns if c.startswith('ADV')]

    print(f"  Table 1 (Technical):      {len(tec_cols):>3} features")
    print(f"  Table 2 (Microstructure): {len(mic_cols):>3} features")
    print(f"  Table 3 (Macro):          {len(mac_cols):>3} features")
    print(f"  Table 4 (Advanced):       {len(adv_cols):>3} features")
    print(f"  TOTAL:                    {len(features.columns):>3} features")


import pandas as pd
import numpy as np
import lightgbm as lgb
from sklearn.model_selection import TimeSeriesSplit
from sklearn.metrics import (classification_report, roc_auc_score,
                              precision_recall_curve, confusion_matrix)
from sklearn.preprocessing import RobustScaler
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
warnings.filterwarnings('ignore')

from hmmlearn.hmm import GaussianHMM
from scipy.optimize import linear_sum_assignment

# ════════════════════════════════════════════════════════════
# 1. LOAD DATA & BUILD FEATURES
# ════════════════════════════════════════════════════════════

def load_and_prepare(path: str) -> pd.DataFrame:
    df = pd.read_csv(path, index_col=0, parse_dates=True)
    df.sort_index(inplace=True)

    # Chuẩn hoá tên cột
    df.columns = [c.strip().capitalize() for c in df.columns]
    required = {'Open', 'High', 'Low', 'Close', 'Volume'}
    missing  = required - set(df.columns)
    if missing:
        raise ValueError(f"Thiếu cột: {missing}")

    return df


# ════════════════════════════════════════════════════════════
# 2. TARGET VARIABLE
#    1 giờ = 4 nến 15 phút  →  shift(-4)
# ════════════════════════════════════════════════════════════

def make_target(df: pd.DataFrame,
                forward_bars: int = 4,
                threshold_pct: float = 0.0) -> pd.Series:
    """
    Binary target:
        1 = Giá đóng cửa sau `forward_bars` nến > giá hiện tại + threshold
        0 = ngược lại

    threshold_pct = 0.0  → predict up vs not-up
    threshold_pct = 0.1  → chỉ label 1 nếu tăng > 0.1%
    """
    future_ret = df['Close'].shift(-forward_bars) / df['Close'] - 1
    target = (future_ret > threshold_pct / 100).astype(int)
    return target.rename('target')


# ════════════════════════════════════════════════════════════
# 3. FEATURE ENGINEERING (15-min native)
# ════════════════════════════════════════════════════════════



def build_features(df: pd.DataFrame) -> pd.DataFrame:
    c, o, h, l, v = df['Close'], df['Open'], df['High'], df['Low'], df['Volume']
    ret = np.log(c / c.shift(1))
    feat = pd.DataFrame(index=df.index)

    # ── PRICE RETURNS ────────────────────────────────────────
    feat['ret_1']   = ret
    feat['ret_2']   = ret.shift(1)
    feat['ret_3']   = ret.shift(2)
    feat['ret_4']   = ret.shift(3)          # lag 1h
    feat['ret_8']   = ret.shift(7)          # lag 2h
    feat['ret_16']  = ret.shift(15)         # lag 4h
    feat['ret_32']  = ret.shift(31)         # lag 8h

    # Rolling returns
    feat['ret_4bar']  = np.log(c / c.shift(4))   # 1h
    feat['ret_8bar']  = np.log(c / c.shift(8))   # 2h
    feat['ret_16bar'] = np.log(c / c.shift(16))  # 4h
    feat['ret_32bar'] = np.log(c / c.shift(32))  # 8h

    # ── CANDLE ANATOMY ───────────────────────────────────────
    feat['open_gap']      = np.log(o / c.shift(1))
    feat['hl_range']      = (h - l) / c
    feat['close_loc']     = safe_div(c - l, h - l)  # 0=low, 1=high
    feat['body_ratio']    = (c - o).abs() / (h - l + 1e-9)
    feat['upper_shadow']  = (h - pd.concat([c, o], axis=1).max(axis=1)) / (h - l + 1e-9)
    feat['lower_shadow']  = (pd.concat([c, o], axis=1).min(axis=1) - l) / (h - l + 1e-9)
    feat['bull_candle']   = (c > o).astype(int)

    # ── MOVING AVERAGES ──────────────────────────────────────
    for n in [5, 10, 20, 50, 100]:
        feat[f'dist_sma{n}']  = (c - sma(c, n)) / c
        feat[f'dist_ema{n}']  = (c - ema(c, n)) / c

    feat['sma5_cross_sma20']  = (sma(c, 5) > sma(c, 20)).astype(int)
    feat['sma20_cross_sma50'] = (sma(c, 20) > sma(c, 50)).astype(int)
    feat['golden_cross']      = (sma(c, 50) > sma(c, 100)).astype(int)

    # ── RSI ─────────────────────────────────────────────────
    def rsi(s, n=14):
        d = s.diff()
        g = d.clip(lower=0).rolling(n).mean()
        ls = (-d.clip(upper=0)).rolling(n).mean()
        rs = safe_div(g.values, ls.values)
        return pd.Series(100 - 100 / (1 + rs), index=s.index)

    feat['rsi_7']       = rsi(c, 7)  / 100
    feat['rsi_14']      = rsi(c, 14) / 100
    feat['rsi_21']      = rsi(c, 21) / 100
    feat['rsi_smooth']  = sma(rsi(c, 14), 3) / 100

    # RSI divergence proxy
    p_slope   = c - c.shift(5)
    rsi_slope = rsi(c, 14) - rsi(c, 14).shift(5)
    feat['rsi_divergence'] = np.select(
        [(p_slope < 0) & (rsi_slope > 0),
         (p_slope > 0) & (rsi_slope < 0)],
        [1, -1], default=0
    )

    # ── MACD ─────────────────────────────────────────────────
    macd_line   = ema(c, 12) - ema(c, 26)
    macd_signal = ema(macd_line, 9)
    macd_hist   = macd_line - macd_signal

    feat['macd_line']   = macd_line   / c
    feat['macd_hist']   = macd_hist   / c
    feat['macd_signal_cross'] = (
        (macd_line > macd_signal) & (macd_line.shift(1) <= macd_signal.shift(1))
    ).astype(int) - (
        (macd_line < macd_signal) & (macd_line.shift(1) >= macd_signal.shift(1))
    ).astype(int)

    # ── BOLLINGER BANDS ──────────────────────────────────────
    bb_mid   = sma(c, 20)
    bb_std   = stdev(c, 20)
    bb_upper = bb_mid + 2 * bb_std
    bb_lower = bb_mid - 2 * bb_std

    feat['bb_pct_b']   = safe_div(c - bb_lower, bb_upper - bb_lower)
    feat['bb_width']   = (bb_upper - bb_lower) / bb_mid
    feat['bb_dist_up'] = (bb_upper - c) / c
    feat['bb_dist_lo'] = (c - bb_lower) / c

    # ── STOCHASTIC ───────────────────────────────────────────
    low14   = l.rolling(14).min()
    high14  = h.rolling(14).max()
    stoch_k = pd.Series(safe_div(c - low14, high14 - low14) * 100, index=c.index)
    stoch_d = sma(stoch_k, 3)
    feat['stoch_k']    = stoch_k / 100
    feat['stoch_d']    = stoch_d / 100
    feat['stoch_diff'] = (stoch_k - stoch_d) / 100

    # ── ATR & VOLATILITY ─────────────────────────────────────
    tr = pd.concat([
        h - l,
        (h - c.shift(1)).abs(),
        (l - c.shift(1)).abs()
    ], axis=1).max(axis=1)

    atr14 = tr.ewm(alpha=1/14, adjust=False).mean()
    feat['atr14']  = atr14 / c
    feat['natr14'] = atr14 / c

    for n in [5, 10, 20]:
        feat[f'vol_std{n}']  = stdev(ret, n)
        feat[f'vol_roll{n}'] = stdev(ret, n) * np.sqrt(n)

    # Volatility ratio (current vs historical)
    feat['vol_ratio'] = stdev(ret, 5) / (stdev(ret, 20) + 1e-9)

    # Parkinson volatility
    feat['parkinson_vol'] = np.sqrt(
        np.log(h / l).pow(2).rolling(20).mean() / (4 * np.log(2))
    )

    # ── CCI ──────────────────────────────────────────────────
    tp     = (h + l + c) / 3
    cci_ma = sma(tp, 20)
    cci_mad = tp.rolling(20).apply(
        lambda x: np.mean(np.abs(x - np.mean(x))), raw=True
    )
    feat['cci'] = safe_div(tp - cci_ma, 0.015 * cci_mad) / 200

    # ── ADX ──────────────────────────────────────────────────
    plus_dm  = np.where((h.diff() > 0) & (h.diff() > -l.diff()), h.diff(), 0)
    minus_dm = np.where((l.diff() < 0) & (-l.diff() > h.diff()), -l.diff(), 0)
    atr_s    = pd.Series(tr.values).ewm(alpha=1/14, adjust=False).mean().values
    pdi = pd.Series(safe_div(
        pd.Series(plus_dm).ewm(alpha=1/14, adjust=False).mean().values, atr_s
    ) * 100, index=c.index)
    mdi = pd.Series(safe_div(
        pd.Series(minus_dm).ewm(alpha=1/14, adjust=False).mean().values, atr_s
    ) * 100, index=c.index)
    dx  = safe_div(np.abs(pdi - mdi), pdi + mdi) * 100
    adx = pd.Series(dx).ewm(alpha=1/14, adjust=False).mean().values

    feat['adx']       = adx / 100
    feat['pdi_mdi']   = (pdi - mdi) / 100

    # ── ICHIMOKU ─────────────────────────────────────────────
    tenkan = (h.rolling(9).max()  + l.rolling(9).min())  / 2
    kijun  = (h.rolling(26).max() + l.rolling(26).min()) / 2
    span_a = ((tenkan + kijun) / 2).shift(26)
    span_b = ((h.rolling(52).max() + l.rolling(52).min()) / 2).shift(26)

    feat['ichi_tenkan_dist'] = (c - tenkan) / c
    feat['ichi_kijun_dist']  = (c - kijun)  / c
    cloud_top = pd.concat([span_a, span_b], axis=1).max(axis=1)
    cloud_bot = pd.concat([span_a, span_b], axis=1).min(axis=1)
    feat['ichi_cloud_pos']  = np.where(c > cloud_top, 1,
                              np.where(c < cloud_bot, -1, 0))
    feat['ichi_cloud_thick'] = np.log1p((span_a - span_b).abs() / (c + 1e-9))

    # ── VOLUME FEATURES ──────────────────────────────────────
    feat['vol_log_ret']   = np.log(v / v.shift(1))
    feat['vol_ma_ratio']  = safe_div(v, sma(v, 20))
    feat['vol_ma5_ratio'] = safe_div(v, sma(v, 5))
    feat['vol_zscore']    = (v - sma(v, 20)) / (stdev(v, 20) + 1e-9)

    # OBV
    obv = (np.sign(ret) * v).cumsum()
    feat['obv_slope'] = (obv - obv.shift(4)) / (obv.rolling(20).std() + 1e-9)

    # CMF
    mfv = safe_div((c - l) - (h - c), h - l) * v
    feat['cmf'] = mfv.rolling(20).sum() / (v.rolling(20).sum() + 1e-9)

    # MFI
    tp_delta  = tp - tp.shift(1)
    pos_mf = (tp * v).where(tp_delta > 0, 0).rolling(14).sum()
    neg_mf = (tp * v).where(tp_delta < 0, 0).rolling(14).sum()
    feat['mfi'] = (100 - 100 / (1 + safe_div(pos_mf, neg_mf))) / 100

    # VWAP distance
    vwap = (tp * v).rolling(20).sum() / (v.rolling(20).sum() + 1e-9)
    feat['vwap_dist'] = (c - vwap) / c

    # ── MICROSTRUCTURE PROXIES ───────────────────────────────
    bid_vol = v * safe_div(c - l, h - l + 1e-9)
    ask_vol = v * safe_div(h - c, h - l + 1e-9)
    obi     = safe_div(bid_vol - ask_vol, bid_vol + ask_vol + 1e-9)
    feat['obi']         = obi
    feat['obi_ma5']     = sma(pd.Series(obi, index=c.index), 5)
    feat['cvd']         = (bid_vol - ask_vol).rolling(20).sum() / (v.rolling(20).sum() + 1e-9)

    # Amihud illiquidity
    feat['amihud'] = ret.abs() / (v * c + 1e-9) * 1e6

    # ── CANDLESTICK PATTERNS ─────────────────────────────────
    body   = (c - o).abs()
    rng    = h - l
    feat['doji']      = (body < 0.001 * c).astype(int)
    feat['hammer']    = (safe_div(
        pd.concat([c, o], axis=1).min(axis=1) - l,
        rng + 1e-9) > 0.6).astype(int)
    feat['shooting_star'] = (safe_div(
        h - pd.concat([c, o], axis=1).max(axis=1),
        rng + 1e-9) > 0.6).astype(int)

    bull_eng = (c > o) & (c.shift(1) < o.shift(1)) & (c > o.shift(1)) & (o < c.shift(1))
    bear_eng = (c < o) & (c.shift(1) > o.shift(1)) & (c < o.shift(1)) & (o > c.shift(1))
    feat['engulfing']  = np.where(bull_eng, 1, np.where(bear_eng, -1, 0))
    feat['inside_bar'] = ((h < h.shift(1)) & (l > l.shift(1))).astype(int)

    # ── STATISTICAL ──────────────────────────────────────────
    from scipy import stats as scipy_stats
    feat['skew_20']  = ret.rolling(20).apply(scipy_stats.skew,  raw=True)
    feat['kurt_20']  = ret.rolling(20).apply(scipy_stats.kurtosis, raw=True)
    feat['zscore_c'] = (c - sma(c, 20)) / (stdev(c, 20) + 1e-9)

    # ── ROC / MOMENTUM ───────────────────────────────────────
    feat['roc_4']  = (c - c.shift(4))  / c.shift(4)   # 1h
    feat['roc_8']  = (c - c.shift(8))  / c.shift(8)   # 2h
    feat['roc_16'] = (c - c.shift(16)) / c.shift(16)  # 4h

    # Williams %R
    feat['williams_r'] = safe_div(
        h.rolling(14).max() - c,
        h.rolling(14).max() - l.rolling(14).min()
    ) * -1  # range -1..0

    # ── CALENDAR EFFECTS ─────────────────────────────────────
    if hasattr(df.index, 'hour'):
        feat['hour']          = df.index.hour
        feat['minute']        = df.index.minute
        feat['is_morning']    = (df.index.hour < 11).astype(int)
        feat['is_afternoon']  = (df.index.hour >= 13).astype(int)
    if hasattr(df.index, 'dayofweek'):
        feat['dayofweek']     = df.index.dayofweek
        feat['is_monday']     = (df.index.dayofweek == 0).astype(int)
        feat['is_friday']     = (df.index.dayofweek == 4).astype(int)
    if hasattr(df.index, 'month'):
        feat['month']         = df.index.month

    # ── INTERACTION ──────────────────────────────────────────
    feat['ret_vol_interact']  = feat['ret_1'] * feat['vol_zscore']
    feat['rsi_adx_interact']  = feat['rsi_14'] * feat['adx']
    feat['bb_vol_interact']   = feat['bb_width'] * feat['vol_ma_ratio']

    return feat


# ════════════════════════════════════════════════════════════
# 4. PREPROCESSING PIPELINE
# ════════════════════════════════════════════════════════════

def preprocess(features: pd.DataFrame,
               target: pd.Series,
               drop_nan_thresh: float = 0.3) -> tuple:
    """
    Returns X, y với NaN đã xử lý, index aligned.
    """
    df_all = features.copy()
    df_all['target'] = target

    # Bỏ n cuối (target=NaN do shift)
    df_all = df_all.dropna(subset=['target'])

    # Bỏ cột quá nhiều NaN
    col_nan_frac = df_all.drop('target', axis=1).isna().mean()
    keep_cols = col_nan_frac[col_nan_frac < drop_nan_thresh].index.tolist()
    df_all = df_all[keep_cols + ['target']]

    # Forward-fill rồi drop NaN còn lại
    df_all = df_all.ffill().dropna()

    X = df_all.drop('target', axis=1)
    y = df_all['target']

    print(f"Dataset: {X.shape[0]} rows × {X.shape[1]} features")
    print(f"Target balance: {y.value_counts().to_dict()}")

    return X, y


# ════════════════════════════════════════════════════════════
# 5. LIGHTGBM TRAINING — TIME SERIES CROSS-VALIDATION
# ════════════════════════════════════════════════════════════

def train_lgbm(X: pd.DataFrame,
               y: pd.Series,
               n_splits: int = 5,
               tune: bool = False) -> dict:
    """
    Walk-forward time-series CV + final model on all data.
    Returns dict with model, scaler, feature names, cv_results.
    """
    # Scale
    scaler = RobustScaler()
    X_scaled = pd.DataFrame(
        scaler.fit_transform(X),
        index=X.index,
        columns=X.columns
    )

    # LightGBM params
    params = {
        'objective':        'binary',
        'metric':           ['binary_logloss', 'auc'],
        'boosting_type':    'gbdt',
        'num_leaves':       63,
        'max_depth':        -1,
        'learning_rate':    0.03,
        'n_estimators':     1000,
        'feature_fraction': 0.7,
        'bagging_fraction': 0.8,
        'bagging_freq':     5,
        'min_child_samples':20,
        'reg_alpha':        0.1,
        'reg_lambda':       0.1,
        'class_weight':     'balanced',
        'random_state':     42,
        'verbose':          -1,
        'n_jobs':           -1,
    }

    tscv = TimeSeriesSplit(n_splits=n_splits, gap=4)  # gap=4 bars = 1h
    cv_results = []

    print(f"\n{'═'*55}")
    print(f" Walk-Forward Cross-Validation ({n_splits} folds)")
    print(f"{'═'*55}")

    oof_preds = pd.Series(np.nan, index=X_scaled.index)

    for fold, (train_idx, val_idx) in enumerate(tscv.split(X_scaled)):
        X_tr = X_scaled.iloc[train_idx]
        y_tr = y.iloc[train_idx]
        X_val = X_scaled.iloc[val_idx]
        y_val = y.iloc[val_idx]

        model = lgb.LGBMClassifier(**params)
        model.fit(
            X_tr, y_tr,
            eval_set=[(X_val, y_val)],
            callbacks=[
                lgb.early_stopping(stopping_rounds=50, verbose=False),
                lgb.log_evaluation(period=-1)
            ]
        )

        val_prob = model.predict_proba(X_val)[:, 1]
        val_pred = (val_prob > 0.5).astype(int)

        auc  = roc_auc_score(y_val, val_prob)
        prec = (val_pred == y_val).mean()

        # Direction accuracy (quan trọng hơn accuracy thuần)
        val_ret = X_val['ret_1'] if 'ret_1' in X_val.columns \
                  else pd.Series(0, index=X_val.index)

        cv_results.append({
            'fold':        fold + 1,
            'train_size':  len(X_tr),
            'val_size':    len(X_val),
            'auc':         auc,
            'accuracy':    prec,
            'best_iter':   model.best_iteration_
        })
        oof_preds.iloc[val_idx] = val_prob

        print(f" Fold {fold+1}: AUC={auc:.4f} | Acc={prec:.4f} | "
              f"BestIter={model.best_iteration_} | "
              f"Train={len(X_tr):,} Val={len(X_val):,}")

    # ── Summary ─────────────────────────────────────────────
    cv_df = pd.DataFrame(cv_results)
    print(f"\n{'─'*55}")
    print(f" Mean AUC:      {cv_df['auc'].mean():.4f} ± {cv_df['auc'].std():.4f}")
    print(f" Mean Accuracy: {cv_df['accuracy'].mean():.4f} ± {cv_df['accuracy'].std():.4f}")
    print(f"{'─'*55}")

    # ── OOF metrics ─────────────────────────────────────────
    valid_mask = ~oof_preds.isna()
    oof_auc = roc_auc_score(y[valid_mask], oof_preds[valid_mask])
    print(f" OOF AUC: {oof_auc:.4f}")

    # ── Final model on full data ─────────────────────────────
    print("\n Training final model on full dataset...")
    final_params = {**params, 'n_estimators': int(cv_df['best_iter'].mean() * 1.1)}
    final_model = lgb.LGBMClassifier(**final_params)
    final_model.fit(X_scaled, y)
    print(" Done.")

    return {
        'model':         final_model,
        'scaler':        scaler,
        'feature_names': list(X.columns),
        'cv_results':    cv_df,
        'oof_preds':     oof_preds,
        'oof_auc':       oof_auc,
        'params':        final_params,
    }

# ════════════════════════════════════════════════════════════
# 5.5 HMM TRAINING — TIME SERIES CROSS-VALIDATION
# ════════════════════════════════════════════════════════════

def align_states_to_target(states: np.ndarray, y: pd.Series, n_states: int = 2) -> tuple:
    """
    Map HMM states to binary target by assigning the state with the highest 
    average target value to '1' (Up), and others to '0'.
    """
    mean_target_by_state = {}
    for i in range(n_states):
        mask = (states == i)
        if mask.sum() > 0:
            mean_target_by_state[i] = y[mask].mean()
        else:
            mean_target_by_state[i] = 0.0

    # Sort states by their mean target value (ascending)
    sorted_states = sorted(mean_target_by_state.keys(), key=lambda k: mean_target_by_state[k])
    
    # State with highest mean -> 1, others -> 0 (for 2 states, lower is 0, higher is 1)
    mapping = {s: (1 if i >= n_states / 2 else 0) for i, s in enumerate(sorted_states)}
    if n_states == 2:
        mapping = {s: (1 if i == 1 else 0) for i, s in enumerate(sorted_states)}
    
    aligned_states = np.array([mapping[s] for s in states], dtype=int)
    return aligned_states, mapping


class HMMWrapper:
    def __init__(self, model, mapping):
        self.model = model
        self.mapping = mapping
        self.states_mapped_to_1 = [s for s, v in mapping.items() if v == 1]
        
    def predict_proba(self, X):
        prob_states = self.model.predict_proba(X)
        if len(self.states_mapped_to_1) > 0:
            prob_1 = prob_states[:, self.states_mapped_to_1].sum(axis=1)
        else:
            prob_1 = np.zeros(len(X))
        prob_0 = np.clip(1 - prob_1, 0, 1)
        return np.vstack((prob_0, prob_1)).T
        
    @property
    def feature_importances_(self):
        # Dummy feature importances for evaluate function compatibility
        return np.zeros(self.model.n_features)


def train_hmm(X: pd.DataFrame,
              y: pd.Series,
              n_splits: int = 5) -> dict:
    """
    Walk-forward time-series CV + final model on all data for GaussianHMM.
    """
    scaler = RobustScaler()
    X_scaled = pd.DataFrame(
        scaler.fit_transform(X),
        index=X.index,
        columns=X.columns
    )

    tscv = TimeSeriesSplit(n_splits=n_splits, gap=4)
    cv_results = []
    
    print(f"\n{'═'*55}")
    print(f" HMM Walk-Forward Cross-Validation ({n_splits} folds)")
    print(f"{'═'*55}")

    oof_preds = pd.Series(np.nan, index=X_scaled.index)
    n_states = 2

    for fold, (train_idx, val_idx) in enumerate(tscv.split(X_scaled)):
        X_tr = X_scaled.iloc[train_idx]
        y_tr = y.iloc[train_idx]
        X_val = X_scaled.iloc[val_idx]
        y_val = y.iloc[val_idx]

        model = GaussianHMM(n_components=n_states, covariance_type="diag", n_iter=100, random_state=42)
        model.fit(X_tr.values)

        train_states = model.predict(X_tr.values)
        _, mapping = align_states_to_target(train_states, y_tr, n_states=n_states)
        
        # Predict on validation
        val_states = model.predict(X_val.values)
        val_pred = np.array([mapping[s] for s in val_states])
        
        # Probabilities
        val_prob_states = model.predict_proba(X_val.values)
        states_mapped_to_1 = [s for s, v in mapping.items() if v == 1]
        if len(states_mapped_to_1) > 0:
            val_prob = val_prob_states[:, states_mapped_to_1].sum(axis=1)
        else:
            val_prob = np.zeros(len(X_val))
        
        auc  = roc_auc_score(y_val, val_prob)
        prec = (val_pred == y_val).mean()

        cv_results.append({
            'fold':        fold + 1,
            'train_size':  len(X_tr),
            'val_size':    len(X_val),
            'auc':         auc,
            'accuracy':    prec
        })
        oof_preds.iloc[val_idx] = val_prob

        print(f" Fold {fold+1}: AUC={auc:.4f} | Acc={prec:.4f} | "
              f"Train={len(X_tr):,} Val={len(X_val):,}")

    cv_df = pd.DataFrame(cv_results)
    print(f"\n{'─'*55}")
    print(f" Mean AUC:      {cv_df['auc'].mean():.4f} ± {cv_df['auc'].std():.4f}")
    print(f" Mean Accuracy: {cv_df['accuracy'].mean():.4f} ± {cv_df['accuracy'].std():.4f}")
    print(f"{'─'*55}")

    valid_mask = ~oof_preds.isna()
    oof_auc = roc_auc_score(y[valid_mask], oof_preds[valid_mask])
    print(f" OOF AUC: {oof_auc:.4f}")

    print("\n Training final HMM model on full dataset...")
    final_model = GaussianHMM(n_components=n_states, covariance_type="diag", n_iter=100, random_state=42)
    final_model.fit(X_scaled.values)
    
    final_train_states = final_model.predict(X_scaled.values)
    _, final_mapping = align_states_to_target(final_train_states, y, n_states=n_states)
    
    wrapped_model = HMMWrapper(final_model, final_mapping)
    print(" Done.")

    return {
        'model':         wrapped_model,
        'scaler':        scaler,
        'feature_names': list(X.columns),
        'cv_results':    cv_df,
        'oof_preds':     oof_preds,
        'oof_auc':       oof_auc,
        'mapping':       final_mapping
    }


# ════════════════════════════════════════════════════════════
# 6. EVALUATION & VISUALISATION
# ════════════════════════════════════════════════════════════

def evaluate(result: dict, X: pd.DataFrame, y: pd.Series,
             test_frac: float = 0.2):
    """
    Hold-out test set evaluation + feature importance plots.
    """
    model   = result['model']
    scaler  = result['scaler']

    # Dùng 20% cuối làm test (walk-forward style)
    split_idx = int(len(X) * (1 - test_frac))
    X_test    = X.iloc[split_idx:]
    y_test    = y.iloc[split_idx:]

    X_test_sc = pd.DataFrame(
        scaler.transform(X_test),
        index=X_test.index,
        columns=X_test.columns
    )

    prob = model.predict_proba(X_test_sc)[:, 1]
    pred = (prob > 0.5).astype(int)

    print(f"\n{'═'*55}")
    print(" HOLD-OUT TEST SET RESULTS")
    print(f"{'═'*55}")
    print(f" Samples: {len(y_test):,}")
    print(f" Period:  {X_test.index[0]} → {X_test.index[-1]}")
    print(f"\n AUC-ROC: {roc_auc_score(y_test, prob):.4f}")
    print(f"\n{classification_report(y_test, pred, target_names=['Down/Flat','Up'])}")

    # ── Confusion Matrix ────────────────────────────────────
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))

    cm = confusion_matrix(y_test, pred)
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=axes[0],
                xticklabels=['Down/Flat', 'Up'],
                yticklabels=['Down/Flat', 'Up'])
    axes[0].set_title('Confusion Matrix', fontweight='bold')
    axes[0].set_ylabel('Actual'); axes[0].set_xlabel('Predicted')

    # ── Precision-Recall Curve ──────────────────────────────
    prec_arr, rec_arr, thresh = precision_recall_curve(y_test, prob)
    axes[1].plot(rec_arr, prec_arr, color='steelblue', lw=2)
    axes[1].axhline(y_test.mean(), color='red', linestyle='--',
                    label=f'Baseline ({y_test.mean():.2f})')
    axes[1].set_xlabel('Recall'); axes[1].set_ylabel('Precision')
    axes[1].set_title('Precision-Recall Curve', fontweight='bold')
    axes[1].legend()

    # ── Predicted Probability Distribution ──────────────────
    axes[2].hist(prob[y_test == 0], bins=50, alpha=0.6,
                 color='red',   label='Down/Flat', density=True)
    axes[2].hist(prob[y_test == 1], bins=50, alpha=0.6,
                 color='green', label='Up',        density=True)
    axes[2].axvline(0.5, color='black', linestyle='--')
    axes[2].set_title('Predicted Probability Distribution', fontweight='bold')
    axes[2].legend()

    plt.tight_layout()
    plt.savefig('evaluation_plots.png', dpi=150, bbox_inches='tight')
    plt.show()

    # ── Feature Importance ──────────────────────────────────
    fi = pd.Series(
        model.feature_importances_,
        index=result['feature_names']
    ).sort_values(ascending=False).head(30)

    fig, ax = plt.subplots(figsize=(10, 8))
    fi.sort_values().plot(kind='barh', color='steelblue', ax=ax)
    ax.set_title('Top 30 Feature Importances (Gain)', fontweight='bold')
    ax.set_xlabel('Importance')
    plt.tight_layout()
    plt.savefig('feature_importance.png', dpi=150, bbox_inches='tight')
    plt.show()

    return {'auc': roc_auc_score(y_test, prob), 'prob': prob}


# ════════════════════════════════════════════════════════════
# 7. BACKTEST — SIMULATE TRADING SIGNAL
# ════════════════════════════════════════════════════════════

def backtest(result: dict, X: pd.DataFrame, y: pd.Series,
             df_raw: pd.DataFrame,
             threshold: float = 0.55,
             test_frac: float = 0.2):
    """
    Simple long-only backtest dựa trên signal xác suất.
    Mua khi prob > threshold, nắm 4 nến (1h), thoát theo giá đóng.
    """
    model  = result['model']
    scaler = result['scaler']

    split_idx = int(len(X) * (1 - test_frac))
    X_test    = X.iloc[split_idx:]

    X_test_sc = pd.DataFrame(
        scaler.transform(X_test),
        index=X_test.index,
        columns=X_test.columns
    )

    prob = model.predict_proba(X_test_sc)[:, 1]
    signal = pd.Series((prob > threshold).astype(int), index=X_test.index)

    # Actual returns 4 bars ahead
    fwd_ret = np.log(df_raw['Close'].shift(-4) / df_raw['Close'])
    fwd_ret = fwd_ret.reindex(X_test.index)

    # Strategy return
    strat_ret = signal * fwd_ret
    bh_ret    = fwd_ret  # buy-and-hold baseline

    cum_strat = (1 + strat_ret.fillna(0)).cumprod()
    cum_bh    = (1 + bh_ret.fillna(0)).cumprod()

    # Metrics
    n_trades   = signal.sum()
    win_rate   = (strat_ret[signal == 1] > 0).mean()
    total_ret  = cum_strat.iloc[-1] - 1
    sharpe     = (strat_ret.mean() / (strat_ret.std() + 1e-9)) * np.sqrt(252 * 16)

    # Max Drawdown
    roll_max   = cum_strat.cummax()
    drawdown   = (cum_strat - roll_max) / roll_max
    max_dd     = drawdown.min()

    print(f"\n{'═'*55}")
    print(f" BACKTEST RESULTS  (threshold={threshold})")
    print(f"{'═'*55}")
    print(f" Period:       {X_test.index[0].date()} → {X_test.index[-1].date()}")
    print(f" Signals:      {n_trades:,} trades")
    print(f" Win Rate:     {win_rate:.2%}")
    print(f" Total Return: {total_ret:.2%}")
    print(f" Sharpe:       {sharpe:.2f}")
    print(f" Max Drawdown: {max_dd:.2%}")
    print(f" B&H Return:   {cum_bh.iloc[-1]-1:.2%}")

    # Plot
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(14, 8), sharex=True)

    cum_strat.plot(ax=ax1, label=f'Strategy (thr={threshold})', color='steelblue', lw=1.5)
    cum_bh.plot(   ax=ax1, label='Buy & Hold',                  color='gray',      lw=1, alpha=0.7)
    ax1.set_title('Cumulative Returns', fontweight='bold')
    ax1.legend(); ax1.set_ylabel('Cum. Return')

    drawdown.plot(ax=ax2, color='red', lw=1)
    ax2.fill_between(drawdown.index, drawdown, 0, color='red', alpha=0.3)
    ax2.set_title('Drawdown', fontweight='bold')
    ax2.set_ylabel('Drawdown')

    plt.tight_layout()
    plt.savefig('backtest.png', dpi=150, bbox_inches='tight')
    plt.show()

    return {
        'n_trades': n_trades, 'win_rate': win_rate,
        'total_ret': total_ret, 'sharpe': sharpe, 'max_dd': max_dd
    }


# ════════════════════════════════════════════════════════════
# 8. PREDICT REAL-TIME (1 row mới nhất)
# ════════════════════════════════════════════════════════════

def predict_latest(result: dict, df_raw: pd.DataFrame) -> dict:
    """
    Dự báo từ dữ liệu mới nhất.
    Trả về xác suất tăng và signal.
    """
    features  = build_features(df_raw)
    X_live    = features.ffill().iloc[[-1]]  # hàng cuối
    X_live    = X_live[result['feature_names']]

    X_scaled  = pd.DataFrame(
        result['scaler'].transform(X_live),
        index=X_live.index,
        columns=X_live.columns
    )

    prob_up  = result['model'].predict_proba(X_scaled)[0, 1]
    signal   = 'UP ↑' if prob_up > 0.55 else ('DOWN ↓' if prob_up < 0.45 else 'NEUTRAL →')
    conf     = max(prob_up, 1 - prob_up)

    print(f"\n{'═'*40}")
    print(f"  REAL-TIME SIGNAL")
    print(f"{'═'*40}")
    print(f"  Time:        {X_live.index[-1]}")
    print(f"  Prob(UP):    {prob_up:.4f}")
    print(f"  Signal:      {signal}")
    print(f"  Confidence:  {conf:.2%}")
    print(f"{'═'*40}")

    return {'prob_up': prob_up, 'signal': signal, 'confidence': conf}


# ════════════════════════════════════════════════════════════
# 9. SAVE / LOAD MODEL
# ════════════════════════════════════════════════════════════

def save_model(result: dict, path: str = 'lgbm_vn30_model.pkl'):
    import pickle
    with open(path, 'wb') as f:
        pickle.dump(result, f)
    print(f"Model saved → {path}")

def load_model(path: str = 'lgbm_vn30_model.pkl') -> dict:
    import pickle
    with open(path, 'rb') as f:
        result = pickle.load(f)
    print(f"Model loaded ← {path}")
    return result


# ════════════════════════════════════════════════════════════
# 10. MAIN PIPELINE
# ════════════════════════════════════════════════════════════

if __name__ == '__main__':

    # ── Bước 1: Load data ────────────────────────────────────
    # df_raw = load_and_prepare('VN30F_15min.csv')

    # Demo với synthetic data
    np.random.seed(42)
    n = 5000
    dates = pd.date_range('2022-01-03 09:15', periods=n, freq='15min')
    # Loại bỏ giờ ngoài trading (đơn giản hoá)
    close = 1200 + np.cumsum(np.random.randn(n) * 3)
    open_ = close + np.random.randn(n) * 1.5
    high  = np.maximum(close, open_) + np.abs(np.random.randn(n) * 2)
    low   = np.minimum(close, open_) - np.abs(np.random.randn(n) * 2)
    vol   = np.abs(np.random.randn(n) * 300_000 + 1_500_000)

    df_raw = pd.DataFrame({
        'Open': open_, 'High': high, 'Low': low,
        'Close': close, 'Volume': vol
    }, index=dates)

    # ── Bước 2: Build features & target ──────────────────────
    print("Building features...")
    features = build_features(df_raw)
    target   = make_target(df_raw, forward_bars=4, threshold_pct=0.0)

    # ── Bước 3: Preprocess ───────────────────────────────────
    X, y = preprocess(features, target)

    # ── Bước 4: Train ────────────────────────────────────────
    print("\n[LightGBM Pipeline]")
    result_lgb = train_lgbm(X, y, n_splits=5)
    
    print("\n[HMM Pipeline]")
    result_hmm = train_hmm(X, y, n_splits=5)
    
    # Evaluates HMM model below
    result = result_hmm

    # ── Bước 5: Evaluate ─────────────────────────────────────
    eval_result = evaluate(result, X, y)

    # ── Bước 6: Backtest ─────────────────────────────────────
    bt = backtest(result, X, y, df_raw, threshold=0.55)

    # ── Bước 7: Real-time predict ────────────────────────────
    signal = predict_latest(result, df_raw)

    # ── Bước 8: Save ─────────────────────────────────────────
    save_model(result)
