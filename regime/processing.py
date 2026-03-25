import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import time

from dataclasses import dataclass
from typing import Dict, Tuple, List, Optional
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import TimeSeriesSplit, RandomizedSearchCV
from sklearn.metrics import (
    balanced_accuracy_score,
    accuracy_score,
    precision_recall_fscore_support,
    confusion_matrix,
    classification_report
)
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import BaggingClassifier

from scipy.optimize import linear_sum_assignment
# from xgboost import XGBClassifier
import xgboost as xgb
from hmmlearn.hmm import GaussianHMM
# from utils import plot_regime_and_price
from technical import _ema, _rsi, _atr, _mfi, _fisher
from filter import KalmanFilter

# 1. Oracle Labels (bull/neutral/bear)
def oracle_regime_labels_v2(
    df_5m: pd.DataFrame,
    price_col: str = "Close",
    datetime_col: str | None = None,
    threshold: float = 0.05,        # 0.05%
    buffer_days: int = 7,           # ±7 trading days around each shift
    shift_forward_days: int = 1,    # Day t label is for Day t+1
    daily_close_how: str = "last",  # or "mean"
) -> pd.DataFrame:
    """
    Oracle labels per peak-to-trough / trough-to-peak threshold logic on DAILY close,
    then mapped back to 5-min bars.

    Outputs:
      - regime_oracle_raw  in {-1,0,+1} (bear/neutral/bull) on 5m bars (unshifted)
      - regime_oracle      shifted forward by `shift_forward_days` trading days
      - regime_oracle_str
      - oracle_switch_day  True on daily regime switch day (mapped to bars)
    """
    out = df_5m.copy()

    # --- datetime index ---
    if datetime_col is not None:
        out[datetime_col] = pd.to_datetime(out[datetime_col])
        out = out.set_index(datetime_col)
    if not isinstance(out.index, pd.DatetimeIndex):
        raise ValueError("Need DatetimeIndex or provide datetime_col.")
    out = out.sort_index()

    # --- build DAILY close series ---
    if daily_close_how == "last":
        daily_close = out[price_col].astype(float).resample("1D").last()
    elif daily_close_how == "mean":
        daily_close = out[price_col].astype(float).resample("1D").mean()
    else:
        raise ValueError("daily_close_how must be 'last' or 'mean'")
    
    daily_close = daily_close.dropna()
    if len(daily_close) < 10:
        raise ValueError("Not enough daily data after resample.")

    dates = daily_close.index
    p = daily_close.values

    # --- peak/trough confirmation algorithm ---
    # regime: +1 bull, -1 bear
    regime_daily = np.zeros(len(p), dtype=np.int8)

    peak_i = 0
    trough_i = 0
    peak_p = p[0]
    trough_p = p[0]

    regime = 0  # unknown at start

    # we will mark switch points at the peak date (bear start) or trough date (bull start)
    switch_days = []

    for i in range(1, len(p)):
        price = p[i]

        # update running peak/trough candidates
        if price > peak_p:
            peak_p = price
            peak_i = i
        if price < trough_p:
            trough_p = price
            trough_i = i

        if regime == 0:
            # wait until either +15% from trough OR -15% from peak is reached
            if price >= trough_p * (1 + threshold):
                regime = +1
                # bull starts at trough day
                start_i = trough_i
                regime_daily[start_i:i+1] = +1
                switch_days.append(dates[start_i])
                # reset peak candidate from here
                peak_p = price
                peak_i = i
            elif price <= peak_p * (1 - threshold):
                regime = -1
                # bear starts at peak day
                start_i = peak_i
                regime_daily[start_i:i+1] = -1
                switch_days.append(dates[start_i])
                # reset trough candidate from here
                trough_p = price
                trough_i = i
            else:
                # keep 0 for now
                pass

        elif regime == +1:
            # in bull: update peak; switch to bear if drawdown from peak >= 15%
            if price <= peak_p * (1 - threshold):
                regime = -1
                start_i = peak_i  # bear starts at peak
                regime_daily[start_i:i+1] = -1
                switch_days.append(dates[start_i])
                # reset trough from here
                trough_p = price
                trough_i = i
            else:
                regime_daily[i] = +1

        elif regime == -1:
            # in bear: update trough; switch to bull if rebound from trough >= 15%
            if price >= trough_p * (1 + threshold):
                regime = +1
                start_i = trough_i  # bull starts at trough
                regime_daily[start_i:i+1] = +1
                switch_days.append(dates[start_i])
                # reset peak from here
                peak_p = price
                peak_i = i
            else:
                regime_daily[i] = -1

    # fill any remaining zeros at the beginning by carrying first non-zero forward (optional)
    # but DO NOT bfill huge spans incorrectly; only fill AFTER first regime appears.
    first_nz = np.argmax(regime_daily != 0) if np.any(regime_daily != 0) else None
    if first_nz is not None and regime_daily[first_nz] != 0:
        regime_daily[:first_nz] = regime_daily[first_nz]  # consistent with "oracle in hindsight"

    regime_daily_s = pd.Series(regime_daily, index=dates, name="regime_daily")

    # --- apply neutral buffer around each switch day (±buffer_days trading days) ---
    # Note: trading days = existing daily index points, not calendar days
    daily_with_neutral = regime_daily_s.copy()
    if buffer_days > 0 and len(switch_days) > 0:
        all_days = daily_with_neutral.index
        pos = {d: i for i, d in enumerate(all_days)}
        neutral_days = set()

        for d in switch_days:
            if d not in pos:
                continue
            i = pos[d]
            lo = max(0, i - buffer_days)
            hi = min(len(all_days) - 1, i + buffer_days)
            neutral_days.update(all_days[lo:hi + 1])

        daily_with_neutral.loc[list(neutral_days)] = 0

    # flag switch day
    switch_flag_daily = pd.Series(False, index=daily_with_neutral.index)
    for d in switch_days:
        if d in switch_flag_daily.index:
            switch_flag_daily.loc[d] = True

    # --- shift forward by trading days to avoid lookahead ---
    shifted_daily = daily_with_neutral.shift(-shift_forward_days)

    # --- map daily labels back to 5-min bars by date bucket (normalize) ---
    bar_days = out.index.normalize()

    out["regime_oracle_raw"] = pd.Series(bar_days.map(daily_with_neutral)).astype("float").ffill().fillna(0).astype(np.int8).values
    out["regime_oracle"] = pd.Series(bar_days.map(shifted_daily)).astype("float").ffill().fillna(0).astype(np.int8).values
    out["regime_oracle_str"] = out["regime_oracle"].map(lambda x: "bull" if x == 1 else ("bear" if x == -1 else "neutral"))
    out["oracle_switch_day"] = pd.Series(bar_days.map(switch_flag_daily)).fillna(False).astype(bool).values

    return out

def oracle_regime_labels_flexible(
    df: pd.DataFrame,
    price_col: str = "Close",
    datetime_col: str | None = None,
    threshold: float = 0.05,              # 0.05 = 5%
    buffer_periods: int = 120,            # ±7 periods around each shift
    shift_forward_periods: int = 1,       # Period t label is for Period t+1
    base_timeframe: str = "1D",           # Base timeframe for regime detection: "5T", "15T", "30T", "1H", "1D", etc.
    price_agg_method: str = "last",       # How to aggregate price to base_timeframe: "last", "mean", "ohlc"
    return_timeframe: str | None = None,  # Timeframe for returned data: "5T", "15T", "1H", "1D", etc. None = original
) -> pd.DataFrame:
    """
    Oracle labels per peak-to-trough / trough-to-peak threshold logic on ANY base timeframe,
    then mapped back to original bars.

    Parameters:
    -----------
    df : pd.DataFrame
        Input data at any frequency (5min, 1min, tick, etc.)
    price_col : str
        Column name for price
    datetime_col : str | None
        Column name for datetime (if not already index)
    threshold : float
        Percentage threshold for regime change (e.g., 0.05 for 5%)
    buffer_periods : int
        Number of periods around each regime switch to mark as neutral
    shift_forward_periods : int
        Number of periods to shift labels forward to avoid lookahead
    base_timeframe : str
        Pandas resample frequency string for regime detection:
        - "5T" or "5min" = 5 minutes
        - "15T" or "15min" = 15 minutes
        - "30T" or "30min" = 30 minutes
        - "1H" = 1 hour
        - "1D" = 1 day
        - "1W" = 1 week
        etc.
    price_agg_method : str
        How to aggregate price to base_timeframe: "last", "mean", "ohlc" (uses close from OHLC)
    return_timeframe : str | None
        Timeframe for returned data (same format as base_timeframe).
        If None, returns data at original input frequency.
        Examples: "5T", "15T", "1H", "1D", etc.
    
    Returns:
    --------
    pd.DataFrame with columns:
        - regime_oracle_raw: unshifted regime labels {-1, 0, +1}
        - regime_oracle: shifted regime labels
        - regime_oracle_str: string version {"bear", "neutral", "bull"}
        - oracle_switch_period: True on regime switch periods
        - (plus any resampled price/volume columns if return_timeframe is specified)
    """
    out = df.copy()

    # --- Setup datetime index ---
    if datetime_col is not None:
        out[datetime_col] = pd.to_datetime(out[datetime_col])
        out = out.set_index(datetime_col)
    if not isinstance(out.index, pd.DatetimeIndex):
        raise ValueError("Need DatetimeIndex or provide datetime_col.")
    out = out.sort_index()

    # --- Aggregate to base timeframe ---
    # Use 'min' instead of deprecated 'T' for minute frequency
    resample_freq = base_timeframe.replace("T", "min")
    if price_agg_method == "last":
        base_price = out[price_col].astype(float).resample(resample_freq).last()
    elif price_agg_method == "mean":
        base_price = out[price_col].astype(float).resample(resample_freq).mean()
    elif price_agg_method == "ohlc":
        ohlc = out[price_col].astype(float).resample(resample_freq).ohlc()
        base_price = ohlc["close"]
    else:
        raise ValueError("price_agg_method must be 'last', 'mean', or 'ohlc'")
    
    base_price = base_price.dropna()
    if len(base_price) < 10:
        raise ValueError(f"Not enough data after resampling to {base_timeframe}.")

    timestamps = base_price.index
    p = base_price.values

    # --- Peak/trough confirmation algorithm ---
    regime_base = np.zeros(len(p), dtype=np.int8)

    peak_i = 0
    trough_i = 0
    peak_p = p[0]
    trough_p = p[0]

    regime = 0  # unknown at start
    switch_periods = []

    for i in range(1, len(p)):
        price = p[i]

        # Update running peak/trough candidates
        if price > peak_p:
            peak_p = price
            peak_i = i
        if price < trough_p:
            trough_p = price
            trough_i = i

        if regime == 0:
            # Wait for initial regime confirmation
            if price >= trough_p * (1 + threshold):
                regime = +1
                start_i = trough_i
                regime_base[start_i:i+1] = +1
                switch_periods.append(timestamps[start_i])
                peak_p = price
                peak_i = i
            elif price <= peak_p * (1 - threshold):
                regime = -1
                start_i = peak_i
                regime_base[start_i:i+1] = -1
                switch_periods.append(timestamps[start_i])
                trough_p = price
                trough_i = i

        elif regime == +1:
            # In bull: switch to bear if drawdown from peak >= threshold
            if price <= peak_p * (1 - threshold):
                regime = -1
                start_i = peak_i
                regime_base[start_i:i+1] = -1
                switch_periods.append(timestamps[start_i])
                trough_p = price
                trough_i = i
            else:
                regime_base[i] = +1

        elif regime == -1:
            # In bear: switch to bull if rebound from trough >= threshold
            if price >= trough_p * (1 + threshold):
                regime = +1
                start_i = trough_i
                regime_base[start_i:i+1] = +1
                switch_periods.append(timestamps[start_i])
                peak_p = price
                peak_i = i
            else:
                regime_base[i] = -1

    # Fill initial zeros with first non-zero regime
    first_nz = np.argmax(regime_base != 0) if np.any(regime_base != 0) else None
    if first_nz is not None and regime_base[first_nz] != 0:
        regime_base[:first_nz] = regime_base[first_nz]

    regime_base_s = pd.Series(regime_base, index=timestamps, name="regime_base")

    # --- Apply neutral buffer around each switch period ---
    base_with_neutral = regime_base_s.copy()
    if buffer_periods > 0 and len(switch_periods) > 0:
        all_periods = base_with_neutral.index
        pos = {t: i for i, t in enumerate(all_periods)}
        neutral_periods = set()

        for t in switch_periods:
            if t not in pos:
                continue
            i = pos[t]
            lo = max(0, i - buffer_periods)
            hi = min(len(all_periods) - 1, i + buffer_periods)
            neutral_periods.update(all_periods[lo:hi + 1])

        base_with_neutral.loc[list(neutral_periods)] = 0

    # Flag switch periods
    switch_flag_base = pd.Series(False, index=base_with_neutral.index)
    for t in switch_periods:
        if t in switch_flag_base.index:
            switch_flag_base.loc[t] = True

    # --- Shift forward to avoid lookahead ---
    shifted_base = base_with_neutral.shift(-shift_forward_periods)

    # --- Map base timeframe labels back to original bars ---
    # Use asof merge for proper time-based mapping
    out["regime_oracle_raw"] = out.index.to_series().apply(
        lambda x: base_with_neutral.asof(x)
    ).ffill().fillna(0).astype(np.int8).values
    
    out["regime_oracle"] = out.index.to_series().apply(
        lambda x: shifted_base.asof(x)
    ).ffill().fillna(0).astype(np.int8).values
    
    out["regime_oracle_str"] = out["regime_oracle"].map(
        lambda x: "bull" if x == 1 else ("bear" if x == -1 else "neutral")
    )
    
    out["oracle_switch_period"] = out.index.to_series().apply(
        lambda x: switch_flag_base.asof(x)
    ).fillna(False).astype(bool).values

    # --- Resample to return_timeframe if specified ---
    if return_timeframe is not None:
        return_freq = return_timeframe.replace("T", "min")
        
        # Helper functions for safe aggregation
        def safe_mode(x):
            if len(x) == 0:
                return np.nan
            mode_result = x.mode()
            return mode_result[0] if len(mode_result) > 0 else x.iloc[-1]
        
        def safe_last(x):
            return x.iloc[-1] if len(x) > 0 else np.nan
        
        # Define aggregation rules for different column types
        agg_dict = {}
        
        # Regime columns: use mode (most frequent) or last
        regime_cols = ["regime_oracle_raw", "regime_oracle"]
        for col in regime_cols:
            if col in out.columns:
                agg_dict[col] = safe_mode
        
        # String regime: use mode
        if "regime_oracle_str" in out.columns:
            agg_dict["regime_oracle_str"] = safe_mode
        
        # Switch period: any True means True
        if "oracle_switch_period" in out.columns:
            agg_dict["oracle_switch_period"] = "any"
        
        # Price column: use last (or specify your preference)
        if price_col in out.columns:
            agg_dict[price_col] = safe_last
        
        # Other numeric columns: use last by default
        for col in out.columns:
            if col not in agg_dict:
                if pd.api.types.is_numeric_dtype(out[col]):
                    agg_dict[col] = safe_last
                else:
                    agg_dict[col] = safe_last
        
        out = out.resample(return_freq).agg(agg_dict)
        
        # Forward fill regime labels and clean up
        out["regime_oracle_raw"] = out["regime_oracle_raw"].ffill().fillna(0).astype(np.int8)
        out["regime_oracle"] = out["regime_oracle"].ffill().fillna(0).astype(np.int8)
        out["regime_oracle_str"] = out["regime_oracle"].map(
            lambda x: "bull" if x == 1 else ("bear" if x == -1 else "neutral")
        )
        out["oracle_switch_period"] = out["oracle_switch_period"].fillna(False).astype(bool)

    return out



def add_kalman_filtered_price(
    df: pd.DataFrame,
    price_col: str = "Close",
    out_col: str = "close_filtered",
    process_noise: float = 0.01,
    observation_noise: float = 0.1,
) -> pd.DataFrame:
    """
    Add a Kalman-filtered price series to the dataframe.
    Uses a simple random-walk state model: state x_t = x_{t-1} + w_t, observation y_t = x_t + v_t.
    The filtered state is the smoothed estimate of the price level.
    """
    out = df.copy()
    prices = out[price_col].astype(float).values
    if np.any(np.isnan(prices)):
        prices = pd.Series(prices).ffill().bfill().values
    kf = KalmanFilter(
        state_dim=1,
        obs_dim=1,
        Phi=np.eye(1),
        A=np.eye(1),
        Q=np.array([[process_noise]]),
        R=np.array([[observation_noise]]),
        mu0=np.array([[prices[0]]]),
        Sigma0=np.eye(1),
    )
    filtered_states, _ = kf.filter(prices)
    out[out_col] = filtered_states.flatten()
    return out


def add_features(
    df: pd.DataFrame,
    price_col: str = "Close",
    use_period: bool = False,
) -> pd.DataFrame:
    out = df.copy()
    close = out[price_col].astype(float)
    
    # returns / log returns
    out["ret_1"] = close.pct_change(fill_method=None)
    out["logret_1"] = np.log(close.replace(0, np.nan)).diff()
    if use_period:
        out['logret_10'] = np.log(close.replace(0, np.nan)).diff(10)
        out['logret_20'] = np.log(close.replace(0, np.nan)).diff(20)
        out['logret_50'] = np.log(close.replace(0, np.nan)).diff(50)
    # volatility
    # out["vol_20"] = out["logret_1"].rolling(20).std()
    # out["vol_60"] = out["logret_1"].rolling(60).std()
    
    # range
    # out["hl_range"] = (out["High"].astype(float) - out["Low"].astype(float)) / (close.abs() + 1e-12)
    # out["candle_body"] = (close - close.shift(1)) / (close.shift(1).abs() + 1e-12)
    
    # atr
    out["atr_14"] = _atr(out, 14)
    out["atrp_14"] = out["atr_14"] / (close.abs() + 1e-12)
    
    # ema
    # out["ema_14"] = _ema(close, 14)
    # out["ema_50"] = _ema(close, 50)
    # out["ema_slope_14"] = out["ema_14"].diff(5)
    # out["ema_cross_14_50"] = np.sign(out["ema_14"] - out["ema_50"])
    
    # ema12 = _ema(close, 12)
    # ema26 = _ema(close, 26)
    # out["macd"] = ema12 - ema26
    # out["macd_signal"] = _ema(out["macd"], 9)
    # out["macd_hist"] = out["macd"] - out["macd_signal"]
    
    # rsi
    out["rsi_14"] = _rsi(close, 14)
    
    # volume
    # vol = out["Volume"].astype(float)
    # out["vol_z_60"] = (vol - vol.rolling(60).mean()) / (vol.rolling(60).std() + 1e-12)
    # out["obv"] = (np.sign(close.diff()).fillna(0) * vol).cumsum()
    
    out["mfi_14"] = _mfi(out, 14)
    out["fisher_14"], out["fisher_trigger_14"] = _fisher(out, 14)
    
    out.replace([np.inf, -np.inf], np.nan, inplace=True)
    return out

# Hungarian alignment
def hungarian_align_states(
    hmm_states: np.ndarray, # e.g., {0,1,2,...}
    oracle_labels: np.ndarray, # {-1,0,1}
    n_states: int = 3,
    n_iter: int = 200,
    label_set: Tuple[int, int, int] = (-1, 0, 1)
) -> Tuple[np.ndarray, Dict[int, int]]:
    
    C = np.zeros((n_states, len(label_set)), dtype=np.int64)
    for j in range(n_states):
        for k, ell in enumerate(label_set):
            C[j, k] = np.sum((hmm_states == j) & (oracle_labels == ell))
    
    cost = -C
    row_ind, col_ind = linear_sum_assignment(cost)
    state_to_label = {
        int(r): int(label_set[c]) for r, c in zip(row_ind, col_ind)
    }
    aligned = np.array([state_to_label[int(s)] for s in hmm_states], dtype=np.int8)
    return aligned, state_to_label

def fit_predict_hmm_regimes(
    X: pd.DataFrame,
    oracle: pd.Series,
    n_states: int = 3,
    n_iter: int = 200,
    random_state: int = 42
) -> Tuple[pd.Series, Dict[int, int], GaussianHMM]:
    Xv = X.values.astype(float)
    model = GaussianHMM(
        n_components=n_states,
        covariance_type="full",
        n_iter=n_iter,
        random_state=random_state,
        verbose=False,
    )
    model.fit(Xv)
    states = model.predict(Xv)
    aligned, mapping = hungarian_align_states(states, oracle.values.astype(int), n_states=n_states)
    return pd.Series(aligned, index=X.index, name="hmm_regime"), mapping, model

@dataclass
class FoldResult:
    fold_id: int
    train_start: pd.Timestamp
    train_end: pd.Timestamp
    test_start: pd.Timestamp
    test_end: pd.Timestamp
    bac_xgb: Optional[float]
    bac_bag: Optional[float]
    bac_hmm: float
    bac_vote_aggr_xgb_hmm: Optional[float]
    bac_vote_cons_xgb_hmm: Optional[float]
    bac_vote_aggr_bag_hmm: float
    bac_vote_cons_bag_hmm: float
    
    
def _vote_aggressive(y1: np.ndarray, y2: np.ndarray) -> np.ndarray:
    out = np.zeros_like(y1)
    for i, (a, b) in enumerate(zip(y1, y2)):
        if a == b:
            out[i] = a
        elif a == 0 and b != 0:
            out[i] = b
        elif b == 0 and a != 0:
            out[i] = a
        else:
            out[i] = 0
    return out

def _vote_conservative(y1: np.ndarray, y2: np.ndarray) -> np.ndarray:
    out = np.zeros_like(y1)
    out[(y1 == 1) & (y2 == 1)] = 1
    out[(y1 == -1) & (y2 == -1)] = -1
    return out

def _make_xgb_pipeline(random_state: int = 42) -> Pipeline:
    xgb = XGBClassifier(
        objective="multi:softprob",
        eval_metric="mlogloss",
        tree_method="hist",
        random_state=random_state,
        n_jobs=-1,
    )
    return Pipeline([("scaler", StandardScaler()), ("clf", xgb)])

def _make_bag_pipeline(random_state: int = 42) -> Pipeline:
    base = DecisionTreeClassifier(random_state=random_state)
    bag = BaggingClassifier(
        estimator=base,
        n_estimators=100,
        max_samples=1.0,
        max_features=1.0,
    )
    return Pipeline([("scaler", StandardScaler()), ("clf", bag)])

def walk_forward_regime_system(
    df_5m: pd.DataFrame,
    price_col: str = "Close",
    datetime_col: str | None = None,
    oracle_threshold: float = 0.15,
    oracle_buffer_days: int = 7,
    oracle_shift_forward_days: int = 1,
    feature_cols: Optional[List[str]] = None,
    folds: List[Tuple[pd.Timestamp, pd.Timestamp, pd.Timestamp, pd.Timestamp]] = None,
    randomized_iter: int = 25,
    random_state: int = 42,
) -> Tuple[pd.DataFrame, List[FoldResult]]:
    df = df_5m.copy()
    if datetime_col is not None:
        df[datetime_col] = pd.to_datetime(df[datetime_col])
        df = df.set_index(datetime_col)
    if not isinstance(df.index, pd.DatetimeIndex):
        raise ValueError("Need DatetimeIndex or provide datetime_col.")
    df = df.sort_index()
    
    # label
    df = oracle_regime_labels_flexible(df, base_timeframe="5T", buffer_periods=120)
    
    # features
    df = add_features(df, price_col=price_col)
    
    if feature_cols is None:
        feature_cols = [
            "ret_1", "logret_1", "vol_20", "vol_60",
            "hl_range", "candle_body",
            "atrp_14",
            "ema_14", "ema_50", "ema_slope_14", "ema_cross_14_50",
            "macd", "macd_signal", "macd_hist",
            "rsi_14",
            "vol_z_60", "obv",
        ]
    
    work = df.dropna(subset=feature_cols + ["regime_oracle"]).copy()
    
    # class encoding for sklearn/xgb: map {-1,0,1} -> {0,1,2}
    def enc(y):
        return y.map({-1: 0, 0: 1, 1: 2}).astype(int)
    
    def dec(y_int):
        inv = {0: -1, 1: 0, 2: 1}
        return np.array([inv[int(v)] for v in y_int], dtype=np.int8)
    
    # folds
    if folds is None:
        idx = work.index
        n = len(idx)
        cut1 = int(n * 0.60)
        cut2 = int(n * 0.80)
        folds = [
            (idx[0], idx[cut1-1], idx[cut1], idx[cut2-1]),
            (idx[0], idx[cut2-1], idx[cut2], idx[-1]),
        ]
        
    for c in ["hmm_regime", "xgb_regime", "bag_regime",
              "vote_aggr_xgb_hmm", "vote_cons_xgb_hmm",
              "vote_aggr_bag_hmm", "vote_cons_bag_hmm"]:
        work[c] = np.nan
        
    fold_results: List[FoldResult] = []
    
    tscv = TimeSeriesSplit(n_splits=3)
    
    xgb_param_dist = {
        "clf__max_depth": [2, 3, 4, 5, 6],
        "clf__learning_rate": [0.01, 0.03, 0.05, 0.1],
        "clf__n_estimators": [200, 400, 800],
        "clf__gamma": [0, 0.5, 1, 2],
        "clf__reg_alpha": [0, 0.1, 0.5, 1.0],
        "clf__reg_lambda": [0.5, 1.0, 2.0, 5.0],
        "clf__subsample": [0.7, 0.85, 1.0],
        "clf__colsample_bytree": [0.7, 0.85, 1.0],
    }

    bag_param_dist = {
        "clf__n_estimators": [100, 200, 400],
        "clf__max_samples": [0.5, 0.7, 1.0],
        "clf__max_features": [0.5, 0.7, 1.0],
        "clf__estimator__max_depth": [2, 3, 4, 5, None],
        "clf__estimator__min_samples_split": [2, 5, 10, 20],
    }
    
    for fold_id, (tr_s, tr_e, te_s, te_e) in enumerate(folds, start=1):
        train = work.loc[tr_s:tr_e].copy()
        test = work.loc[te_s:te_e].copy()
        if len(train) < 200 or len(test) < 50:
            raise ValueError(f"Fold {fold_id} too small. Train={len(train)}, Test={len(test)}")
            
        X_tr = train[feature_cols]
        y_tr = enc(train["regime_oracle"])
        X_te = test[feature_cols]
        y_te = enc(test["regime_oracle"])
        y_te_dec = test["regime_oracle"].values.astype(np.int8)
        
        # fit scaler on train then apply to both (to avoid leakage)
        scaler = StandardScaler()
        X_tr_s = scaler.fit_transform(X_tr.values.astype(float))
        X_te_s = scaler.transform(X_te.values.astype(float))
        
        hmm = GaussianHMM(
            n_components=3,
            covariance_type="full",
            n_iter=200,
            random_state=random_state,
        )
        print(f"Fitting HMM on fold {fold_id}...")
        hmm.fit(X_tr_s)
        test_states = hmm.predict(X_te_s)
        
        train_states = hmm.predict(X_tr_s)
        aligned_train, mapping = hungarian_align_states(train_states, train["regime_oracle"].values.astype(int), n_states=3)
        aligned_test = np.array([mapping[int(s)] for s in test_states], dtype=np.int8)
        
        test["hmm_regime"] = aligned_test
        bac_hmm = balanced_accuracy_score(y_te_dec, aligned_test)
        
        # bagging
        bag_pipe = _make_bag_pipeline(random_state=random_state)
        bag_search = RandomizedSearchCV(
            bag_pipe,
            param_distributions=bag_param_dist,
            n_iter=randomized_iter,
            scoring="balanced_accuracy",
            cv=tscv,
            random_state=random_state,
            n_jobs=-1,
            refit=True,
        )
        print(f"Fitting Bagging on fold {fold_id}...")
        bag_search.fit(X_tr, y_tr)
        bag_pred_int = bag_search.predict(X_te)
        bag_pred = dec(bag_pred_int)
        test["bag_regime"] = bag_pred
        bac_bag = balanced_accuracy_score(y_te_dec, bag_pred)
        
        # xgb
        bac_xgb = None
        xgb_pred = None
        
        xgb_pipe = _make_xgb_pipeline(random_state=random_state)
        xgb_search = RandomizedSearchCV(
            xgb_pipe,
            param_distributions=xgb_param_dist,
            n_iter=randomized_iter,
            scoring="balanced_accuracy",
            cv=tscv,
            random_state=random_state,
            n_jobs=-1,
            refit=True,
        )
        print(f"Fitting XGB on fold {fold_id}...")
        xgb_search.fit(X_tr, y_tr)
        xgb_pred_int = xgb_search.predict(X_te)
        xgb_pred = dec(xgb_pred_int)
        test["xgb_regime"] = xgb_pred
        bac_xgb = balanced_accuracy_score(y_te_dec, xgb_pred)
            
        # voting: (tree model + HMM)
        bag_aggr = _vote_aggressive(bag_pred, aligned_test)
        bag_cons = _vote_conservative(bag_pred, aligned_test)
        test["vote_aggr_bag_hmm"] = bag_aggr
        test["vote_cons_bag_hmm"] = bag_cons
        bac_vote_aggr_bag = balanced_accuracy_score(y_te_dec, bag_aggr)
        bac_vote_cons_bag = balanced_accuracy_score(y_te_dec, bag_cons)
        
        bac_vote_aggr_xgb = None
        bac_vote_cons_xgb = None
        if xgb_pred is not None:
            xgb_aggr = _vote_aggressive(xgb_pred, aligned_test)
            xgb_cons = _vote_conservative(xgb_pred, aligned_test)
            test["vote_aggr_xgb_hmm"] = xgb_aggr
            test["vote_cons_xgb_hmm"] = xgb_cons
            bac_vote_aggr_xgb = balanced_accuracy_score(y_te_dec, xgb_aggr)
            bac_vote_cons_xgb = balanced_accuracy_score(y_te_dec, xgb_cons)
            
        # write back
        work.loc[test.index, test.columns] = test
        
        print(f"Fold {fold_id} complete. Results: bac_xgb={bac_xgb}, bac_bag={bac_bag}, bac_hmm={bac_hmm}, bac_vote_aggr_xgb_hmm={bac_vote_aggr_xgb}, bac_vote_cons_xgb_hmm={bac_vote_cons_xgb}, bac_vote_aggr_bag_hmm={bac_vote_aggr_bag}, bac_vote_cons_bag_hmm={bac_vote_cons_bag}")
        fold_results.append(
            FoldResult(
                fold_id=fold_id,
                train_start=train.index[0], train_end=train.index[-1],
                test_start=test.index[0], test_end=test.index[-1],
                bac_xgb=bac_xgb,
                bac_bag=bac_bag,
                bac_hmm=bac_hmm,
                bac_vote_aggr_xgb_hmm=bac_vote_aggr_xgb,
                bac_vote_cons_xgb_hmm=bac_vote_cons_xgb,
                bac_vote_aggr_bag_hmm=bac_vote_aggr_bag,
                bac_vote_cons_bag_hmm=bac_vote_cons_bag,
            )
        )
        
    return work, fold_results

@dataclass
class ModelMetrics:
    model_name: str
    fold_id: int
    accuracy: float
    balanced_accuracy: float
    precision_bull: float
    precision_neutral: float
    precision_bear: float
    recall_bull: float
    recall_neutral: float
    recall_bear: float
    f1_bull: float
    f1_neutral: float
    f1_bear: float
    confusion_matrix: np.ndarray
    
    def print_summary(self):
        print(f"\n{'='*60}")
        print(f"Model: {self.model_name} | Fold: {self.fold_id}")
        print(f"{'='*60}")
        print(f"Accuracy:          {self.accuracy:.4f}")
        print(f"Precision:         {self.precision_bull:.4f} {self.precision_neutral:.4f} {self.precision_bear:.4f}")
        print(f"Recall:            {self.recall_bull:.4f} {self.recall_neutral:.4f} {self.recall_bear:.4f}")
        print(f"F1-Score:          {self.f1_bull:.4f} {self.f1_neutral:.4f} {self.f1_bear:.4f}")
        print(f"Balanced Accuracy: {self.balanced_accuracy:.4f}")
        print(f"\n{'-'*60}")
        print(f"{'Class':<15} {'Precision':<12} {'Recall':<12} {'F1-Score':<12}")
        print(f"{'-'*60}")
        print(f"{'Bear (-1)':<15} {self.precision_bear:<12.4f} {self.recall_bear:<12.4f} {self.f1_bear:<12.4f}")
        print(f"{'Neutral (0)':<15} {self.precision_neutral:<12.4f} {self.recall_neutral:<12.4f} {self.f1_neutral:<12.4f}")
        print(f"{'Bull (1)':<15} {self.precision_bull:<12.4f} {self.recall_bull:<12.4f} {self.f1_bull:<12.4f}")
        print(f"{'-'*60}")
        print(f"\nConfusion Matrix:")
        print(f"{'':>15} {'Pred Bear':<12} {'Pred Neutral':<12} {'Pred Bull':<12}")
        print(f"{'True Bear':<15} {self.confusion_matrix[0,0]:<12} {self.confusion_matrix[0,1]:<12} {self.confusion_matrix[0,2]:<12}")
        print(f"{'True Neutral':<15} {self.confusion_matrix[1,0]:<12} {self.confusion_matrix[1,1]:<12} {self.confusion_matrix[1,2]:<12}")
        print(f"{'True Bull':<15} {self.confusion_matrix[2,0]:<12} {self.confusion_matrix[2,1]:<12} {self.confusion_matrix[2,2]:<12}")
        print(f"{'='*60}\n")
   

@dataclass
class ProbabilityAnalysis:
    """Store probability analysis results"""
    threshold: float
    high_conf_mask: np.ndarray  # Boolean mask where max prob > threshold
    high_conf_predictions: np.ndarray  # Predictions where confident
    high_conf_actuals: np.ndarray  # Actual labels where confident
    high_conf_probs: np.ndarray  # Max probabilities where confident
    
    # Metrics
    high_conf_accuracy: float
    high_conf_count: int
    high_conf_percentage: float
    
    # Per-class breakdown
    class_breakdown: Dict[int, Dict[str, float]]
    
    # Full data for detailed analysis
    all_predictions: np.ndarray
    all_actuals: np.ndarray
    all_max_probs: np.ndarray
    
    def print_summary(self):
        """Print detailed probability analysis"""
        print(f"\n{'='*60}")
        print(f"PROBABILITY ANALYSIS (threshold = {self.threshold})")
        print(f"{'='*60}")
        print(f"High confidence samples: {self.high_conf_count} ({self.high_conf_percentage:.2f}%)")
        print(f"High confidence accuracy: {self.high_conf_accuracy:.4f}")
        print(f"\nPer-Class Breakdown:")
        print(f"{'-'*60}")
        
        label_names = {-1: "Bear", 0: "Neutral", 1: "Bull"}
        
        for label in sorted(self.class_breakdown.keys()):
            stats = self.class_breakdown[label]
            name = label_names.get(label, str(label))
            print(f"\n{name} (label={label}):")
            print(f"  Total samples:      {stats['total']}")
            print(f"  High conf samples:  {stats['high_conf_count']} ({stats['high_conf_pct']:.2f}%)")
            print(f"  High conf accuracy: {stats['high_conf_acc']:.4f}")
            print(f"  Avg probability:    {stats['avg_prob']:.4f}")
            
def analyze_prediction_probabilities(
    predictions: np.ndarray,
    actuals: np.ndarray,
    probabilities: np.ndarray,
    threshold: float = 0.7
) -> ProbabilityAnalysis:
    """
    Analyze prediction accuracy based on probability threshold
    
    Parameters:
    -----------
    predictions : np.ndarray
        Predicted labels (aligned)
    actuals : np.ndarray
        Actual labels
    probabilities : np.ndarray
        Probability matrix from HMM (n_samples, n_states)
    threshold : float
        Minimum probability threshold for "high confidence"
    
    Returns:
    --------
    ProbabilityAnalysis : Object containing all analysis results
    """
    # Get max probability for each prediction
    max_probs = probabilities.max(axis=1)
    
    # High confidence mask
    high_conf_mask = max_probs >= threshold
    
    # Extract high confidence predictions
    high_conf_predictions = predictions[high_conf_mask]
    high_conf_actuals = actuals[high_conf_mask]
    high_conf_probs = max_probs[high_conf_mask]
    
    # Calculate overall high confidence metrics
    high_conf_count = high_conf_mask.sum()
    high_conf_percentage = 100 * high_conf_count / len(predictions)
    
    if high_conf_count > 0:
        high_conf_accuracy = (high_conf_predictions == high_conf_actuals).mean()
    else:
        high_conf_accuracy = 0.0
    
    # Per-class breakdown
    class_breakdown = {}
    unique_labels = np.unique(actuals)
    
    for label in unique_labels:
        label_mask = actuals == label
        label_high_conf_mask = label_mask & high_conf_mask
        
        total = label_mask.sum()
        high_conf_label_count = label_high_conf_mask.sum()
        high_conf_label_pct = 100 * high_conf_label_count / total if total > 0 else 0
        
        if high_conf_label_count > 0:
            label_predictions = predictions[label_high_conf_mask]
            label_actuals = actuals[label_high_conf_mask]
            high_conf_label_acc = (label_predictions == label_actuals).mean()
            avg_prob = max_probs[label_high_conf_mask].mean()
        else:
            high_conf_label_acc = 0.0
            avg_prob = 0.0
        
        class_breakdown[int(label)] = {
            'total': int(total),
            'high_conf_count': int(high_conf_label_count),
            'high_conf_pct': float(high_conf_label_pct),
            'high_conf_acc': float(high_conf_label_acc),
            'avg_prob': float(avg_prob)
        }
    
    return ProbabilityAnalysis(
        threshold=threshold,
        high_conf_mask=high_conf_mask,
        high_conf_predictions=high_conf_predictions,
        high_conf_actuals=high_conf_actuals,
        high_conf_probs=high_conf_probs,
        high_conf_accuracy=high_conf_accuracy,
        high_conf_count=int(high_conf_count),
        high_conf_percentage=float(high_conf_percentage),
        class_breakdown=class_breakdown,
        all_predictions=predictions,
        all_actuals=actuals,
        all_max_probs=max_probs
    ) 

def calculate_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    model_name: str,
    fold_id: int
) -> ModelMetrics:
    # Bear=-1, neutral=0, bull=1 (used for sklearn labels and metrics indexing)
    label_map = {0: -1, 1: 0, 2: 1}
    metric_labels = [-1, 0, 1]  # bear, neutral, bull

    y_true = np.asarray(y_true).ravel()
    y_pred = np.asarray(y_pred).ravel()

    # Support both encodings: (0,1,2) from raw model states or (-1,0,1) from oracle/HMM aligned
    if np.amin(y_true) >= -1 and np.amax(y_true) <= 1 and np.amin(y_pred) >= -1 and np.amax(y_pred) <= 1:
        # Already -1, 0, 1; drop any out-of-set values if present
        valid = np.isin(y_true, metric_labels) & np.isin(y_pred, metric_labels)
        y_true_mapped = y_true[valid].astype(int)
        y_pred_mapped = y_pred[valid].astype(int)
    else:
        # 0, 1, 2 -> map to -1, 0, 1; drop unmapped
        valid = np.isin(y_true, list(label_map)) & np.isin(y_pred, list(label_map))
        y_true_mapped = np.array([label_map[int(v)] for v in y_true[valid]])
        y_pred_mapped = np.array([label_map[int(v)] for v in y_pred[valid]])

    if len(y_true_mapped) == 0:
        raise ValueError("No valid label pairs for metrics (all -1 or out-of-range).")

    # Calculate metrics
    acc = accuracy_score(y_true_mapped, y_pred_mapped)
    bac = balanced_accuracy_score(y_true_mapped, y_pred_mapped)

    # Precision, recall, f1 per class (order: bear=-1, neutral=0, bull=1)
    precision, recall, f1, support = precision_recall_fscore_support(
        y_true_mapped,
        y_pred_mapped,
        labels=metric_labels,
        zero_division=0
    )

    # Confusion matrix
    cm = confusion_matrix(y_true_mapped, y_pred_mapped, labels=metric_labels)
    
    return ModelMetrics(
        model_name=model_name,
        fold_id=fold_id,
        accuracy=acc,
        balanced_accuracy=bac,
        precision_bear=precision[0],
        precision_neutral=precision[1],
        precision_bull=precision[2],
        recall_bear=recall[0],
        recall_neutral=recall[1],
        recall_bull=recall[2],
        f1_bear=f1[0],
        f1_neutral=f1[1],
        f1_bull=f1[2],
        confusion_matrix=cm
    )
    
def make_walk_forward_folds(
    index,
    train_bars,
    test_bars,
    step_bars,
):
    folds = []
    i = train_bars
    n = len(index)
    while i + test_bars <= n:
        tr_s = index[i - train_bars]
        tr_e = index[i - 1]
        te_s = index[i]
        te_e = index[i + test_bars - 1]
        folds.append((tr_s, tr_e, te_s, te_e))    
        i += step_bars
    return folds

def test_hmm_model(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    fold_id: int = 1,
    n_states: int = 3,
    n_iter: int = 200,
    random_state: int = 42,
    plot_cm: bool = True,
    prob_threshold: float = 0.999,
    analyze_probs: bool = True,
    save_prob_plot: str = None
)-> Tuple[np.ndarray, ModelMetrics, GaussianHMM]:
    # Standardize features
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train.values.astype(float))
    X_test_scaled = scaler.transform(X_test.values.astype(float))
    
    # Fit HMM
    print("Fitting HMM...")
    hmm = GaussianHMM(
        n_components=n_states,
        covariance_type="full",
        n_iter=n_iter,
        random_state=random_state,
        verbose=False
    )
    hmm.fit(X_train_scaled)
    
    # Predict and align
    train_states = hmm.predict(X_train_scaled)
    test_states = hmm.predict(X_test_scaled)
    probabilities = hmm.predict_proba(X_test_scaled)
    
    # Hungarian alignment
    from scipy.optimize import linear_sum_assignment
    
    def hungarian_align(hmm_states, oracle_labels, n_states=3):
        label_set = (-1, 0, 1) if n_states == 3 else (-1, 1)
        C = np.zeros((n_states, len(label_set)), dtype=np.int64)
        for j in range(n_states):
            for k, ell in enumerate(label_set):
                C[j, k] = np.sum((hmm_states == j) & (oracle_labels == ell))
        cost = -C
        row_ind, col_ind = linear_sum_assignment(cost)
        state_to_label = {int(r): int(label_set[c]) for r, c in zip(row_ind, col_ind)}
        aligned = np.array([state_to_label[int(s)] for s in hmm_states], dtype=np.int8)
        return aligned, state_to_label
    
    aligned_train, mapping = hungarian_align(train_states, y_train.values.astype(int), n_states)
    aligned_test = np.array([mapping[int(s)] for s in test_states], dtype=np.int8)
    
    # Calculate metrics
    metrics = calculate_metrics(
        y_test.values.astype(np.int8),
        aligned_test,
        "HMM",
        fold_id
    )
    
    metrics.print_summary()
    
    prob_analysis = None
    if analyze_probs:
        print(f"\nAnalyzing predictions with probability threshold = {prob_threshold}...")
        prob_analysis = analyze_prediction_probabilities(
            predictions=aligned_test,
            actuals=y_test.values.astype(np.int8),
            probabilities=probabilities,
            threshold=prob_threshold
        )
        prob_analysis.print_summary()
        
    
    return aligned_test, metrics, hmm, prob_analysis
    
def test_xgb_model(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    fold_id: int = 1,
    n_estimators: int = 100,
    max_depth: int =6,
    learning_rate: float = 0.1,
    random_state: int = 42,
    plot_cm: bool = True,
    prob_threshold: float = 0.999,
    analyze_probs: bool = True,
    svae_prob_plot: str = None,
    **kwargs
) -> Tuple[np.ndarray, ModelMetrics, any, any]:
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train.values.astype(float))
    X_test_scaled = scaler.transform(X_test.values.astype(float))
    
    unique_labels = np.unique(y_train)
    n_classes = len(unique_labels)
    label_map = {label: idx for idx, label in enumerate(sorted(unique_labels))}
    reverse_map = {idx: label for label, idx in label_map.items()}
    
    y_train_mapped = y_train.map(label_map).values
    y_test_mapped = y_test.map(label_map).values
    
    xgb_params = {
        "n_estimators": n_estimators,
        'max_depth': max_depth,
        'learning_rate': learning_rate,
        'random_state': random_state,
        'objective': 'multi:softprob',
        'eval_metric': 'mlogloss',
        'tree_method': 'hist',
        'verbosity': 0,
        'num_class': n_classes
    }
    
    xgb_params.update(kwargs)
    
    print(f"Fitting XGBoost...")
    
    model = xgb.XGBClassifier(**xgb_params)
    model.fit(
        X_train_scaled,
        y_train_mapped,
        eval_set=[(X_test_scaled, y_test_mapped)],
        verbose=False
    )
    
    raw_pred = np.asarray(model.predict(X_test_scaled))
    if raw_pred.ndim > 1:
        predictions_mapped = np.argmax(raw_pred, axis=1)
    else:
        predictions_mapped = raw_pred.ravel()
    probabilities = model.predict_proba(X_test_scaled)
    
    predictions = np.array([reverse_map[int(pred)] for pred in predictions_mapped], dtype=np.int8)

    
    metrics = calculate_metrics(
        y_test.values.astype(np.int8),
        predictions,
        "XGB",
        fold_id
    )
    
    metrics.print_summary()
    
    prob_analysis = None
    
    return predictions, metrics, model, prob_analysis

def test_model(
    df: pd.DataFrame,
    price_col: str = "Close",
    feature_cols: Optional[List[str]] = None,
    folds: Optional[List[Tuple[pd.Timestamp, pd.Timestamp, pd.Timestamp, pd.Timestamp]]] = None,
    randomized_iter: int = 25,
    random_state: int = 42,
    model_name: str = "HMM",
):
    # Prepare data
    work = df.copy()
    
    # Add oracle labels
    work = oracle_regime_labels_flexible(work, base_timeframe="30T", return_timeframe="30T", buffer_periods=0, price_col=price_col)
    # Add features
    work = add_features(work, price_col=price_col)
    
    
    if feature_cols is None:
        feature_cols = [
            "logret_1",
            # "ret_1",
            # "ret_1", "logret_1", 
            # "hl_range", "candle_body",
            # "atrp_14",
            # "ema_14", "ema_50", "ema_slope_14", "ema_cross_14_50",
            # "macd", "macd_signal", "macd_hist",
            # "macd_hist"
            "rsi_14",
            "mfi_14",
            # "fisher_14",
            # "fisher_trigger_14",
            # "vol_20", "vol_60",
            # "vol_z_60", "obv",
        ]
    print(work)
    work = work.dropna(subset=feature_cols + ["regime_oracle"]).copy()
   
    # Create folds if not provided
    # if folds is None:
    #     idx = work.index
    #     n = len(idx)
    #     if n < 2:
    #         raise ValueError(
    #             f"Not enough rows after dropna (n={n}). "
    #             "Check that oracle_regime_labels_flexible and add_features produce valid data, "
    #             "or pass explicit folds= to test_model."
    #         )
    #     cut1 = max(1, int(n * 0.60))
    #     cut2 = min(max(cut1 + 1, int(n * 0.80)), n - 1)
    #     cut3 = min(max(cut2 + 1, int(n * 0.90)), n - 1)
    #     cut4 = min(max(cut3 + 1, int(n * 0.95)), n - 1)
    #     folds = [
    #         (idx[0], idx[cut1 - 1], idx[cut1], idx[cut2 - 1]),
    #         (idx[0], idx[cut2 - 1], idx[cut2], idx[cut3 - 1]),
    #         (idx[0], idx[cut3 - 1], idx[cut3], idx[cut4 - 1]),
    #         (idx[0], idx[cut4 - 1], idx[cut4], idx[-1]),
    #     ]
    train_bars = int(len(work.index) * 0.4)
    test_bars = int(len(work.index) * 0.1)
    step_bars = int(len(work.index) * 0.1)
    folds = make_walk_forward_folds(
        work.index,
        train_bars=train_bars,
        test_bars=test_bars,
        step_bars=step_bars,
    )
    
    all_metrics = []
    predictions = {
        'hmm': [],
        'xgb': [],
        'ensemble': [],
        'actual': []
    }
    
    for fold_id, (tr_s, tr_e, te_s, te_e) in enumerate(folds, start=1):
        print(f"\n{'='*80}")
        print(f"FOLD {fold_id}: Train [{tr_s} to {tr_e}] | Test [{te_s} to {te_e}]")
        print(f"{'='*80}")
        
        train = work.loc[tr_s:tr_e].copy()
        test = work.loc[te_s:te_e].copy()
        
        X_train = train[feature_cols]
        y_train = train["regime_oracle"]
        X_test = test[feature_cols]
        y_test = test["regime_oracle"]
        
        # Test HMM
        if model_name == "HMM":
            hmm_pred, hmm_metrics, hmm_model, prob_analysis = test_hmm_model(
                X_train, y_train, X_test, y_test,
                fold_id=fold_id,
                random_state=random_state,
                analyze_probs=True,
                n_states=2
                
            )
            all_metrics.append(hmm_metrics)
            predictions['hmm'].append(hmm_pred)
            predictions['actual'].append(y_test)
        elif model_name == "XGB":
            xgb_pred, xgb_metrics, xgb_model, prob_analysis = test_xgb_model(
                X_train, y_train, X_test, y_test,
                fold_id=fold_id,
                random_state=random_state,
                analyze_probs=True,
                n_states=2
            )
            all_metrics.append(xgb_metrics)
            predictions['xgb'].append(xgb_pred)
            predictions['actual'].append(y_test)
        elif model_name == "ENSEMBLE":
            ensemble_pred, ensemble_metrics, models, _ = test_voting_model(
                X_train=X_train,
                y_train=y_train,
                X_test=X_test,
                y_test=y_test,
                fold_id=fold_id,
                n_states=2,
                hmm_n_iter=200,
                n_estimators=200,
                max_depth=3,
                learning_rate=0.05,
                random_state=42,
                voting_strategy="conservative",
                analyze_probs=False
            )
            all_metrics.append(ensemble_metrics)
            predictions['ensemble'].append(ensemble_pred)
            predictions['actual'].append(y_test)
        else:
            raise ValueError(f"Invalid model name: {model_name}")
    return predictions


def _fit_and_predict_fold(
    model_name: str,
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_test: pd.DataFrame,
    n_states: int,
    random_state: int,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Fit model on (X_train, y_train), predict on X_train and X_test.
    Returns (pred_train, pred_test) as int8 arrays in {-1, 0, 1}.
    """
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train.values.astype(float))
    X_test_scaled = scaler.transform(X_test.values.astype(float))

    if model_name == "HMM":
        hmm = GaussianHMM(
            n_components=n_states,
            covariance_type="full",
            n_iter=200,
            random_state=random_state,
            verbose=False,
        )
        hmm.fit(X_train_scaled)
        train_states = hmm.predict(X_train_scaled)
        test_states = hmm.predict(X_test_scaled)

        def hungarian_align(hmm_states, oracle_labels, n_s=3):
            label_set = (-1, 0, 1) if n_s == 3 else (-1, 1)
            C = np.zeros((n_s, len(label_set)), dtype=np.int64)
            for j in range(n_s):
                for k, ell in enumerate(label_set):
                    C[j, k] = np.sum((hmm_states == j) & (oracle_labels == ell))
            cost = -C
            row_ind, col_ind = linear_sum_assignment(cost)
            state_to_label = {int(r): int(label_set[c]) for r, c in zip(row_ind, col_ind)}
            aligned = np.array([state_to_label[int(s)] for s in hmm_states], dtype=np.int8)
            return aligned, state_to_label

        aligned_train, mapping = hungarian_align(train_states, y_train.values.astype(int), n_states)
        pred_train = aligned_train
        pred_test = np.array([mapping[int(s)] for s in test_states], dtype=np.int8)
        return pred_train, pred_test

    elif model_name == "XGB":
        unique_labels = np.unique(y_train)
        label_map = {label: idx for idx, label in enumerate(sorted(unique_labels))}
        reverse_map = {idx: label for label, idx in label_map.items()}
        y_train_mapped = y_train.map(label_map).values
        model = xgb.XGBClassifier(
            n_estimators=200,
            max_depth=3,
            learning_rate=0.05,
            random_state=random_state,
            objective="multi:softprob",
            eval_metric="mlogloss",
            tree_method="hist",
            verbosity=0,
            num_class=len(unique_labels),
        )
        model.fit(X_train_scaled, y_train_mapped)

        def _predict(X_scaled):
            raw = np.asarray(model.predict(X_scaled))
            if raw.ndim > 1:
                mapped = np.argmax(raw, axis=1)
            else:
                mapped = raw.ravel()
            return np.array([reverse_map[int(p)] for p in mapped], dtype=np.int8)

        return _predict(X_train_scaled), _predict(X_test_scaled)

    elif model_name == "ENSEMBLE":
        # HMM preds
        hmm_train, hmm_test = _fit_and_predict_fold(
            "HMM", X_train, y_train, X_test, n_states, random_state
        )
        # XGB preds
        xgb_train, xgb_test = _fit_and_predict_fold(
            "XGB", X_train, y_train, X_test, n_states, random_state
        )
        # Conservative vote: agree -> that label, disagree -> 0
        def vote_conservative(a, b):
            out = np.zeros(len(a), dtype=np.int8)
            agree = a == b
            out[agree] = a[agree]
            out[~agree] = 0
            return out
        return vote_conservative(hmm_train, xgb_train), vote_conservative(hmm_test, xgb_test)

    else:
        raise ValueError(f"Invalid model_name: {model_name}")


def predict_all_labels_and_save(
    df: pd.DataFrame,
    model_name: str,
    price_col: str = "Close",
    feature_cols: Optional[List[str]] = None,
    save_path: str = "regime_predictions_all.csv",
    random_state: int = 42,
    n_states: int = 3,
    train_bars_frac: float = 0.1,
    test_bars_frac: float = 0.05,
    step_bars_frac: float = 0.05,
    timeframe: str = "5T",
) -> pd.DataFrame:
    """
    Walk-forward (incremental) same as test_model: each fold trains on train window,
    predicts on both train and test. Store predictions for both; add column 'split'
    (train/test) and 'regime_pred'. Rows get prediction from the fold that covers them;
    test overwrites train when a row appears in a test set.
    """
    work = df.copy()
    work = oracle_regime_labels_flexible(
        work, base_timeframe=timeframe, return_timeframe=timeframe, buffer_periods=0, price_col=price_col
    )
    work = add_features(work, price_col=price_col)

    if feature_cols is None:
        feature_cols = ["logret_1", "rsi_14", "mfi_14"]
    work = work.dropna(subset=feature_cols + ["regime_oracle"]).copy()

    n = len(work.index)
    train_bars = int(n * train_bars_frac)
    test_bars = int(n * test_bars_frac)
    step_bars = int(n * step_bars_frac)
    folds = make_walk_forward_folds(
        work.index,
        train_bars=train_bars,
        test_bars=test_bars,
        step_bars=step_bars,
    )

    regime_pred = np.full(len(work), np.nan, dtype=float)
    split = np.full(len(work), "", dtype=object)  # "train" or "test"

    for fold_id, (tr_s, tr_e, te_s, te_e) in enumerate(folds, start=1):
        print(f"\nFOLD {fold_id}: Train [{tr_s} to {tr_e}] | Test [{te_s} to {te_e}]")
        train = work.loc[tr_s:tr_e].copy()
        test = work.loc[te_s:te_e].copy()
        X_train = train[feature_cols]
        y_train = train["regime_oracle"]
        X_test = test[feature_cols]

        pred_train, pred_test = _fit_and_predict_fold(
            model_name=model_name,
            X_train=X_train,
            y_train=y_train,
            X_test=X_test,
            n_states=n_states,
            random_state=random_state,
        )
        
        pred_train = np.asarray(pred_train).ravel()
        pred_test = np.asarray(pred_test).ravel()

        train_indices = work.index.get_indexer(train.index)
        test_indices = work.index.get_indexer(test.index)

        # Assign test predictions (out-of-sample) for every fold
        if len(pred_test) != len(test_indices):
            pred_test = pred_test[: len(test_indices)]
        regime_pred[test_indices] = pred_test
        split[test_indices] = "test"

        # Assign train predictions only for fold 1 (start fold); all other rows are test preds from their fold
        if fold_id == 1:
            for i, idx in enumerate(train_indices):
                if idx < 0:
                    continue
                if i < len(pred_train):
                    regime_pred[idx] = pred_train[i]
                    split[idx] = "train"

    work["regime_pred"] = regime_pred
    work["split"] = split
    work.to_csv(save_path)
    n_total = np.sum(~np.isnan(regime_pred))
    n_train = np.sum(split == "train")
    n_test = np.sum(split == "test")
    print(f"Saved {len(work)} rows to {save_path} (regime_pred: {n_total} total; train={n_train}, test={n_test})")
    return work


def test_voting_model(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    fold_id: int = 1,
    # HMM parameters
    n_states: int = 3,
    hmm_n_iter: int = 200,
    # XGBoost parameters
    n_estimators: int = 100,
    max_depth: int = 6,
    learning_rate: float = 0.1,
    # Common parameters
    random_state: int = 42,
    voting_strategy: str = "aggressive",  # "aggressive" or "conservative"
    plot_cm: bool = True,
    prob_threshold: float = 0.999,
    analyze_probs: bool = True,
    save_prob_plot: str = None,
    **xgb_kwargs
) -> Tuple[np.ndarray, ModelMetrics, dict, any]:
    print(f"{'='*60}")
    print("TRAINING ENSEMBLE VOTING MODEL")
    print(f"Voting Strategy: {voting_strategy.upper()}")
    print(f"{'='*60}")
    
    # Train HMM model
    print(f"\n[1/2] Training HMM...")
    hmm_pred, hmm_metrics, hmm_model, hmm_prob_analysis = test_hmm_model(
        X_train=X_train,
        y_train=y_train,
        X_test=X_test,
        y_test=y_test,
        fold_id=fold_id,
        n_states=n_states,
        n_iter=hmm_n_iter,
        random_state=random_state,
        plot_cm=False,
        prob_threshold=prob_threshold,
        analyze_probs=False,
        save_prob_plot=None
    )
    
    # Train XGBoost model
    print("\n[2/2] Training XGBoost...")
    xgb_pred, xgb_metrics, xgb_model, xgb_prob_analysis = test_xgb_model(
        X_train=X_train,
        y_train=y_train,
        X_test=X_test,
        y_test=y_test,
        fold_id=fold_id,
        n_estimators=n_estimators,
        max_depth=max_depth,
        learning_rate=learning_rate,
        random_state=random_state,
        plot_cm=False,
        prob_threshold=prob_threshold,
        analyze_probs=False,
        save_prob_plot=None,
        **xgb_kwargs
    )
    
    # Apply voting strategy
    print(f"\nApplying {voting_strategy} voting...")
    if voting_strategy.lower() == "aggressive":
        ensemble_pred = _vote_aggressive(hmm_pred, xgb_pred)
    elif voting_strategy.lower() == "conservative":
        ensemble_pred = _vote_conservative(hmm_pred, xgb_pred)
    else:
        raise ValueError(f"Unknown voting strategy: {voting_strategy}. Use 'aggressive' or 'conservative'.")
    
    # Calculate ensemble metrics
    print("\n" + "="*60)
    print("ENSEMBLE VOTING RESULTS")
    print("="*60)
    ensemble_metrics = calculate_metrics(
        y_test.values.astype(np.int8),
        ensemble_pred,
        f"Voting-{voting_strategy.capitalize()}",
        fold_id
    )
    
    ensemble_metrics.print_summary()
    
    # Print comparison
    # print("\n" + "="*60)
    # print("MODEL COMPARISON")
    # print("="*60)
    # print(f"{'Metric':<20} {'HMM':<15} {'XGBoost':<15} {'Ensemble':<15}")
    # print("-"*60)
    # print(f"{'Accuracy':<20} {hmm_metrics.accuracy:<15.4f} {xgb_metrics.accuracy:<15.4f} {ensemble_metrics.accuracy:<15.4f}")
    # print(f"{'Precision':<20} {hmm_metrics.precision:<15.4f} {xgb_metrics.precision:<15.4f} {ensemble_metrics.precision:<15.4f}")
    # print(f"{'Recall':<20} {hmm_metrics.recall:<15.4f} {xgb_metrics.recall:<15.4f} {ensemble_metrics.recall:<15.4f}")
    # print(f"{'F1-Score':<20} {hmm_metrics.f1:<15.4f} {xgb_metrics.f1:<15.4f} {ensemble_metrics.f1:<15.4f}")
    
    # Agreement analysis
    agreement = np.mean(hmm_pred == xgb_pred)
    print(f"\nModel Agreement: {agreement:.2%}")
    
    # Analyze where models disagree
    disagree_mask = hmm_pred != xgb_pred
    if disagree_mask.any():
        print(f"Disagreement cases: {disagree_mask.sum()} out of {len(y_test)} ({disagree_mask.sum()/len(y_test):.2%})")
        print("\nDisagreement breakdown:")
        for hmm_val in [-1, 0, 1]:
            for xgb_val in [-1, 0, 1]:
                if hmm_val != xgb_val:
                    count = np.sum((hmm_pred == hmm_val) & (xgb_pred == xgb_val))
                    if count > 0:
                        print(f"  HMM={hmm_val:2d}, XGB={xgb_val:2d}: {count:4d} cases")
    
    # Probability analysis (if requested)
    prob_analysis = None
    if analyze_probs:
        print(f"\nNote: Probability analysis not available for ensemble voting.")
        print("      Individual model probabilities are not combined.")
    
    # Store all models and predictions
    models = {
        'hmm_model': hmm_model,
        'xgb_model': xgb_model,
        'hmm_predictions': hmm_pred,
        'xgb_predictions': xgb_pred,
        'hmm_metrics': hmm_metrics,
        'xgb_metrics': xgb_metrics,
        'voting_strategy': voting_strategy,
        'agreement': agreement
    }
    
    return ensemble_pred, ensemble_metrics, models, prob_analysis
    
    
# def plot_regime_predictions(
#     df: pd.DataFrame,
#     predictions: pd.DataFrame,
#     price_col: str = "Close",
#     pred_col: str = "ensemble",
#     actual_col: str = "actual",
#     figsize: tuple = (20, 10),
#     save_path: str = None,
#     title: str = None
# ):
#     import matplotlib.patches as mpatches
    
#     # Extract predictions and actuals from dict
#     pred_values = predictions[pred_col]
#     actual_values = predictions[actual_col]
    
#     # Flatten if multi-fold (list of arrays/Series) into single 1D arrays
#     if isinstance(pred_values, list):
#         pred_values = np.concatenate([np.asarray(p).ravel() for p in pred_values])
#     else:
#         pred_values = np.asarray(pred_values).ravel()
#     if isinstance(actual_values, list):
#         actual_values = np.concatenate([np.asarray(a).ravel() for a in actual_values])
#     else:
#         actual_values = np.asarray(actual_values).ravel()
    
#     # Create aligned dataframe with predictions
#     # Assumes predictions align with the last N rows of df
#     n_predictions = len(pred_values)
#     aligned_df = df.iloc[-n_predictions:].copy()
#     aligned_df['predicted'] = pred_values
#     aligned_df['actual'] = actual_values
    
#     # Define regime colors
#     regime_colors_solid = {
#         -1: '#ff6464',  # Red
#         0: '#c8c8c8',   # Gray
#         1: '#64ff64'    # Green
#     }
    
#     regime_names = {
#         -1: 'Bearish',
#         0: 'Neutral',
#         1: 'Bullish'
#     }
    
#     # Create figure with subplots
#     fig, (ax1, ax2) = plt.subplots(2, 1, figsize=figsize, 
#                                      gridspec_kw={'height_ratios': [3, 3], 'hspace': 0.3})
    
#     # Plot 1: Actual regimes
#     ax1.plot(aligned_df.index, aligned_df[price_col], 
#              color='black', linewidth=1.5, label='Close Price', zorder=2)
    
#     # Highlight actual regimes
#     for regime in [-1, 0, 1]:
#         regime_mask = aligned_df['actual'] == regime
#         if regime_mask.any():
#             # Get continuous segments
#             segments = []
#             start = None
#             for i, (idx, val) in enumerate(zip(aligned_df.index, regime_mask)):
#                 if val and start is None:
#                     start = idx
#                 elif not val and start is not None:
#                     segments.append((start, aligned_df.index[i-1]))
#                     start = None
#             if start is not None:
#                 segments.append((start, aligned_df.index[-1]))
            
#             # Plot each segment
#             for seg_start, seg_end in segments:
#                 ax1.axvspan(seg_start, seg_end, 
#                            alpha=0.3, 
#                            color=regime_colors_solid[regime],
#                            zorder=1)
    
#     ax1.set_ylabel('Price', fontsize=12, fontweight='bold')
#     ax1.set_title(title or 'Price with Actual Regimes', fontsize=14, fontweight='bold')
#     ax1.grid(True, alpha=0.3, linestyle='--')
    
#     # Create legend for regimes
#     actual_patches = [mpatches.Patch(color=regime_colors_solid[r], alpha=0.3, 
#                                      label=f'{regime_names[r]} (Actual)')
#                      for r in [-1, 0, 1]]
#     ax1.legend(handles=[mpatches.Patch(color='black', label='Close Price')] + actual_patches,
#               loc='upper left', fontsize=10)
    
#     # Plot 2: Predicted regimes
#     ax2.plot(aligned_df.index, aligned_df[price_col], 
#              color='black', linewidth=1.5, label='Close Price', zorder=2)
    
#     # Highlight predicted regimes
#     for regime in [-1, 0, 1]:
#         regime_mask = aligned_df['predicted'] == regime
#         if regime_mask.any():
#             # Get continuous segments
#             segments = []
#             start = None
#             for i, (idx, val) in enumerate(zip(aligned_df.index, regime_mask)):
#                 if val and start is None:
#                     start = idx
#                 elif not val and start is not None:
#                     segments.append((start, aligned_df.index[i-1]))
#                     start = None
#             if start is not None:
#                 segments.append((start, aligned_df.index[-1]))
            
#             # Plot each segment
#             for seg_start, seg_end in segments:
#                 ax2.axvspan(seg_start, seg_end, 
#                            alpha=0.3, 
#                            color=regime_colors_solid[regime],
#                            zorder=1)
    
#     ax2.set_xlabel('Date', fontsize=12, fontweight='bold')
#     ax2.set_ylabel('Price', fontsize=12, fontweight='bold')
#     ax2.set_title('Price with Predicted Regimes', fontsize=14, fontweight='bold')
#     ax2.grid(True, alpha=0.3, linestyle='--')
    
#     # Create legend for predicted regimes
#     pred_patches = [mpatches.Patch(color=regime_colors_solid[r], alpha=0.3, 
#                                    label=f'{regime_names[r]} (Predicted)')
#                    for r in [-1, 0, 1]]
#     ax2.legend(handles=[mpatches.Patch(color='black', label='Close Price')] + pred_patches,
#               loc='upper left', fontsize=10)
    
#     # Add statistics text
#     accuracy = np.mean(aligned_df['predicted'] == aligned_df['actual'])
#     stats_text = f'Accuracy: {accuracy:.2%}\n'
#     stats_text += f'Total Samples: {len(aligned_df)}'
    
#     fig.text(0.99, 0.01, stats_text, 
#              ha='right', va='bottom',
#              fontsize=10, 
#              bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
    
#     plt.tight_layout()
    
#     if save_path:
#         plt.savefig(save_path, dpi=300, bbox_inches='tight')
#         print(f"Plot saved to {save_path}")
    
#     plt.show()

# if __name__ == "__main__":
    
    
#     df = pd.read_csv("data1mins.csv")
#     df["Date"] = pd.to_datetime(df["Date"])
#     df = df.set_index("Date")
#     df = add_kalman_filtered_price(df, price_col="Close", out_col="close_filtered")
    

#     MODEL_FOR_PREDICT_ALL = "ENSEMBLE"
#     SAVE_CSV_PATH = "data5mins_regime_predictions_ensemble.csv"
#     labeled_df = predict_all_labels_and_save(
#         df=df,
#         model_name=MODEL_FOR_PREDICT_ALL,
#         price_col="close_filtered",
#         save_path=SAVE_CSV_PATH,
#         random_state=42,
#         n_states=2,
#         timeframe="5T",
#     )

#     # Optional: run walk-forward test_model for metrics
#     # predictions = test_model(df, price_col="Close", model_name=MODEL_FOR_PREDICT_ALL)
#     # df = pd.read_csv("data5mins_regime_predictions_ensemble.csv")
#     # predictions = {
#     #     'regime_oracle': df['regime_oracle'],
#     #     'regime_pred': df['regime_pred'],
#     # }
#     # plot_regime_predictions(
#     #     df=df,
#     #     predictions=predictions,
#     #     price_col="Close",
#     #     pred_col="regime_pred",
#     #     actual_col="regime_oracle",
#     #     save_path="regime_predictions_separate.png",
#     #     title="Market Regime Analysis - Ensemble Model"
#     # )
    
    
#     # ensemble_pred, ensemble_metrics, models, _ = test_voting_model(
#     #     X_train=X_train,
#     #     y_train=y_train,
#     #     X_test=X_test,
#     #     y_test=y_test,
#     #     fold_id=1,
#     #     n_states=3,
#     #     hmm_n_iter=200,
#     #     n_estimators=200,
#     #     max_depth=5,
#     #     learning_rate=0.05,
#     #     random_state=42,
#     #     voting_strategy="aggressive",
#     #     analyze_probs=False
#     # )
#     # hmm_model = models['hmm_model']
#     # xgb_model = models['xgb_model']
#     # agreement_rate = models['agreement'] 
        
#     # test_model(df, price_col="Close", model_name="XGB")
    
    
    
#     # df = oracle_regime_labels_flexible(df, base_timeframe="30T", return_timeframe="30T", buffer_periods=0)
#     # df.to_csv("data5mins_regime_labels.csv")
#     # plot_regime_and_price(df, title="Close Price & Regime (Bull / Neutral / Bear)", save_path=None)
#     # labeled_df, metrics = walk_forward_regime_system(
#     #     df,
#     #     price_col="Close",
#     #     oracle_threshold=0.15,
#     #     oracle_buffer_days=7,
#     #     oracle_shift_forward_days=1,
#     #     randomized_iter=20,   # speed vs search quality
#     # )

#     # print(metrics)
#     # labeled_df[["Close","regime_oracle","hmm_regime","bag_regime","vote_aggr_bag_hmm","vote_cons_bag_hmm"]].tail()