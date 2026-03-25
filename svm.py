import sys
######### load paths ##########
import loadlibs
import pandas as pd
import numpy as np
import pickle
import datetime
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
import warnings
warnings.filterwarnings('ignore')

from alpha_base import *
from utils import *

alpha_cfg = load_config("./config.json")
print(alpha_cfg)


# ════════════════════════════════════════════════════════════
# TECHNICAL INDICATORS
# ════════════════════════════════════════════════════════════

def _atr(df: pd.DataFrame, period: int = 14) -> pd.Series:
    high = df['High'].astype(float)
    low = df['Low'].astype(float)
    close = df['Close'].astype(float)
    prev_close = close.shift(1)
    tr = pd.concat([
        (high - low).abs(),
        (high - prev_close).abs(),
        (low - prev_close).abs()
    ], axis=1).max(axis=1)
    return tr.ewm(alpha=1/period, adjust=False).mean()


def _rsi(close: pd.Series, period: int = 14) -> pd.Series:
    delta = close.diff()
    gain = delta.clip(lower=0)
    loss = (-delta).clip(lower=0)
    avg_gain = gain.ewm(alpha=1/period, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1/period, adjust=False).mean()
    rs = avg_gain / (avg_loss + 1e-12)
    return 100 - (100 / (1 + rs))


def _mfi(df: pd.DataFrame, period: int = 14) -> pd.Series:
    high = df['High'].astype(float)
    low = df['Low'].astype(float)
    close = df['Close'].astype(float)
    volume = df['Volume'].astype(float)

    typical_price = (high + low + close) / 3
    raw_money_flow = typical_price * volume
    price_diff = typical_price.diff()
    positive_flow = pd.Series(0.0, index=df.index)
    negative_flow = pd.Series(0.0, index=df.index)

    positive_flow[price_diff > 0] = raw_money_flow[price_diff > 0]
    negative_flow[price_diff < 0] = raw_money_flow[price_diff < 0]

    positive_mf = positive_flow.rolling(window=period).sum()
    negative_mf = negative_flow.rolling(window=period).sum()
    money_flow_ratio = positive_mf / (negative_mf + 1e-12)
    return 100 - (100 / (1 + money_flow_ratio))


def _fisher(df: pd.DataFrame, period: int = 14) -> tuple:
    high = df['High'].astype(float)
    low = df['Low'].astype(float)
    median_price = (high + low) / 2

    min_low = low.rolling(window=period).min()
    max_high = high.rolling(window=period).max()

    price_range = (max_high - min_low).replace(0, 1e-12)
    normalized = 2 * ((median_price - min_low) / price_range) - 1
    normalized = normalized.clip(-0.999, 0.999)

    fisher_raw = 0.5 * np.log((1 + normalized) / (1 - normalized + 1e-12))
    fisher = fisher_raw.ewm(span=5, adjust=False).mean()
    trigger = fisher.shift(1)
    return fisher, trigger


# ════════════════════════════════════════════════════════════
# KALMAN FILTER
# ════════════════════════════════════════════════════════════

def add_kalman_filtered_price(
    df: pd.DataFrame,
    price_col: str = "Close",
    out_col: str = "close_filtered",
    process_noise: float = 0.01,
    observation_noise: float = 0.1,
) -> pd.DataFrame:
    out = df.copy()
    prices = out[price_col].astype(float).values
    if np.any(np.isnan(prices)):
        prices = pd.Series(prices).ffill().bfill().values

    n = len(prices)
    filtered_states = np.zeros(n)
    x_filt = prices[0]
    P_filt = 1.0

    for t in range(n):
        y_t = prices[t]
        x_pred = x_filt
        P_pred = (1.0 + process_noise) if t == 0 else (P_filt + process_noise)
        innovation = y_t - x_pred
        S = P_pred + observation_noise
        K = P_pred / S
        x_filt = x_pred + K * innovation
        P_filt = (1 - K) * P_pred
        filtered_states[t] = x_filt

    out[out_col] = filtered_states
    return out


# ════════════════════════════════════════════════════════════
# FEATURE ENGINEERING
# ════════════════════════════════════════════════════════════

FEATURE_COLS = [
    'ret_1', 'logret_1', 'logret_10', 'logret_20', 'logret_50',
    'atr_14', 'atrp_14', 'rsi_14', 'mfi_14', 'fisher_14', 'fisher_trigger_14'
]


def add_features(
    df: pd.DataFrame,
    price_col: str = "Close",
    use_period: bool = True,
) -> pd.DataFrame:
    out = df.copy()
    close = out[price_col].astype(float)

    out["ret_1"]    = close.pct_change(fill_method=None)
    out["logret_1"] = np.log(close.replace(0, np.nan)).diff()
    if use_period:
        out['logret_10'] = np.log(close.replace(0, np.nan)).diff(10)
        out['logret_20'] = np.log(close.replace(0, np.nan)).diff(20)
        out['logret_50'] = np.log(close.replace(0, np.nan)).diff(50)

    out["atr_14"]  = _atr(out, 14)
    out["atrp_14"] = out["atr_14"] / (close.abs() + 1e-12)
    out["rsi_14"]  = _rsi(close, 14)
    out["mfi_14"]  = _mfi(out, 14)
    out["fisher_14"], out["fisher_trigger_14"] = _fisher(out, 14)

    out.replace([np.inf, -np.inf], np.nan, inplace=True)
    return out


def read_expiration_date(path: str = 'data/expiration_date.csv') -> set:
    df = pd.read_csv(path)
    df['Date'] = pd.to_datetime(df['Date'])
    return set(map(lambda x: x.date(), df['Date']))


# ════════════════════════════════════════════════════════════
# ALPHA CLASS
# ════════════════════════════════════════════════════════════

class alpha_SVM(AlphaBase):
    """
    Alpha SVM:
    - Nhận config khi init
    - Nhận dm_list khi run
    - Load pre-trained SVMPipeline từ file .pkl
    - Sinh tín hiệu Position dựa trên xác suất dự đoán của SVM
    """

    def __init__(self, alpha_config: alpha_cfg):
        super().__init__(alpha_config)
        self.params = alpha_config.get("parameters")

        # Load pre-trained SVM model từ đường dẫn trong config
        model_path = self.params.get("model_path", "svm_model.pkl")
        with open(model_path, "rb") as f:
            self._svm = pickle.load(f)
        print(f"Loaded SVM model from: {model_path}")

        self._expiration_date = read_expiration_date(
            self.params.get("expiration_date_path", "data/expiration_date.csv")
        )

    def _generate(self, dm_list):
        # ── 1. Lấy DM mục tiêu ───────────────────────────────────────────────
        dm = next(
            (d for d in dm_list if d.ticker == "vn30f1m" and d.timeframe == "15m"),
            None
        )
        if dm is None:
            raise RuntimeError("Không tìm thấy DM vn30f1m | 15m")

        data = dm.data.copy()
        data.columns = [c.capitalize() for c in data.columns]  # Chuẩn hóa tên cột

        # Đổi tên cột Datetime → Date để tương thích nội bộ
        if 'Datetime' in data.columns:
            data = data.rename(columns={'Datetime': 'Date'})

        # ── 2. Feature engineering (Kalman + indicators) ─────────────────────
        data = add_kalman_filtered_price(data, price_col="Close", out_col="close_filtered")
        data = add_features(data, price_col="close_filtered", use_period=True)

        # ── 3. Dự đoán xác suất tăng giá ─────────────────────────────────────
        X_feat = data[FEATURE_COLS].ffill().bfill()
        proba  = self._svm.model.predict_proba(X_feat)   # shape (n, 2)
        data['prob'] = proba[:, 1]                        # xác suất class 1 (tăng)

        # ── 4. Sinh tín hiệu vị thế ───────────────────────────────────────────
        long_sig     = self.params.get('long_sig', 0.6)
        short_sig    = self.params.get('short_sig', 0.41)
        max_hold_bar = self.params.get('max_hold_bar', 7)

        pos      = 0
        prev_pos = 0
        hold_bar = 0
        position = []

        for i in range(len(data)):
            prob = data['prob'].iloc[i]

            if prob > long_sig:
                pos = 1
            elif prob < short_sig:
                pos = -1
            elif hold_bar > max_hold_bar:
                pos = 0
                hold_bar = 0

            # Reset vị thế ngày đáo hạn lúc 14:45
            if data['Date'].iloc[i].time() == datetime.time(14, 45):
                if data['Date'].iloc[i].date() in self._expiration_date:
                    pos = 0

            if prev_pos == pos:
                hold_bar += 1

            prev_pos = pos
            position.append(pos)

        data['Position'] = position

        # Đổi lại tên cột Date → Datetime để khớp output chuẩn
        data = data.rename(columns={'Date': 'Datetime'})

        return data[["Datetime", "Close", "Position"]]