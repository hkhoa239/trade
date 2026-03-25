import numpy as np
import pandas as pd
import pickle
import datetime
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
import warnings
warnings.filterwarnings('ignore')

# ════════════════════════════════════════════════════════════
# 1. TECHNICAL INDICATORS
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
# 2. KALMAN FILTER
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
# 3. FEATURE ENGINEERING
# ════════════════════════════════════════════════════════════

FEATURE_COLS = [
    'ret_1', 'logret_1', 'logret_10', 'logret_20', 'logret_50',
    'atr_14', 'atrp_14', 'rsi_14', 'mfi_14', 'fisher_14', 'fisher_trigger_14'
]


def add_features(
    df: pd.DataFrame,
    price_col: str = "Close",
    use_period: bool = False,
) -> pd.DataFrame:
    out = df.copy()
    close = out[price_col].astype(float)

    out["ret_1"] = close.pct_change(fill_method=None)
    out["logret_1"] = np.log(close.replace(0, np.nan)).diff()
    if use_period:
        out['logret_10'] = np.log(close.replace(0, np.nan)).diff(10)
        out['logret_20'] = np.log(close.replace(0, np.nan)).diff(20)
        out['logret_50'] = np.log(close.replace(0, np.nan)).diff(50)

    out["atr_14"] = _atr(out, 14)
    out["atrp_14"] = out["atr_14"] / (close.abs() + 1e-12)
    out["rsi_14"] = _rsi(close, 14)
    out["mfi_14"] = _mfi(out, 14)
    out["fisher_14"], out["fisher_trigger_14"] = _fisher(out, 14)

    out.replace([np.inf, -np.inf], np.nan, inplace=True)
    return out


# ════════════════════════════════════════════════════════════
# 4. PREPROCESSING
# ════════════════════════════════════════════════════════════

def make_target(
    df: pd.DataFrame,
    forward_bars: int = 4,
    threshold_pct: float = 0.0
) -> pd.Series:
    """
    Binary target:
        1 = Price after `forward_bars` > current price + threshold
        0 = otherwise
    """
    future_ret = df['Close'].shift(-forward_bars) / df['Close'] - 1
    target = (future_ret > threshold_pct / 100).astype(int)
    return target.rename('target')


def preprocess(
    features: pd.DataFrame,
    target: pd.Series,
    drop_nan_thresh: float = 0.3
) -> tuple:
    """Clean NaNs and align target."""
    df_all = features.copy()
    df_all['target'] = target
    df_all = df_all.dropna(subset=['target'])

    col_nan_frac = df_all.drop('target', axis=1).isna().mean()
    keep_cols = col_nan_frac[col_nan_frac < drop_nan_thresh].index.tolist()
    df_all = df_all[keep_cols + ['target']]
    df_all = df_all.ffill().dropna()

    X = df_all.drop('target', axis=1)
    y = df_all['target']
    return X, y


# ════════════════════════════════════════════════════════════
# 5. SVM MODEL PIPELINE
# ════════════════════════════════════════════════════════════

class SVMPipeline:
    def __init__(self, forward_bars: int = 4, threshold_pct: float = 0.0):
        self.forward_bars = forward_bars
        self.threshold_pct = threshold_pct
        self.feature_cols = FEATURE_COLS
        self.model = Pipeline([
            ('scaler', StandardScaler()),
            ('svm', SVC(
                kernel="rbf",
                C=1.0,
                gamma="scale",
                class_weight='balanced',
                probability=True,
                random_state=42,
            ))
        ])
        self.is_fitted = False

    def prepare_features(self, df: pd.DataFrame) -> pd.DataFrame:
        required = {'Open', 'High', 'Low', 'Close', 'Volume'}
        missing = required - set(df.columns)
        if missing:
            raise ValueError(f"Missing required columns: {missing}")

        data = add_kalman_filtered_price(df, price_col="Close", out_col="close_filtered")
        data = add_features(data, price_col="close_filtered", use_period=True)
        return data

    def fit(self, df: pd.DataFrame, train_ratio: float = 0.7, valid_ratio: float = 0.15):
        """
        End-to-end fit on df with a 70/15/15 train/valid/test split.
        Returns self. Prints split shapes for reference.
        """
        print("Preparing features...")
        data = self.prepare_features(df)

        print("Generating target...")
        target = make_target(df, forward_bars=self.forward_bars, threshold_pct=self.threshold_pct)

        print("Preprocessing (cleaning NaNs)...")
        X_feat = data[self.feature_cols]
        X, y = preprocess(X_feat, target)

        n = len(X)
        train_end = int(n * train_ratio)
        valid_end = int(n * (train_ratio + valid_ratio))

        X_train = X.iloc[:train_end]
        y_train = y.iloc[:train_end]
        X_valid = X.iloc[train_end:valid_end]
        y_valid = y.iloc[train_end:valid_end]
        X_test  = X.iloc[valid_end:]
        y_test  = y.iloc[valid_end:]

        print(f"Train: {X_train.shape} | Valid: {X_valid.shape} | Test: {X_test.shape}")
        print(f"Fitting SVM on {len(X_train)} samples with {len(self.feature_cols)} features...")

        self.model.fit(X_train, y_train)
        self.is_fitted = True
        print("Model fitting complete.")
        return self

    def predict_proba(self, df: pd.DataFrame) -> np.ndarray:
        if not self.is_fitted:
            raise RuntimeError("Model is not fitted. Call .fit() first.")

        data = self.prepare_features(df)
        X = data[self.feature_cols].ffill().bfill()

        if X.isna().any().any():
            raise ValueError(
                "Input features contain NaNs after engineering. "
                "Ensure your input DataFrame has at least 50 rows to compute all rolling features."
            )
        return self.model.predict_proba(X)

    def predict(self, df: pd.DataFrame) -> np.ndarray:
        if not self.is_fitted:
            raise RuntimeError("Model is not fitted. Call .fit() first.")

        data = self.prepare_features(df)
        X = data[self.feature_cols].ffill().bfill()

        if X.isna().any().any():
            raise ValueError(
                "Input features contain NaNs after engineering. "
                "Ensure your input DataFrame has at least 50 rows to compute all rolling features."
            )
        return self.model.predict(X)

    def save(self, filepath: str = 'svm_model.pkl'):
        if not self.is_fitted:
            print("Warning: Saving an unfitted model.")
        with open(filepath, 'wb') as f:
            pickle.dump(self, f)
        print(f"Model successfully saved to {filepath}")

    @classmethod
    def load(cls, filepath: str = 'svm_model.pkl') -> 'SVMPipeline':
        with open(filepath, 'rb') as f:
            model = pickle.load(f)
        print(f"Model successfully loaded from {filepath}")
        return model


# ════════════════════════════════════════════════════════════
# 6. ALPHA: BUILD DATAFRAME WITH PREDICTED PROBABILITIES
# ════════════════════════════════════════════════════════════

def read_expiration_date(path: str = 'data/expiration_date.csv') -> set:
    df = pd.read_csv(path)
    df['Date'] = pd.to_datetime(df['Date'])
    return set(map(lambda x: x.date(), df['Date']))


def build_alpha(
    df: pd.DataFrame,
    model: SVMPipeline,
) -> pd.DataFrame:
    """
    Applies the full preprocessing pipeline on `df` and attaches
    the SVM up-probability as a new column `prob`.

    Parameters
    ----------
    df    : Raw OHLCV dataframe (must have Open, High, Low, Close, Volume).
    model : A fitted SVMPipeline instance.

    Returns
    -------
    Original df with an additional `prob` column aligned by index.
    """
    # 1. Feature engineering (Kalman + indicators)
    data = add_kalman_filtered_price(df, price_col="Close", out_col="close_filtered")
    data = add_features(data, price_col="close_filtered", use_period=True)

    # 2. Select feature columns and forward-fill any trailing NaNs
    X_feat = data[FEATURE_COLS].ffill().bfill()

    # 3. Predict probability of upward move (class = 1)
    proba = model.model.predict_proba(X_feat)          # shape (n, 2)
    prob_series = pd.Series(proba[:, 1], index=data.index, name='prob')

    # 4. Attach back to original df (index-aligned)
    out = df.copy()
    out['prob'] = prob_series
    return out


# ════════════════════════════════════════════════════════════
# 7. STRATEGY
# ════════════════════════════════════════════════════════════

def svm_strategy(data: pd.DataFrame, params: dict = None) -> pd.DataFrame:
    """
    Signal generation strategy using SVM predicted probabilities.

    Parameters
    ----------
    data   : DataFrame that already contains a `prob` column
             (output of build_alpha) and a `Date` column.
    params : Optional dict with keys:
               long_sig      – prob threshold to go long  (default 0.5)
               short_sig     – prob threshold to go short (default 0.5)
               max_hold_bar  – max bars to hold a position (default 5)

    Returns
    -------
    data with an added `pos` column (+1 long, -1 short, 0 flat).
    """
    if params is None:
        params = {}

    long_sig     = params.get('long_sig', 0.5)
    short_sig    = params.get('short_sig', 0.5)
    max_hold_bar = params.get('max_hold_bar', 5)
    expiration_date = read_expiration_date()

    # ── Rolling z-score (informational; stored in df) ───────────────────────
    y  = data['Close']
    ma = y.rolling(window=63, min_periods=63).mean()
    sd = y.rolling(window=63, min_periods=63).std(ddof=0)
    data = data.copy()
    data["z"]  = (y - ma) / sd
    data['sd'] = sd
    data['ma'] = ma

    # ── Position loop ────────────────────────────────────────────────────────
    pos       = 0
    prev_pos  = 0
    hold_bar  = 0
    position  = []

    for i in range(len(data)):
        prob = data['prob'].iloc[i]

        if prob > long_sig:
            pos = 1
        elif prob < short_sig:
            pos = -1
        elif hold_bar > max_hold_bar:
            pos = 0
            hold_bar = 0

        # Reset position on expiration date at 14:45
        if data['Date'].iloc[i].time() == datetime.time(14, 45):
            if data['Date'].iloc[i].date() in expiration_date:
                pos = 0

        if prev_pos == pos:
            hold_bar += 1

        prev_pos = pos
        position.append(pos)

    data['pos'] = position
    return data


# ════════════════════════════════════════════════════════════
# 8. FULL PIPELINE (end-to-end helper)
# ════════════════════════════════════════════════════════════

def run_full_pipeline(
    df: pd.DataFrame,
    model_path: str = 'svm_model.pkl',
    strategy_params: dict = None,
) -> pd.DataFrame:
    """
    Convenience function:
      1. Loads a saved SVMPipeline from disk.
      2. Runs build_alpha to attach `prob` column.
      3. Runs svm_strategy to produce `pos` column.

    Parameters
    ----------
    df             : Raw OHLCV DataFrame with a `Date` column.
    model_path     : Path to the pickled SVMPipeline.
    strategy_params: Optional strategy parameters dict.

    Returns
    -------
    DataFrame with `prob` and `pos` columns added.
    """
    model = SVMPipeline.load(model_path)
    data  = build_alpha(df, model)
    data  = svm_strategy(data, params=strategy_params)
    return data


# ════════════════════════════════════════════════════════════
# USAGE EXAMPLE
# ════════════════════════════════════════════════════════════
# Training a new model:
#
# df = pd.read_csv('data/data15mins.csv')
# pipeline = SVMPipeline(forward_bars=4, threshold_pct=0.0)
# pipeline.fit(df)
# pipeline.save('svm_model.pkl')
#
# Running inference + strategy on new data:
#
#   result = run_full_pipeline(df_new, model_path='svm_model.pkl')
#   print(result[['Date', 'Close', 'prob', 'pos']].tail(20))