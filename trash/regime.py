import numpy as np
import pandas as pd

from dataclasses import dataclass
from typing import Dict, Tuple, List, Optional

from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import TimeSeriesSplit, RandomizedSearchCV
from sklearn.metrics import balanced_accuracy_score
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import BaggingClassifier

from scipy.optimize import linear_sum_assignment

try:
    from xgboost import XGBClassifier
    _HAS_XGB = True
except Exception:
    _HAS_XGB = False

try:
    from hmmlearn.hmm import GaussianHMM
    _HAS_HMMLEARN = True
except Exception:
    _HAS_HMMLEARN = False


# ============================================================
# 1) ORACLE LABELS (bull / neutral / bear) - trading day buffer
# ============================================================

def oracle_regime_labels(
    df: pd.DataFrame,
    price_col: str = "Close",
    datetime_col: str | None = None,
    threshold: float = 0.15,           # 15%
    buffer_days: int = 7,              # ±7 trading days
    shift_forward_days: int = 1,       # label day t as (t+1) to avoid lookahead
) -> pd.DataFrame:
    out = df.copy()

    if datetime_col is not None:
        out[datetime_col] = pd.to_datetime(out[datetime_col])
        out = out.set_index(datetime_col)

    if not isinstance(out.index, pd.DatetimeIndex):
        raise ValueError("df must have DatetimeIndex or provide datetime_col.")

    out = out.sort_index()
    px = out[price_col].astype(float)

    n = len(px)
    raw = np.zeros(n, dtype=np.int8)
    last_ext_i = 0
    last_ext_p = px.iloc[0]
    mode = 0  # 0 unknown, +1 bull phase, -1 bear phase
    segments = []

    def add_segment(i0, i1, lab):
        if i1 > i0:
            segments.append((i0, i1, lab))

    for i in range(1, n):
        p = px.iloc[i]
        if not np.isfinite(p) or not np.isfinite(last_ext_p) or last_ext_p == 0:
            continue

        chg = (p / last_ext_p) - 1.0

        if mode == 0:
            if chg >= threshold:
                add_segment(last_ext_i, i, +1)
                mode = +1
                last_ext_i, last_ext_p = i, p
            elif chg <= -threshold:
                add_segment(last_ext_i, i, -1)
                mode = -1
                last_ext_i, last_ext_p = i, p
            else:
                # update candidate extreme
                if p < last_ext_p:
                    last_ext_i, last_ext_p = i, p
                elif p > last_ext_p:
                    last_ext_i, last_ext_p = i, p

        elif mode == +1:
            if p > last_ext_p:
                last_ext_i, last_ext_p = i, p  # new peak
            else:
                dd = (p / last_ext_p) - 1.0
                if dd <= -threshold:
                    add_segment(last_ext_i, i, -1)
                    mode = -1
                    last_ext_i, last_ext_p = i, p

        elif mode == -1:
            if p < last_ext_p:
                last_ext_i, last_ext_p = i, p  # new trough
            else:
                ru = (p / last_ext_p) - 1.0
                if ru >= threshold:
                    add_segment(last_ext_i, i, +1)
                    mode = +1
                    last_ext_i, last_ext_p = i, p

    for i0, i1, lab in segments:
        raw[i0:i1] = lab

    raw_series = pd.Series(raw, index=out.index)
    raw_series = raw_series.replace(0, np.nan).ffill().bfill().fillna(0).astype(np.int8)

    # daily regime and shift dates
    dates = out.index.normalize()
    daily = raw_series.groupby(dates).last()
    daily_prev = daily.shift(1)
    shift_mask = (daily != daily_prev) & daily.notna() & daily_prev.notna()
    shift_dates = daily.index[shift_mask].tolist()

    # apply neutral buffer
    daily_with_neutral = daily.copy()
    if buffer_days > 0 and len(shift_dates) > 0:
        all_days = daily.index
        pos = {d: i for i, d in enumerate(all_days)}
        neutral_days = set()
        for d in shift_dates:
            if d not in pos:
                continue
            i = pos[d]
            lo = max(0, i - buffer_days)
            hi = min(len(all_days) - 1, i + buffer_days)
            neutral_days.update(all_days[lo:hi + 1])
        daily_with_neutral.loc[list(neutral_days)] = 0

    # map daily to intraday (raw oracle)
    raw_intraday = pd.Series(dates.map(daily_with_neutral).astype(np.int8), index=out.index)
    out["regime_oracle_raw"] = raw_intraday.values

    # shift forward by trading days (avoid lookahead)
    shifted_daily = daily_with_neutral.shift(-shift_forward_days)
    shifted_intraday = pd.Series(dates.map(shifted_daily), index=out.index)
    shifted_intraday = shifted_intraday.ffill().fillna(0).astype(np.int8)

    out["regime_oracle"] = shifted_intraday.values
    out["regime_oracle_str"] = out["regime_oracle"].map(lambda x: "bull" if x == 1 else ("bear" if x == -1 else "neutral"))
    return out


# ============================================================
# 2) FEATURES from OHLCV (no external data)
# ============================================================

def _ema(s: pd.Series, span: int) -> pd.Series:
    return s.ewm(span=span, adjust=False).mean()

def _rsi(close: pd.Series, period: int = 14) -> pd.Series:
    delta = close.diff()
    gain = delta.clip(lower=0)
    loss = (-delta).clip(lower=0)
    avg_gain = gain.ewm(alpha=1/period, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1/period, adjust=False).mean()
    rs = avg_gain / (avg_loss + 1e-12)
    return 100 - (100 / (1 + rs))

def _atr(df: pd.DataFrame, period: int = 14) -> pd.Series:
    high = df["High"].astype(float)
    low = df["Low"].astype(float)
    close = df["Close"].astype(float)
    prev_close = close.shift(1)
    tr = pd.concat([
        (high - low).abs(),
        (high - prev_close).abs(),
        (low - prev_close).abs()
    ], axis=1).max(axis=1)
    return tr.ewm(alpha=1/period, adjust=False).mean()

def add_ohlcv_features(
    df: pd.DataFrame,
    price_col: str = "Close",
) -> pd.DataFrame:
    out = df.copy()
    close = out[price_col].astype(float)

    # returns / log returns
    out["ret_1"] = close.pct_change()
    out["logret_1"] = np.log(close.replace(0, np.nan)).diff()

    # volatility proxies (rolling)
    out["vol_20"] = out["logret_1"].rolling(20).std()
    out["vol_60"] = out["logret_1"].rolling(60).std()

    # range features
    out["hl_range"] = (out["High"].astype(float) - out["Low"].astype(float)) / (close.abs() + 1e-12)
    out["candle_body"] = (close - close.shift(1)) / (close.shift(1).abs() + 1e-12)

    # ATR
    out["atr_14"] = _atr(out, 14)
    out["atrp_14"] = out["atr_14"] / (close.abs() + 1e-12)

    # EMA / MACD
    out["ema_14"] = _ema(close, 14)
    out["ema_50"] = _ema(close, 50)
    out["ema_slope_14"] = out["ema_14"].diff(5)  # 5 bars slope proxy
    out["ema_cross_14_50"] = np.sign(out["ema_14"] - out["ema_50"])

    ema12 = _ema(close, 12)
    ema26 = _ema(close, 26)
    out["macd"] = ema12 - ema26
    out["macd_signal"] = _ema(out["macd"], 9)
    out["macd_hist"] = out["macd"] - out["macd_signal"]

    # RSI
    out["rsi_14"] = _rsi(close, 14)

    # volume features
    vol = out["Volume"].astype(float)
    out["vol_z_60"] = (vol - vol.rolling(60).mean()) / (vol.rolling(60).std() + 1e-12)
    out["obv"] = (np.sign(close.diff()).fillna(0) * vol).cumsum()

    # clean
    out.replace([np.inf, -np.inf], np.nan, inplace=True)
    return out


# ============================================================
# 3) HMM 3-state Gaussian + Hungarian alignment to oracle
# ============================================================

def hungarian_align_states(
    hmm_states: np.ndarray,           # e.g., {0,1,2}
    oracle_labels: np.ndarray,        # {-1,0,+1}
    n_states: int = 3,
    label_set: Tuple[int, int, int] = (-1, 0, 1),
) -> Tuple[np.ndarray, Dict[int, int]]:
    """
    Build confusion counts C[j, ell] and find permutation maximizing overlap.
    Returns aligned labels in {-1,0,1} and mapping {state -> label}.
    """
    # cost = -counts (maximize counts)
    C = np.zeros((n_states, len(label_set)), dtype=np.int64)
    for j in range(n_states):
        for k, ell in enumerate(label_set):
            C[j, k] = np.sum((hmm_states == j) & (oracle_labels == ell))

    cost = -C
    row_ind, col_ind = linear_sum_assignment(cost)
    state_to_label = {int(r): int(label_set[c]) for r, c in zip(row_ind, col_ind)}

    aligned = np.array([state_to_label[int(s)] for s in hmm_states], dtype=np.int8)
    return aligned, state_to_label

def fit_predict_hmm_regimes(
    X: pd.DataFrame,
    oracle: pd.Series,               # aligned to X index, values in {-1,0,1}
    n_states: int = 3,
    n_iter: int = 200,
    random_state: int = 42,
) -> Tuple[pd.Series, Dict[int, int], GaussianHMM]:
    """
    Fit 3-state Gaussian HMM on X, decode states with Viterbi, align to oracle via Hungarian.
    """
    if not _HAS_HMMLEARN:
        raise ImportError("hmmlearn is required: pip install hmmlearn")

    Xv = X.values.astype(float)
    model = GaussianHMM(
        n_components=n_states,
        covariance_type="full",
        n_iter=n_iter,
        random_state=random_state,
        verbose=False,
    )
    model.fit(Xv)
    states = model.predict(Xv)  # Viterbi decode
    aligned, mapping = hungarian_align_states(states, oracle.values.astype(int), n_states=n_states)
    return pd.Series(aligned, index=X.index, name="hmm_regime"), mapping, model


# ============================================================
# 4) Walk-forward training for XGB / Bagging + Voting with HMM
# ============================================================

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
    """
    Aggressive: if any model says bull/bear and not directly contradicted, follow it.
    Rules:
      - if y1==y2 -> that
      - if one is neutral -> take the other
      - if one bull and other bear -> neutral (conflict)
    """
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
    """
    Conservative: default neutral unless clear agreement on direction.
      - if both bull -> bull
      - if both bear -> bear
      - else -> neutral
    """
    out = np.zeros_like(y1)
    out[(y1 == 1) & (y2 == 1)] = 1
    out[(y1 == -1) & (y2 == -1)] = -1
    return out

def _make_xgb_pipeline(random_state: int = 42) -> Pipeline:
    if not _HAS_XGB:
        raise ImportError("xgboost not installed. pip install xgboost")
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
        n_estimators=200,
        random_state=random_state,
        n_jobs=-1,
        bootstrap=True,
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
    """
    df_5m: 5-min OHLCV
    folds: list of (train_start, train_end, test_start, test_end) timestamps.
           If None: will auto-create 2 folds by splitting by time (60/40 then expand).
    Returns:
      - df with columns: oracle, hmm, xgb_pred, bag_pred, votes...
      - per-fold metrics
    """

    # --- index ---
    df = df_5m.copy()
    if datetime_col is not None:
        df[datetime_col] = pd.to_datetime(df[datetime_col])
        df = df.set_index(datetime_col)
    if not isinstance(df.index, pd.DatetimeIndex):
        raise ValueError("Need DatetimeIndex or provide datetime_col.")
    df = df.sort_index()

    # --- oracle ---
    df = oracle_regime_labels(
        df,
        price_col=price_col,
        threshold=oracle_threshold,
        buffer_days=oracle_buffer_days,
        shift_forward_days=oracle_shift_forward_days,
    )

    # --- features ---
    df = add_ohlcv_features(df, price_col=price_col)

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

    # drop rows with NaNs in features or oracle
    work = df.dropna(subset=feature_cols + ["regime_oracle"]).copy()

    # class encoding for sklearn/xgb: map {-1,0,1} -> {0,1,2}
    def enc(y):
        return y.map({-1: 0, 0: 1, 1: 2}).astype(int)

    def dec(y_int):
        inv = {0: -1, 1: 0, 2: 1}
        return np.array([inv[int(v)] for v in y_int], dtype=np.int8)

    # --- default folds ---
    if folds is None:
        # auto 2-fold: 60% train -> 20% test, then 80% train -> 20% test
        idx = work.index
        n = len(idx)
        cut1 = int(n * 0.60)
        cut2 = int(n * 0.80)
        folds = [
            (idx[0], idx[cut1-1], idx[cut1], idx[cut2-1]),
            (idx[0], idx[cut2-1], idx[cut2], idx[-1]),
        ]

    # output columns
    for c in ["hmm_regime", "xgb_regime", "bag_regime",
              "vote_aggr_xgb_hmm", "vote_cons_xgb_hmm",
              "vote_aggr_bag_hmm", "vote_cons_bag_hmm"]:
        work[c] = np.nan

    fold_results: List[FoldResult] = []

    # hyperparam spaces
    # - keep modest because time-series CV is expensive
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

        # ---- HMM (fit on TRAIN, predict on TEST) ----
        # Important: fit scaler on train then apply to both (to avoid leakage)
        scaler = StandardScaler()
        X_tr_s = scaler.fit_transform(X_tr.values.astype(float))
        X_te_s = scaler.transform(X_te.values.astype(float))

        if not _HAS_HMMLEARN:
            raise ImportError("hmmlearn is required for HMM part: pip install hmmlearn")

        hmm = GaussianHMM(
            n_components=3,
            covariance_type="full",
            n_iter=200,
            random_state=random_state,
        )
        hmm.fit(X_tr_s)
        # decode on test
        test_states = hmm.predict(X_te_s)

        # align states -> labels using TRAIN oracle (as described)
        # Build mapping from state->label by majority vote in TRAIN (or Hungarian vs train oracle).
        # Here: Hungarian alignment vs train oracle (closest to your text, confusion-based).
        train_states = hmm.predict(X_tr_s)
        aligned_train, mapping = hungarian_align_states(train_states, train["regime_oracle"].values.astype(int), n_states=3)
        aligned_test = np.array([mapping[int(s)] for s in test_states], dtype=np.int8)

        test["hmm_regime"] = aligned_test

        bac_hmm = balanced_accuracy_score(y_te_dec, aligned_test)

        # ---- Bagging ----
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
        bag_search.fit(X_tr, y_tr)
        bag_pred_int = bag_search.predict(X_te)
        bag_pred = dec(bag_pred_int)
        test["bag_regime"] = bag_pred
        bac_bag = balanced_accuracy_score(y_te_dec, bag_pred)

        # ---- XGBoost (optional) ----
        bac_xgb = None
        xgb_pred = None
        if _HAS_XGB:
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
            xgb_search.fit(X_tr, y_tr)
            xgb_pred_int = xgb_search.predict(X_te)
            xgb_pred = dec(xgb_pred_int)
            test["xgb_regime"] = xgb_pred
            bac_xgb = balanced_accuracy_score(y_te_dec, xgb_pred)

        # ---- Voting: (tree model + HMM) ----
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


# ============================================================
# Example
# ============================================================
# df has columns: High, Low, Close, Volume and DatetimeIndex of 5-min bars
#
# labeled_df, metrics = walk_forward_regime_system(
#     df,
#     price_col="Close",
#     oracle_threshold=0.15,
#     oracle_buffer_days=7,
#     oracle_shift_forward_days=1,
#     randomized_iter=20,   # speed vs search quality
# )
#
# print(metrics)
# labeled_df[["Close","regime_oracle","hmm_regime","bag_regime","vote_aggr_bag_hmm","vote_cons_bag_hmm"]].tail()


def _cross_up(x_prev, x_now, level: float) -> bool:
    return (x_prev <= level) and (x_now > level)

def _cross_down(x_prev, x_now, level: float) -> bool:
    return (x_prev >= level) and (x_now < level)

def regime_strategy_2(data: pd.DataFrame, params=None):
    if params is None:
        params = {}

    expiration_date = read_expiration_date()
    df = data.copy()
    n = len(df)

    price_col = params.get("price_col", "Close")
    threshold = float(params.get("threshold", 0.01))  # stop threshold theo entry_price

    # -----------------------
    # Use EXISTING columns
    # -----------------------
    fisher_col = params.get("fisher_col", "fisher_14")
    mfi_col = params.get("mfi_col", "mfi_14")  # hoặc "MFI" nếu bạn muốn
    ema_slope_col = params.get("ema_slope_col", "ema_slope_14")  # bạn đã có sẵn
    ema_cross_col = params.get("ema_cross_col", "ema_cross_14_50") # bạn đã có sẵn
    atr_col = params.get("atr_col", "atr_14")  # có sẵn

    # -----------------------
    # Trend-mode gating (proxy cho ADX bằng điều kiện slope + volatility)
    # Nếu bạn có ADX sẵn thì thay trend_mode bằng (adx > adx_th) là xong.
    # -----------------------
    slope_th = float(params.get("slope_th", 0.10))     # ngưỡng slope_norm
    vol_z_th = float(params.get("vol_z_th", -0.2))     # tránh ATR/vol quá thấp trong range
    vol_z_col = params.get("vol_z_col", "vol_z_60")    # có sẵn

    # Normalize slope by ATR để ổn định scale
    slope_norm = df[ema_slope_col].astype(float) / (df[atr_col].astype(float) + 1e-12)
    df["slope_norm"] = slope_norm

    trend_mode = (slope_norm.abs() > slope_th) & (df[vol_z_col].astype(float) > vol_z_th)
    # hướng trend: ưu tiên dùng ema_cross_14_50 làm “direction”
    # giả định ema_cross_14_50 ∈ {-1,0,1} hoặc bool (1=bull, -1=bear)
    cross_dir = df[ema_cross_col]
    trend_up = trend_mode & (cross_dir > 0)
    trend_dn = trend_mode & (cross_dir < 0)

    df["trend_mode"] = trend_mode
    df["trend_up"] = trend_up
    df["trend_dn"] = trend_dn

    # -----------------------
    # Fisher trend-follow rules
    # -----------------------
    entry_level = float(params.get("fisher_entry_level", 0.5))  # 0.0 = nhiều lệnh; 0.5/1.0 sạch hơn
    exit_level  = float(params.get("fisher_exit_level", 0.0))   # 0.0 hoặc 0.2

    confirm_bars = int(params.get("confirm_bars", 2))
    cooldown_bars = int(params.get("cooldown_bars", 10))
    time_stop = int(params.get("time_stop", 0))  # 0 = tắt; ví dụ 60

    # MFI gating (tuỳ chọn)
    use_mfi_gate = bool(params.get("use_mfi_gate", True))
    t2 = float(params.get("t2", 20.0))  # short gate
    t3 = float(params.get("t3", 80.0))  # long gate

    # Regime alignment (tuỳ chọn)
    use_regime_align = bool(params.get("use_regime_align", False))

    # -----------------------
    # Trading loop
    # -----------------------
    pos = 0
    entry_price = np.nan
    entry_i = -1
    cooldown = 0
    long_ok_cnt = 0
    short_ok_cnt = 0
    position = []

    fisher = df[fisher_col].astype(float).values
    price = df[price_col].astype(float).values
    mfi = df[mfi_col].astype(float).values if mfi_col in df.columns else np.full(n, np.nan)

    regime = df["regime_pred"].values if "regime_pred" in df.columns else np.zeros(n)

    for i in range(n):
        if cooldown > 0:
            cooldown -= 1

        price_i = price[i]
        fisher_i = fisher[i]
        fisher_prev = fisher[i-1] if i > 0 else np.nan

        trend_mode_i = bool(df["trend_mode"].iloc[i]) if pd.notna(df["trend_mode"].iloc[i]) else False
        trend_up_i = bool(df["trend_up"].iloc[i]) if pd.notna(df["trend_up"].iloc[i]) else False
        trend_dn_i = bool(df["trend_dn"].iloc[i]) if pd.notna(df["trend_dn"].iloc[i]) else False

        if use_regime_align:
            r = int(regime[i]) if not pd.isna(regime[i]) else 0
            trend_up_i = trend_up_i and (r == 1)
            trend_dn_i = trend_dn_i and (r == -1)

        # gates
        long_gate = True
        short_gate = True
        if use_mfi_gate and not np.isnan(mfi[i]):
            long_gate = (mfi[i] > t3)
            short_gate = (mfi[i] < t2)

        # crosses
        cross_long = False
        cross_short = False
        exit_long_sig = False
        exit_short_sig = False
        if i > 0 and (not np.isnan(fisher_prev)) and (not np.isnan(fisher_i)):
            cross_long = _cross_up(fisher_prev, fisher_i, entry_level)
            cross_short = _cross_down(fisher_prev, fisher_i, -entry_level)
            exit_long_sig = _cross_down(fisher_prev, fisher_i, exit_level)
            exit_short_sig = _cross_up(fisher_prev, fisher_i, -exit_level)

        if pos == 0:
            if cooldown == 0 and trend_up_i and long_gate and cross_long:
                long_ok_cnt += 1
            else:
                long_ok_cnt = 0

            if cooldown == 0 and trend_dn_i and short_gate and cross_short:
                short_ok_cnt += 1
            else:
                short_ok_cnt = 0

            if long_ok_cnt >= confirm_bars:
                pos = 1
                entry_price = price_i
                entry_i = i
                long_ok_cnt = 0
                short_ok_cnt = 0

            elif short_ok_cnt >= confirm_bars:
                pos = -1
                entry_price = price_i
                entry_i = i
                long_ok_cnt = 0
                short_ok_cnt = 0

        elif pos == 1:
            stop_hit = (price_i < entry_price * (1 - threshold))
            time_stop_hit = (time_stop > 0 and entry_i >= 0 and (i - entry_i) >= time_stop)

            # Thoát khi trend_mode OFF hoặc fisher suy yếu hoặc stop hoặc time_stop
            if (not trend_mode_i) or exit_long_sig or stop_hit or time_stop_hit:
                pos = 0
                cooldown = cooldown_bars

        elif pos == -1:
            stop_hit = (price_i > entry_price * (1 + threshold))
            time_stop_hit = (time_stop > 0 and entry_i >= 0 and (i - entry_i) >= time_stop)

            if (not trend_mode_i) or exit_short_sig or stop_hit or time_stop_hit:
                pos = 0
                cooldown = cooldown_bars

        # Expiration close (giữ nguyên)
        if df["Date"].iloc[i].time() == datetime.time(14, 45):
            if pos != 0 and (df["Date"].iloc[i].date() in expiration_date):
                pos = 0
                cooldown = cooldown_bars

        position.append(pos)

    df["pos"] = position
    return df