"""
train_pipeline.py
-----------------
Self-contained training pipeline for the HMM + XGBoost voting regime classifier.

External dependencies (besides standard ML stack):
    technical.py  →  _rsi, _atr, _mfi, _fisher
"""

import json
import pickle
import warnings
from dataclasses import asdict, dataclass, field
from typing import Dict, List, Optional, Tuple, Union, Any

import numpy as np
import pandas as pd
from hmmlearn.hmm import GaussianHMM
from scipy.optimize import linear_sum_assignment
from sklearn.metrics import balanced_accuracy_score
from sklearn.preprocessing import StandardScaler
import xgboost as xgb

from technical import _atr, _fisher, _mfi, _rsi   # project-local module


# ===========================================================================
# 1.  Kalman Filter  (minimal — filter pass only; used for price smoothing)
# ===========================================================================

class KalmanFilter:
    """
    Linear Gaussian State-Space Model — forward filter only.

    State:        x_t = Φ x_{t-1} + w_t,   w_t ~ N(0, Q)
    Observation:  y_t = A x_t   + v_t,      v_t ~ N(0, R)
    """

    def __init__(
        self,
        state_dim: int = 1,
        obs_dim:   int = 1,
        Phi:    Optional[np.ndarray] = None,
        A:      Optional[np.ndarray] = None,
        Q:      Optional[np.ndarray] = None,
        R:      Optional[np.ndarray] = None,
        mu0:    Optional[np.ndarray] = None,
        Sigma0: Optional[np.ndarray] = None,
    ) -> None:
        self.state_dim = state_dim
        self.obs_dim   = obs_dim
        self.Phi    = Phi    if Phi    is not None else np.eye(state_dim)
        self.A      = A      if A      is not None else np.ones((obs_dim, state_dim))
        self.Q      = Q      if Q      is not None else 0.01 * np.eye(state_dim)
        self.R      = R      if R      is not None else 0.10 * np.eye(obs_dim)
        self.mu0    = mu0    if mu0    is not None else np.zeros((state_dim, 1))
        self.Sigma0 = Sigma0 if Sigma0 is not None else np.eye(state_dim)
        self._validate()

    # ------------------------------------------------------------------ helpers
    def _validate(self) -> None:
        p, q = self.state_dim, self.obs_dim
        assert self.Phi.shape    == (p, p), f"Phi must be ({p},{p})"
        assert self.A.shape      == (q, p), f"A must be ({q},{p})"
        assert self.Q.shape      == (p, p), f"Q must be ({p},{p})"
        assert self.R.shape      == (q, q), f"R must be ({q},{q})"
        assert self.mu0.shape    == (p, 1), f"mu0 must be ({p},1)"
        assert self.Sigma0.shape == (p, p), f"Sigma0 must be ({p},{p})"

    # ------------------------------------------------------------------ filter
    def filter(self, Y: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """
        Kalman forward pass.

        Returns
        -------
        filtered_states : ndarray (n, p)
        filtered_covs   : ndarray (n, p, p)
        """
        if Y.ndim == 1:
            Y = Y.reshape(-1, 1)

        n, p = len(Y), self.state_dim
        x_filt = np.zeros((n, p, 1))
        P_filt = np.zeros((n, p, p))

        for t in range(n):
            y_t = Y[t].reshape(-1, 1)

            # --- prediction ---
            if t == 0:
                x_pred = self.Phi @ self.mu0
                P_pred = self.Phi @ self.Sigma0 @ self.Phi.T + self.Q
            else:
                x_pred = self.Phi @ x_filt[t - 1]
                P_pred = self.Phi @ P_filt[t - 1] @ self.Phi.T + self.Q

            # --- update ---
            S = self.A @ P_pred @ self.A.T + self.R
            try:
                K = P_pred @ self.A.T @ np.linalg.inv(S)
            except np.linalg.LinAlgError:
                K = P_pred @ self.A.T @ np.linalg.pinv(S)

            x_filt[t] = x_pred + K @ (y_t - self.A @ x_pred)
            P_raw      = (np.eye(p) - K @ self.A) @ P_pred
            P_filt[t]  = (P_raw + P_raw.T) / 2            # enforce symmetry

        return x_filt.squeeze(-1), P_filt


# ===========================================================================
# 2.  VotingModel — configuration dataclasses
# ===========================================================================

@dataclass
class HMMConfig:
    n_states:        int = 3
    covariance_type: str = "full"
    n_iter:          int = 200
    random_state:    int = 42


@dataclass
class XGBConfig:
    n_estimators:  int   = 200
    max_depth:     int   = 3
    learning_rate: float = 0.05
    random_state:  int   = 42
    objective:     str   = "multi:softprob"
    eval_metric:   str   = "mlogloss"
    tree_method:   str   = "hist"
    verbosity:     int   = 0

    def to_xgb_params(self, n_classes: int) -> dict:
        return {
            "n_estimators":  self.n_estimators,
            "max_depth":     self.max_depth,
            "learning_rate": self.learning_rate,
            "random_state":  self.random_state,
            "objective":     self.objective,
            "eval_metric":   self.eval_metric,
            "tree_method":   self.tree_method,
            "verbosity":     self.verbosity,
            "num_class":     n_classes,
        }


@dataclass
class VotingModelConfig:
    hmm:             HMMConfig = field(default_factory=HMMConfig)
    xgb:             XGBConfig = field(default_factory=XGBConfig)
    voting_strategy: str       = "conservative"   # "aggressive" | "conservative"
    n_states:        int       = 3                 # 2 or 3

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> "VotingModelConfig":
        return cls(
            hmm=HMMConfig(**d.get("hmm", {})),
            xgb=XGBConfig(**d.get("xgb", {})),
            voting_strategy=d.get("voting_strategy", "conservative"),
            n_states=d.get("n_states", 3),
        )


# ===========================================================================
# 3.  VotingModel — private voting helpers
# ===========================================================================

def _hungarian_align(
    hmm_states:    np.ndarray,
    oracle_labels: np.ndarray,
    n_states:      int = 3,
) -> Tuple[np.ndarray, Dict[int, int]]:
    """Map HMM state indices → regime labels via the Hungarian algorithm."""
    label_set = (-1, 0, 1) if n_states == 3 else (-1, 1)
    C = np.zeros((n_states, len(label_set)), dtype=np.int64)
    for j in range(n_states):
        for k, lab in enumerate(label_set):
            C[j, k] = np.sum((hmm_states == j) & (oracle_labels == lab))
    row_ind, col_ind = linear_sum_assignment(-C)
    state_to_label = {int(r): int(label_set[c]) for r, c in zip(row_ind, col_ind)}
    aligned = np.array([state_to_label[int(s)] for s in hmm_states], dtype=np.int8)
    return aligned, state_to_label


def _vote_aggressive(y1: np.ndarray, y2: np.ndarray) -> np.ndarray:
    """Non-neutral beats neutral; conflicting non-neutrals → neutral."""
    out = np.zeros_like(y1)
    for i, (a, b) in enumerate(zip(y1, y2)):
        if   a == b:  out[i] = a
        elif a == 0:  out[i] = b
        elif b == 0:  out[i] = a
        # else both non-neutral and opposite → stays 0
    return out


def _vote_conservative(y1: np.ndarray, y2: np.ndarray) -> np.ndarray:
    """Signal only when both models agree; everything else → neutral."""
    out = np.zeros_like(y1)
    out[(y1 ==  1) & (y2 ==  1)] =  1
    out[(y1 == -1) & (y2 == -1)] = -1
    return out


# ===========================================================================
# 4.  VotingModel
# ===========================================================================

class VotingModel:
    """
    Ensemble regime classifier: HMM + XGBoost with configurable voting.

    Labels are in {-1, 0, 1} (bear / neutral / bull).
    When ``n_states=2`` the effective labels are {-1, 1}.
    """

    # ------------------------------------------------------------------ init
    def __init__(
        self,
        config: Optional[VotingModelConfig] = None,
        *,
        n_states:             int   = 3,
        voting_strategy:      str   = "conservative",
        hmm_n_iter:           int   = 200,
        hmm_covariance_type:  str   = "full",
        n_estimators:         int   = 200,
        max_depth:            int   = 3,
        learning_rate:        float = 0.05,
        random_state:         int   = 42,
        **xgb_extra,
    ) -> None:
        if config is not None:
            self.config = config
        else:
            self.config = VotingModelConfig(
                hmm=HMMConfig(
                    n_states=n_states,
                    covariance_type=hmm_covariance_type,
                    n_iter=hmm_n_iter,
                    random_state=random_state,
                ),
                xgb=XGBConfig(
                    n_estimators=n_estimators,
                    max_depth=max_depth,
                    learning_rate=learning_rate,
                    random_state=random_state,
                ),
                voting_strategy=voting_strategy,
                n_states=n_states,
            )
        self._xgb_extra = xgb_extra

        # Populated after .fit()
        self._scaler:             Optional[StandardScaler]    = None
        self._hmm:                Optional[GaussianHMM]       = None
        self._xgb_model:          Optional[xgb.XGBClassifier] = None
        self._hmm_state_to_label: Optional[Dict[int, int]]    = None
        self._xgb_label_map:      Optional[Dict[int, int]]    = None
        self._xgb_reverse_map:    Optional[Dict[int, int]]    = None
        self._is_fitted:          bool                        = False
        self._n_train_samples:    int                         = 0
        self._feature_names:      Optional[List[str]]         = None

    # ---------------------------------------------------------------- props
    @property
    def is_fitted(self) -> bool:
        return self._is_fitted

    @property
    def voting_strategy(self) -> str:
        return self.config.voting_strategy

    @voting_strategy.setter
    def voting_strategy(self, value: str) -> None:
        if value not in ("aggressive", "conservative"):
            raise ValueError("voting_strategy must be 'aggressive' or 'conservative'")
        self.config.voting_strategy = value

    # ------------------------------------------------------------------ fit
    def fit(
        self,
        X: Union[pd.DataFrame, np.ndarray],
        y: Union[pd.Series,    np.ndarray],
        verbose: bool = True,
    ) -> "VotingModel":
        """Fit HMM and XGBoost on labelled training data."""
        X_arr, y_arr, feature_names = self._validate_input(X, y)
        self._feature_names   = feature_names
        self._n_train_samples = len(y_arr)

        cfg, n_states = self.config, self.config.n_states

        # --- scaler ---
        self._scaler  = StandardScaler()
        X_scaled      = self._scaler.fit_transform(X_arr)

        # --- HMM ---
        if verbose: print("[VotingModel] Fitting HMM …")
        self._hmm = GaussianHMM(
            n_components=n_states,
            covariance_type=cfg.hmm.covariance_type,
            n_iter=cfg.hmm.n_iter,
            random_state=cfg.hmm.random_state,
            verbose=False,
        )
        self._hmm.fit(X_scaled)
        _, self._hmm_state_to_label = _hungarian_align(
            self._hmm.predict(X_scaled), y_arr.astype(int), n_states=n_states
        )

        # --- XGBoost ---
        if verbose: print("[VotingModel] Fitting XGBoost …")
        unique_labels          = np.unique(y_arr)
        self._xgb_label_map    = {int(lab): idx for idx, lab in enumerate(sorted(unique_labels))}
        self._xgb_reverse_map  = {idx: lab for lab, idx in self._xgb_label_map.items()}

        xgb_params = cfg.xgb.to_xgb_params(n_classes=len(unique_labels))
        xgb_params.update(self._xgb_extra)
        self._xgb_model = xgb.XGBClassifier(**xgb_params)
        y_mapped        = np.array([self._xgb_label_map[int(v)] for v in y_arr])
        self._xgb_model.fit(X_scaled, y_mapped, verbose=False)

        self._is_fitted = True
        if verbose: print("[VotingModel] Fit complete.")
        return self

    # --------------------------------------------------------------- predict
    def predict(self, X: Union[pd.DataFrame, np.ndarray]) -> np.ndarray:
        """Predict regime in {-1, 0, 1} for new samples."""
        self._check_fitted()
        X_s = self._transform(X)
        return self._apply_voting(self._predict_hmm(X_s), self._predict_xgb(X_s))

    def predict_detail(self, X: Union[pd.DataFrame, np.ndarray]) -> Dict[str, np.ndarray]:
        """Return per-model predictions, ensemble decision, probabilities, and agreement mask."""
        self._check_fitted()
        X_s      = self._transform(X)
        hmm_pred = self._predict_hmm(X_s)
        xgb_pred = self._predict_xgb(X_s)
        return {
            "hmm":       hmm_pred,
            "xgb":       xgb_pred,
            "ensemble":  self._apply_voting(hmm_pred, xgb_pred),
            "hmm_proba": self._hmm.predict_proba(X_s),
            "xgb_proba": self._xgb_model.predict_proba(X_s),
            "agreement": hmm_pred == xgb_pred,
        }

    # ------------------------------------------------------------ evaluate
    def evaluate(
        self,
        X: Union[pd.DataFrame, np.ndarray],
        y: Union[pd.Series,    np.ndarray],
        verbose: bool = True,
    ) -> Dict[str, Any]:
        """Balanced-accuracy report for all three predictors."""
        self._check_fitted()
        _, y_arr, _ = self._validate_input(X, y)
        detail      = self.predict_detail(X)

        hmm_bac = balanced_accuracy_score(y_arr, detail["hmm"])
        xgb_bac = balanced_accuracy_score(y_arr, detail["xgb"])
        ens_bac = balanced_accuracy_score(y_arr, detail["ensemble"])
        agr     = float(detail["agreement"].mean())

        if verbose:
            sep = "=" * 55
            print(sep)
            print(f"  HMM  balanced accuracy : {hmm_bac:.4f}")
            print(f"  XGB  balanced accuracy : {xgb_bac:.4f}")
            print(f"  ENS  balanced accuracy : {ens_bac:.4f}")
            print(f"  Model agreement        : {agr:.2%}")
            print(sep)

        return {
            "ensemble_bac": ens_bac,
            "hmm_bac":      hmm_bac,
            "xgb_bac":      xgb_bac,
            "agreement":    agr,
            "detail":       detail,
        }

    # --------------------------------------------------------- save / load
    def save(self, path: str) -> None:
        """Persist the full model (config + fitted artefacts) to a pickle file."""
        payload = {
            "config":             self.config.to_dict(),
            "xgb_extra":          self._xgb_extra,
            "scaler":             self._scaler,
            "hmm":                self._hmm,
            "xgb_model":          self._xgb_model,
            "hmm_state_to_label": self._hmm_state_to_label,
            "xgb_label_map":      self._xgb_label_map,
            "xgb_reverse_map":    self._xgb_reverse_map,
            "is_fitted":          self._is_fitted,
            "n_train_samples":    self._n_train_samples,
            "feature_names":      self._feature_names,
        }
        with open(path, "wb") as fh:
            pickle.dump(payload, fh, protocol=pickle.HIGHEST_PROTOCOL)

    @classmethod
    def load(cls, path: str) -> "VotingModel":
        """Load a VotingModel that was previously saved with :meth:`save`."""
        with open(path, "rb") as fh:
            state = pickle.load(fh)
        config = VotingModelConfig.from_dict(state["config"])
        obj = cls(config=config, **state.get("xgb_extra", {}))
        obj._scaler             = state["scaler"]
        obj._hmm                = state["hmm"]
        obj._xgb_model          = state["xgb_model"]
        obj._hmm_state_to_label = state["hmm_state_to_label"]
        obj._xgb_label_map      = state["xgb_label_map"]
        obj._xgb_reverse_map    = state["xgb_reverse_map"]
        obj._is_fitted          = state["is_fitted"]
        obj._n_train_samples    = state["n_train_samples"]
        obj._feature_names      = state.get("feature_names")
        return obj

    def save_config(self, path: str) -> None:
        """Serialize hyper-parameters only (human-readable JSON)."""
        with open(path, "w") as fh:
            json.dump(self.config.to_dict(), fh, indent=2)

    @classmethod
    def from_config(cls, path: str, **overrides) -> "VotingModel":
        """Create an *unfitted* model from a JSON config file."""
        with open(path, "r") as fh:
            d = json.load(fh)
        d.update(overrides)
        return cls(config=VotingModelConfig.from_dict(d))

    # --------------------------------------------------------------- repr
    def summary(self) -> str:
        lines = [
            "VotingModel",
            f"  voting_strategy : {self.config.voting_strategy}",
            f"  n_states        : {self.config.n_states}",
            f"  fitted          : {self._is_fitted}",
        ]
        if self._is_fitted:
            lines += [
                f"  n_train_samples : {self._n_train_samples}",
                f"  features        : {self._feature_names}",
            ]
        lines += [
            f"  HMM config      : n_iter={self.config.hmm.n_iter}, "
            f"cov={self.config.hmm.covariance_type}",
            f"  XGB config      : n_est={self.config.xgb.n_estimators}, "
            f"depth={self.config.xgb.max_depth}, "
            f"lr={self.config.xgb.learning_rate}",
        ]
        return "\n".join(lines)

    def __repr__(self) -> str:
        return (
            f"VotingModel(strategy={self.config.voting_strategy!r}, "
            f"n_states={self.config.n_states}, fitted={self._is_fitted})"
        )

    # ======================================================= private helpers
    def _validate_input(self, X, y=None):
        feature_names = list(X.columns) if isinstance(X, pd.DataFrame) else None
        X_arr = np.asarray(X, dtype=float)
        if np.any(np.isnan(X_arr)):
            raise ValueError("X contains NaN values — clean your data before fitting.")
        y_arr = np.asarray(y, dtype=int).ravel() if y is not None else None
        return X_arr, y_arr, feature_names

    def _check_fitted(self) -> None:
        if not self._is_fitted:
            raise RuntimeError("VotingModel is not fitted. Call .fit() first.")

    def _transform(self, X) -> np.ndarray:
        return self._scaler.transform(np.asarray(X, dtype=float))

    def _predict_hmm(self, X_scaled: np.ndarray) -> np.ndarray:
        raw = self._hmm.predict(X_scaled)
        return np.array([self._hmm_state_to_label[int(s)] for s in raw], dtype=np.int8)

    def _predict_xgb(self, X_scaled: np.ndarray) -> np.ndarray:
        raw    = np.asarray(self._xgb_model.predict(X_scaled))
        mapped = np.argmax(raw, axis=1) if raw.ndim > 1 else raw.ravel()
        return np.array([self._xgb_reverse_map[int(p)] for p in mapped], dtype=np.int8)

    def _apply_voting(self, hmm_pred: np.ndarray, xgb_pred: np.ndarray) -> np.ndarray:
        s = self.config.voting_strategy.lower()
        if   s == "aggressive":  return _vote_aggressive(hmm_pred, xgb_pred)
        elif s == "conservative": return _vote_conservative(hmm_pred, xgb_pred)
        raise ValueError(f"Unknown voting strategy: {s!r}")


# ===========================================================================
# 5.  Feature engineering
# ===========================================================================

def add_kalman_filtered_price(
    df:                pd.DataFrame,
    price_col:         str   = "Close",
    out_col:           str   = "close_filtered",
    process_noise:     float = 0.01,
    observation_noise: float = 0.1,
) -> pd.DataFrame:
    """Append a Kalman-filtered version of `price_col` as `out_col`."""
    out    = df.copy()
    prices = out[price_col].astype(float).values
    if np.any(np.isnan(prices)):
        prices = pd.Series(prices).ffill().bfill().values

    kf = KalmanFilter(
        state_dim=1, obs_dim=1,
        Phi=np.eye(1),
        A=np.eye(1),
        Q=np.array([[process_noise]]),
        R=np.array([[observation_noise]]),
        mu0=np.array([[prices[0]]]),
        Sigma0=np.eye(1),
    )
    filtered, _ = kf.filter(prices)
    out[out_col] = filtered.flatten()
    return out


def oracle_regime_labels_flexible(
    df:                     pd.DataFrame,
    price_col:              str           = "Close",
    datetime_col:           Optional[str] = None,
    threshold:              float         = 0.05,
    buffer_periods:         int           = 120,
    shift_forward_periods:  int           = 1,
    base_timeframe:         str           = "1D",
    price_agg_method:       str           = "last",
    return_timeframe:       Optional[str] = None,
) -> pd.DataFrame:
    """
    Build oracle regime labels {-1, 0, +1} via peak/trough threshold logic
    on any base timeframe, then map back to the original bar frequency.

    Parameters
    ----------
    threshold             : fractional move required to flip regime (e.g. 0.05 = 5 %).
    buffer_periods        : periods around each switch marked neutral.
    shift_forward_periods : lookahead-free forward shift of labels.
    base_timeframe        : pandas resample string for regime detection.
    price_agg_method      : "last" | "mean" | "ohlc".
    return_timeframe      : if set, resample output to this frequency.
    """
    out = df.copy()

    if datetime_col is not None:
        out[datetime_col] = pd.to_datetime(out[datetime_col])
        out = out.set_index(datetime_col)
    if not isinstance(out.index, pd.DatetimeIndex):
        raise ValueError("DataFrame must have a DatetimeIndex (or pass datetime_col).")
    out = out.sort_index()

    resample_freq = base_timeframe.replace("T", "min")

    if   price_agg_method == "last":
        base_price = out[price_col].astype(float).resample(resample_freq).last()
    elif price_agg_method == "mean":
        base_price = out[price_col].astype(float).resample(resample_freq).mean()
    elif price_agg_method == "ohlc":
        base_price = out[price_col].astype(float).resample(resample_freq).ohlc()["close"]
    else:
        raise ValueError("price_agg_method must be 'last', 'mean', or 'ohlc'")

    base_price = base_price.dropna()
    if len(base_price) < 10:
        raise ValueError(f"Too few rows after resampling to '{base_timeframe}'.")

    timestamps = base_price.index
    p          = base_price.values

    # ── peak/trough state machine ────────────────────────────────────────
    regime_base              = np.zeros(len(p), dtype=np.int8)
    peak_i, trough_i         = 0, 0
    peak_p, trough_p         = p[0], p[0]
    regime                   = 0
    switch_periods: List     = []

    for i in range(1, len(p)):
        price = p[i]
        if price > peak_p:   peak_p,   peak_i   = price, i
        if price < trough_p: trough_p, trough_i = price, i

        if regime == 0:
            if price >= trough_p * (1 + threshold):
                regime = +1
                regime_base[trough_i:i + 1] = +1
                switch_periods.append(timestamps[trough_i])
                peak_p, peak_i = price, i
            elif price <= peak_p * (1 - threshold):
                regime = -1
                regime_base[peak_i:i + 1] = -1
                switch_periods.append(timestamps[peak_i])
                trough_p, trough_i = price, i

        elif regime == +1:
            if price <= peak_p * (1 - threshold):
                regime = -1
                regime_base[peak_i:i + 1] = -1
                switch_periods.append(timestamps[peak_i])
                trough_p, trough_i = price, i
            else:
                regime_base[i] = +1

        elif regime == -1:
            if price >= trough_p * (1 + threshold):
                regime = +1
                regime_base[trough_i:i + 1] = +1
                switch_periods.append(timestamps[trough_i])
                peak_p, peak_i = price, i
            else:
                regime_base[i] = -1

    # back-fill initial unknown bars
    first_nz = np.argmax(regime_base != 0) if np.any(regime_base != 0) else None
    if first_nz is not None:
        regime_base[:first_nz] = regime_base[first_nz]

    regime_s = pd.Series(regime_base, index=timestamps, name="regime_base")

    # ── neutral buffer around switch points ──────────────────────────────
    base_with_neutral = regime_s.copy()
    if buffer_periods > 0 and switch_periods:
        all_t       = base_with_neutral.index
        pos         = {t: i for i, t in enumerate(all_t)}
        neutral_set: set = set()
        for t in switch_periods:
            if t not in pos: continue
            idx = pos[t]
            neutral_set.update(all_t[max(0, idx - buffer_periods):
                                     min(len(all_t), idx + buffer_periods + 1)])
        base_with_neutral.loc[list(neutral_set)] = 0

    switch_flag = pd.Series(False, index=base_with_neutral.index)
    for t in switch_periods:
        if t in switch_flag.index:
            switch_flag.loc[t] = True

    shifted = base_with_neutral.shift(-shift_forward_periods)

    # ── map back to original bar resolution ──────────────────────────────
    idx_s = out.index.to_series()
    out["regime_oracle_raw"]  = (idx_s.apply(lambda x: base_with_neutral.asof(x))
                                      .ffill().fillna(0).astype(np.int8).values)
    out["regime_oracle"]      = (idx_s.apply(lambda x: shifted.asof(x))
                                      .ffill().fillna(0).astype(np.int8).values)
    out["regime_oracle_str"]  = out["regime_oracle"].map(
        lambda x: "bull" if x == 1 else ("bear" if x == -1 else "neutral")
    )
    out["oracle_switch_period"] = (idx_s.apply(lambda x: switch_flag.asof(x))
                                        .fillna(False).astype(bool).values)

    # ── optional output resampling ────────────────────────────────────────
    if return_timeframe is not None:
        ret_freq = return_timeframe.replace("T", "min")

        def _mode(x):
            if not len(x): return np.nan
            m = x.mode()
            return m[0] if len(m) else x.iloc[-1]

        def _last(x):
            return x.iloc[-1] if len(x) else np.nan

        agg: dict = {}
        for col in ("regime_oracle_raw", "regime_oracle"):
            if col in out.columns: agg[col] = _mode
        if "regime_oracle_str"    in out.columns: agg["regime_oracle_str"]    = _mode
        if "oracle_switch_period" in out.columns: agg["oracle_switch_period"] = "any"
        if price_col              in out.columns: agg[price_col]              = _last
        for col in out.columns:
            if col not in agg: agg[col] = _last

        out = out.resample(ret_freq).agg(agg)
        out["regime_oracle_raw"] = out["regime_oracle_raw"].ffill().fillna(0).astype(np.int8)
        out["regime_oracle"]     = out["regime_oracle"].ffill().fillna(0).astype(np.int8)
        out["regime_oracle_str"] = out["regime_oracle"].map(
            lambda x: "bull" if x == 1 else ("bear" if x == -1 else "neutral")
        )
        out["oracle_switch_period"] = out["oracle_switch_period"].fillna(False).astype(bool)

    return out


def add_features(
    df:         pd.DataFrame,
    price_col:  str  = "Close",
    use_period: bool = False,
) -> pd.DataFrame:
    """Compute and append technical indicators to `df`."""
    out   = df.copy()
    close = out[price_col].astype(float)

    out["ret_1"]    = close.pct_change(fill_method=None)
    out["logret_1"] = np.log(close.replace(0, np.nan)).diff()

    if use_period:
        out["logret_10"] = np.log(close.replace(0, np.nan)).diff(10)
        out["logret_20"] = np.log(close.replace(0, np.nan)).diff(20)
        out["logret_50"] = np.log(close.replace(0, np.nan)).diff(50)

    out["atr_14"]  = _atr(out, 14)
    out["atrp_14"] = out["atr_14"] / (close.abs() + 1e-12)
    out["rsi_14"]  = _rsi(close, 14)
    out["mfi_14"]  = _mfi(out, 14)
    out["fisher_14"], out["fisher_trigger_14"] = _fisher(out, 14)

    out.replace([np.inf, -np.inf], np.nan, inplace=True)
    return out


# ===========================================================================
# 6.  Training pipeline
# ===========================================================================

def train_and_save(
    csv_path:          str,
    model_save_path:   str            = "model.pkl",
    price_col:         str            = "Close",
    base_tf:           str            = "5T",
    return_tf:         str            = "5T",
    n_states:          int            = 2,
    voting_strategy:   str            = "conservative",
    hmm_n_iter:        int            = 200,
    n_estimators:      int            = 200,
    max_depth:         int            = 3,
    learning_rate:     float          = 0.05,
    random_state:      int            = 42,
    feature_cols:      Optional[List[str]] = None,
    load_existing:     Optional[str]  = None,
    process_noise:     float          = 0.01,
    observation_noise: float          = 0.1,
    buffer_periods:    int            = 0,
    verbose:           bool           = True,
) -> VotingModel:
    """
    End-to-end training pipeline:

        CSV  →  Kalman filter  →  oracle labels  →  features
             →  VotingModel.fit()  →  .pkl

    Parameters
    ----------
    csv_path          : Input file (columns: Date, Open, High, Low, Close, Volume).
    model_save_path   : Output .pkl path.
    price_col         : Raw price column before Kalman smoothing.
    base_tf           : Oracle-detection timeframe  (e.g. "5T", "30T", "1D").
    return_tf         : Feature / output timeframe.
    n_states          : 2 (bull/bear) or 3 (bull/neutral/bear).
    voting_strategy   : "conservative" or "aggressive".
    load_existing     : Path to an existing .pkl to re-fit (skip fresh init).
    feature_cols      : Override the default feature list.
    process_noise     : Kalman state noise Q.
    observation_noise : Kalman observation noise R.
    buffer_periods    : Periods around regime switches set to neutral.
    verbose           : Print progress messages.

    Returns
    -------
    VotingModel  (also persisted to `model_save_path`)
    """
    if feature_cols is None:
        feature_cols = ["logret_1", "rsi_14", "mfi_14"]

    # ── 1. Load ─────────────────────────────────────────────────────────
    if verbose: print(f"[Pipeline] Loading  {csv_path} …")
    df          = pd.read_csv(csv_path)
    df["Date"]  = pd.to_datetime(df["Date"])
    df          = df.set_index("Date").sort_index()

    # ── 2. Kalman-filter price ───────────────────────────────────────────
    PRICE_COL = "close_filtered"
    if verbose: print("[Pipeline] Kalman-filtering price …")
    df = add_kalman_filtered_price(
        df,
        price_col=price_col,
        out_col=PRICE_COL,
        process_noise=process_noise,
        observation_noise=observation_noise,
    )

    # ── 3. Oracle labels ─────────────────────────────────────────────────
    if verbose: print("[Pipeline] Computing oracle regime labels …")
    work = oracle_regime_labels_flexible(
        df,
        price_col=PRICE_COL,
        base_timeframe=base_tf,
        return_timeframe=return_tf,
        buffer_periods=0,
    )

    # ── 4. Features ──────────────────────────────────────────────────────
    if verbose: print("[Pipeline] Engineering features …")
    work = add_features(work, price_col=PRICE_COL)
    work = work.dropna(subset=feature_cols + ["regime_oracle"]).copy()

    if verbose:
        print(f"[Pipeline] Samples after dropna : {len(work)}")
        print(f"[Pipeline] Label distribution   : "
              f"{work['regime_oracle'].value_counts().to_dict()}")

    X = work[feature_cols]
    y = work["regime_oracle"]

    # ── 5. Build / load model ────────────────────────────────────────────
    if load_existing:
        if verbose: print(f"[Pipeline] Loading existing model from {load_existing} …")
        model = VotingModel.load(load_existing)
    else:
        model = VotingModel(
            n_states=n_states,
            voting_strategy=voting_strategy,
            hmm_n_iter=hmm_n_iter,
            n_estimators=n_estimators,
            max_depth=max_depth,
            learning_rate=learning_rate,
            random_state=random_state,
        )

    # ── 6. Fit ───────────────────────────────────────────────────────────
    model.fit(X, y, verbose=verbose)

    # ── 7. Save ──────────────────────────────────────────────────────────
    model.save(model_save_path)
    if verbose:
        print(f"[Pipeline] Saved  →  {model_save_path}")
        print(model.summary())

    return model


# ===========================================================================
# 7.  Entry point
# ===========================================================================

if __name__ == "__main__":
    train_and_save(
        csv_path        = "data/data5mins.csv",
        model_save_path = "model.pkl",
        price_col       = "Close",
        base_tf         = "5T",
        return_tf       = "5T",
        n_states        = 2,
        voting_strategy = "conservative",
        hmm_n_iter      = 200,
        n_estimators    = 200,
        max_depth       = 3,
        learning_rate   = 0.05,
        random_state    = 42,
        feature_cols    = ["logret_1", "rsi_14", "mfi_14"],
        verbose         = True,
    )
