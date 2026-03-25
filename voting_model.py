import numpy as np
import pandas as pd
import pickle
import json
import os
from copy import deepcopy
from dataclasses import dataclass, field, asdict
from typing import Dict, Tuple, List, Optional, Any, Union

from sklearn.preprocessing import StandardScaler
from sklearn.metrics import balanced_accuracy_score
from scipy.optimize import linear_sum_assignment
from hmmlearn.hmm import GaussianHMM
import xgboost as xgb
from scipy.special import logsumexp

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

@dataclass
class HMMConfig:
    n_states: int = 3
    covariance_type: str = "full"
    n_iter: int = 200
    random_state: int = 42

@dataclass
class XGBConfig:
    n_estimators: int = 200
    max_depth: int = 3
    learning_rate: float = 0.05
    random_state: int = 42
    objective: str = "multi:softprob"
    eval_metric: str = "mlogloss"
    tree_method: str = "hist"
    verbosity: int = 0

    def to_xgb_params(self, n_classes: int) -> dict:
        """Convert to dict suitable for XGBClassifier constructor."""
        return {
            "n_estimators": self.n_estimators,
            "max_depth": self.max_depth,
            "learning_rate": self.learning_rate,
            "random_state": self.random_state,
            "objective": self.objective,
            "eval_metric": self.eval_metric,
            "tree_method": self.tree_method,
            "verbosity": self.verbosity,
            "num_class": n_classes,
        }

@dataclass
class VotingModelConfig:
    hmm: HMMConfig = field(default_factory=HMMConfig)
    xgb: XGBConfig = field(default_factory=XGBConfig)
    voting_strategy: str = "conservative"   # "aggressive" | "conservative"
    n_states: int = 3                        # 2 (bull/bear) or 3 (bull/neutral/bear)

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


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _hungarian_align(
    hmm_states: np.ndarray,
    oracle_labels: np.ndarray,
    n_states: int = 3,
) -> Tuple[np.ndarray, Dict[int, int]]:
    """Align HMM hidden-state indices to oracle regime labels via the
    Hungarian algorithm (maximise agreement)."""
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
    """If either model is non-neutral and models disagree, take the
    non-neutral prediction; if both are non-neutral but opposite, return 0."""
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
    """Only trust a regime signal when both models agree; otherwise neutral."""
    out = np.zeros_like(y1)
    out[(y1 == 1) & (y2 == 1)] = 1
    out[(y1 == -1) & (y2 == -1)] = -1
    return out


# ---------------------------------------------------------------------------
# VotingModel
# ---------------------------------------------------------------------------

class VotingModel:
    """
    Ensemble regime classifier: HMM + XGBoost with voting fusion.

    Labels are in {-1, 0, 1} (bear / neutral / bull).
    When ``n_states=2`` the effective labels are {-1, 1}.

    Parameters
    ----------
    config : VotingModelConfig | None
        Full config object.  If *None*, individual kwargs are used.
    n_states : int
        2 (bull/bear) or 3 (bull/neutral/bear).
    voting_strategy : str
        ``"aggressive"`` or ``"conservative"``.
    hmm_n_iter : int
        HMM EM iterations.
    n_estimators, max_depth, learning_rate : XGB hyper-parameters.
    random_state : int
    """

    # ------------------------------------------------------------------ init
    def __init__(
        self,
        config: Optional[VotingModelConfig] = None,
        *,
        n_states: int = 3,
        voting_strategy: str = "conservative",
        hmm_n_iter: int = 200,
        hmm_covariance_type: str = "full",
        n_estimators: int = 200,
        max_depth: int = 3,
        learning_rate: float = 0.05,
        random_state: int = 42,
        **xgb_extra,
    ):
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

        # Fitted state (populated after .fit())
        self._scaler: Optional[StandardScaler] = None
        self._hmm: Optional[GaussianHMM] = None
        self._xgb_model: Optional[xgb.XGBClassifier] = None
        self._hmm_state_to_label: Optional[Dict[int, int]] = None
        self._xgb_label_map: Optional[Dict[int, int]] = None       # label -> idx
        self._xgb_reverse_map: Optional[Dict[int, int]] = None     # idx -> label
        self._is_fitted: bool = False

        # Metadata captured during fit
        self._n_train_samples: int = 0
        self._feature_names: Optional[List[str]] = None

    # -------------------------------------------------------------- properties
    @property
    def is_fitted(self) -> bool:
        return self._is_fitted

    @property
    def voting_strategy(self) -> str:
        return self.config.voting_strategy

    @voting_strategy.setter
    def voting_strategy(self, value: str):
        if value not in ("aggressive", "conservative"):
            raise ValueError("voting_strategy must be 'aggressive' or 'conservative'")
        self.config.voting_strategy = value

    # ------------------------------------------------------------------- fit
    def fit(
        self,
        X: Union[pd.DataFrame, np.ndarray],
        y: Union[pd.Series, np.ndarray],
        verbose: bool = True,
    ) -> "VotingModel":
        """
        Fit HMM and XGBoost on training data.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
        y : array-like of shape (n_samples,)
            Oracle regime labels in {-1, 0, 1}.
        verbose : bool
            Print progress messages.

        Returns
        -------
        self
        """
        X_arr, y_arr, feature_names = self._validate_input(X, y)
        self._feature_names = feature_names
        self._n_train_samples = len(y_arr)

        cfg = self.config
        n_states = cfg.n_states

        # --- Scaler ---
        self._scaler = StandardScaler()
        X_scaled = self._scaler.fit_transform(X_arr)

        # --- HMM ---
        if verbose:
            print("[VotingModel] Fitting HMM …")
        self._hmm = GaussianHMM(
            n_components=n_states,
            covariance_type=cfg.hmm.covariance_type,
            n_iter=cfg.hmm.n_iter,
            random_state=cfg.hmm.random_state,
            verbose=False,
        )
        self._hmm.fit(X_scaled)
        train_states = self._hmm.predict(X_scaled)
        _, self._hmm_state_to_label = _hungarian_align(
            train_states, y_arr.astype(int), n_states=n_states
        )

        # --- XGBoost ---
        if verbose:
            print("[VotingModel] Fitting XGBoost …")
        unique_labels = np.unique(y_arr)
        self._xgb_label_map = {int(lab): idx for idx, lab in enumerate(sorted(unique_labels))}
        self._xgb_reverse_map = {idx: lab for lab, idx in self._xgb_label_map.items()}

        xgb_params = cfg.xgb.to_xgb_params(n_classes=len(unique_labels))
        xgb_params.update(self._xgb_extra)

        self._xgb_model = xgb.XGBClassifier(**xgb_params)
        y_mapped = np.array([self._xgb_label_map[int(v)] for v in y_arr])
        self._xgb_model.fit(X_scaled, y_mapped, verbose=False)

        self._is_fitted = True
        if verbose:
            print("[VotingModel] Fit complete.")
        return self

    # --------------------------------------------------------------- predict
    def predict(
        self,
        X: Union[pd.DataFrame, np.ndarray],
    ) -> np.ndarray:
        """
        Predict regime labels for new data.

        Returns array of int8 in {-1, 0, 1}.
        """
        self._check_fitted()
        X_scaled = self._transform(X)

        hmm_pred = self._predict_hmm(X_scaled)
        xgb_pred = self._predict_xgb(X_scaled)

        return self._apply_voting(hmm_pred, xgb_pred)

    def predict_hmm(
        self,
        X: Union[pd.DataFrame, np.ndarray],
    ) -> np.ndarray:
        """
        Dự báo trạng thái HMM bằng Filtering (Forward Algorithm)
        để tránh Look-ahead Bias.

        Returns array of int8 in {-1, 0, 1}.
        """
        self._check_fitted()
        X_scaled = self._transform(X)

        return self._predict_hmm(X_scaled)

    def predict_xgboost(
        self,
        X: Union[pd.DataFrame, np.ndarray],
    ) -> np.ndarray:
        """
        Predict regime labels using XGBoost for new data.

        Returns array of int8 in {-1, 0, 1}.
        """
        self._check_fitted()
        X_scaled = self._transform(X)

        return self._predict_xgb(X_scaled)

    def predict_detail(
        self,
        X: Union[pd.DataFrame, np.ndarray],
    ) -> Dict[str, np.ndarray]:
        """
        Return per-model predictions **and** the fused ensemble prediction.

        Returns
        -------
        dict with keys:
            ``"hmm"``, ``"xgb"``, ``"ensemble"`` — each an int8 array
            ``"hmm_proba"`` — HMM posterior probabilities (n_samples, n_states)
            ``"xgb_proba"`` — XGBoost class probabilities  (n_samples, n_classes)
            ``"agreement"`` — boolean mask where HMM and XGB agree
        """
        self._check_fitted()
        X_scaled = self._transform(X)

        hmm_pred = self._predict_hmm(X_scaled)
        xgb_pred = self._predict_xgb(X_scaled)
        ensemble = self._apply_voting(hmm_pred, xgb_pred)

        hmm_proba = self._hmm.predict_proba(X_scaled)
        xgb_proba = self._xgb_model.predict_proba(X_scaled)

        return {
            "hmm": hmm_pred,
            "xgb": xgb_pred,
            "ensemble": ensemble,
            "hmm_proba": hmm_proba,
            "xgb_proba": xgb_proba,
            "agreement": hmm_pred == xgb_pred,
        }

    # --------------------------------------------------------------- update
    def update(
        self,
        X: Union[pd.DataFrame, np.ndarray],
        y: Union[pd.Series, np.ndarray],
        refit_hmm: bool = True,
        refit_xgb: bool = True,
        verbose: bool = True,
    ) -> "VotingModel":
        """
        Re-train one or both sub-models on new data.

        This is a **full retrain** on the supplied data (not incremental).
        To do expanding-window training, concatenate old + new data before calling.

        Parameters
        ----------
        X, y : new training data (labels in {-1, 0, 1}).
        refit_hmm : whether to retrain HMM.
        refit_xgb : whether to retrain XGBoost.
        verbose : print progress.

        Returns
        -------
        self
        """
        self._check_fitted()
        X_arr, y_arr, _ = self._validate_input(X, y)

        # Re-fit scaler on the new data
        self._scaler = StandardScaler()
        X_scaled = self._scaler.fit_transform(X_arr)
        self._n_train_samples = len(y_arr)

        n_states = self.config.n_states
        cfg = self.config

        if refit_hmm:
            if verbose:
                print("[VotingModel] Re-fitting HMM …")
            self._hmm = GaussianHMM(
                n_components=n_states,
                covariance_type=cfg.hmm.covariance_type,
                n_iter=cfg.hmm.n_iter,
                random_state=cfg.hmm.random_state,
                verbose=False,
            )
            self._hmm.fit(X_scaled)
            train_states = self._hmm.predict(X_scaled)
            _, self._hmm_state_to_label = _hungarian_align(
                train_states, y_arr.astype(int), n_states=n_states
            )

        if refit_xgb:
            if verbose:
                print("[VotingModel] Re-fitting XGBoost …")
            unique_labels = np.unique(y_arr)
            self._xgb_label_map = {int(lab): idx for idx, lab in enumerate(sorted(unique_labels))}
            self._xgb_reverse_map = {idx: lab for lab, idx in self._xgb_label_map.items()}

            xgb_params = cfg.xgb.to_xgb_params(n_classes=len(unique_labels))
            xgb_params.update(self._xgb_extra)
            self._xgb_model = xgb.XGBClassifier(**xgb_params)
            y_mapped = np.array([self._xgb_label_map[int(v)] for v in y_arr])
            self._xgb_model.fit(X_scaled, y_mapped, verbose=False)

        if verbose:
            print("[VotingModel] Update complete.")
        return self

    # -------------------------------------------------------- save / load
    def save(self, path: str) -> None:
        """
        Persist the entire model (config + fitted state) to a pickle file.

        Parameters
        ----------
        path : str
            File path (e.g. ``"voting_model.pkl"``).
        """
        state = {
            "config": self.config.to_dict(),
            "xgb_extra": self._xgb_extra,
            "scaler": self._scaler,
            "hmm": self._hmm,
            "xgb_model": self._xgb_model,
            "hmm_state_to_label": self._hmm_state_to_label,
            "xgb_label_map": self._xgb_label_map,
            "xgb_reverse_map": self._xgb_reverse_map,
            "is_fitted": self._is_fitted,
            "n_train_samples": self._n_train_samples,
            "feature_names": self._feature_names,
        }
        with open(path, "wb") as f:
            pickle.dump(state, f, protocol=pickle.HIGHEST_PROTOCOL)

    @classmethod
    def load(cls, path: str) -> "VotingModel":
        """
        Load a previously saved VotingModel from disk.

        Parameters
        ----------
        path : str
            File path produced by :meth:`save`.

        Returns
        -------
        VotingModel
        """
        with open(path, "rb") as f:
            state = pickle.load(f)

        config = VotingModelConfig.from_dict(state["config"])
        obj = cls(config=config, **state.get("xgb_extra", {}))
        obj._scaler = state["scaler"]
        obj._hmm = state["hmm"]
        obj._xgb_model = state["xgb_model"]
        obj._hmm_state_to_label = state["hmm_state_to_label"]
        obj._xgb_label_map = state["xgb_label_map"]
        obj._xgb_reverse_map = state["xgb_reverse_map"]
        obj._is_fitted = state["is_fitted"]
        obj._n_train_samples = state["n_train_samples"]
        obj._feature_names = state.get("feature_names")
        return obj

    def save_config(self, path: str) -> None:
        """Save only the hyper-parameter config as JSON (human-readable)."""
        with open(path, "w") as f:
            json.dump(self.config.to_dict(), f, indent=2)

    @classmethod
    def from_config(cls, path: str, **overrides) -> "VotingModel":
        """Create an *unfitted* VotingModel from a JSON config file."""
        with open(path, "r") as f:
            d = json.load(f)
        d.update(overrides)
        config = VotingModelConfig.from_dict(d)
        return cls(config=config)

    # -------------------------------------------------------- evaluation
    def evaluate(
        self,
        X: Union[pd.DataFrame, np.ndarray],
        y: Union[pd.Series, np.ndarray],
        verbose: bool = True,
    ) -> Dict[str, Any]:
        """
        Evaluate ensemble (and individual models) on labelled test data.

        Returns
        -------
        dict with keys:
            ``"ensemble_bac"``, ``"hmm_bac"``, ``"xgb_bac"`` — balanced accuracy
            ``"agreement"`` — fraction where HMM and XGB agree
            ``"detail"``    — output of :meth:`predict_detail`
        """
        self._check_fitted()
        _, y_arr, _ = self._validate_input(X, y)
        detail = self.predict_detail(X)

        hmm_bac = balanced_accuracy_score(y_arr, detail["hmm"])
        xgb_bac = balanced_accuracy_score(y_arr, detail["xgb"])
        ens_bac = balanced_accuracy_score(y_arr, detail["ensemble"])
        agreement = float(detail["agreement"].mean())

        if verbose:
            print(f"{'='*55}")
            print(f"  HMM  balanced accuracy : {hmm_bac:.4f}")
            print(f"  XGB  balanced accuracy : {xgb_bac:.4f}")
            print(f"  ENS  balanced accuracy : {ens_bac:.4f}")
            print(f"  Model agreement        : {agreement:.2%}")
            print(f"{'='*55}")

        return {
            "ensemble_bac": ens_bac,
            "hmm_bac": hmm_bac,
            "xgb_bac": xgb_bac,
            "agreement": agreement,
            "detail": detail,
        }

    # -------------------------------------------------------- summary / repr
    def summary(self) -> str:
        """Human-readable summary."""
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
            f"depth={self.config.xgb.max_depth}, lr={self.config.xgb.learning_rate}",
        ]
        return "\n".join(lines)

    def __repr__(self) -> str:
        return (
            f"VotingModel(strategy={self.config.voting_strategy!r}, "
            f"n_states={self.config.n_states}, fitted={self._is_fitted})"
        )

    # ====================================================================
    # Internal helpers
    # ====================================================================

    def _validate_input(
        self,
        X: Union[pd.DataFrame, np.ndarray],
        y: Optional[Union[pd.Series, np.ndarray]] = None,
    ) -> Tuple[np.ndarray, Optional[np.ndarray], Optional[List[str]]]:
        feature_names = list(X.columns) if isinstance(X, pd.DataFrame) else None
        X_arr = np.asarray(X, dtype=float)
        if np.any(np.isnan(X_arr)):
            raise ValueError("X contains NaN values. Clean your data before fitting.")
        y_arr = None
        if y is not None:
            y_arr = np.asarray(y, dtype=int).ravel()
        return X_arr, y_arr, feature_names

    def _check_fitted(self):
        if not self._is_fitted:
            raise RuntimeError("VotingModel is not fitted yet. Call .fit() first.")

    def _transform(self, X: Union[pd.DataFrame, np.ndarray]) -> np.ndarray:
        """Scale features using the stored scaler."""
        X_arr = np.asarray(X, dtype=float)
        return self._scaler.transform(X_arr)

    def _predict_hmm(self, X_scaled: np.ndarray) -> np.ndarray:
        # raw_states = self._hmm.predict(X_scaled)
        # return np.array(
        #     [self._hmm_state_to_label[int(s)] for s in raw_states], dtype=np.int8
        # )
        n_samples = X_scaled.shape[0]
        n_components = self._hmm.n_components
        
        # Lấy các tham số đã fit từ HMM
        log_startprob = np.log(self._hmm.startprob_)
        log_transmat = np.log(self._hmm.transmat_)
        
        # Tính Log-likelihood của mỗi quan sát X[t] ứng với mỗi trạng thái
        # (Emission probabilities)
        log_emission_probs = self._hmm._compute_log_likelihood(X_scaled)
        
        # Khởi tạo ma trận log_alpha (n_samples, n_components)
        log_alpha = np.zeros((n_samples, n_components))
        
        # Bước khởi tạo (t = 0)
        log_alpha[0] = log_startprob + log_emission_probs[0]
        
        # Bước lặp Forward (t > 0)
        # Tại mỗi bước t, chúng ta chỉ dùng thông tin từ t-1 trở về trước
        for t in range(1, n_samples):
            for j in range(n_components):
                # LogSumExp để tính tổng xác suất chuyển từ tất cả i sang j
                log_alpha[t, j] = log_emission_probs[t, j] + logsumexp(
                    log_alpha[t-1] + log_transmat[:, j]
                )
                
        # Xác định trạng thái có xác suất cao nhất tại mỗi thời điểm t
        # dựa trên CHỈ các quan sát từ 0 đến t
        filtered_states = np.argmax(log_alpha, axis=1)
        
        return np.array(
            [self._hmm_state_to_label[int(s)] for s in filtered_states], 
            dtype=np.int8
        )

    def _predict_xgb(self, X_scaled: np.ndarray) -> np.ndarray:
        raw = np.asarray(self._xgb_model.predict(X_scaled))
        if raw.ndim > 1:
            mapped = np.argmax(raw, axis=1)
        else:
            mapped = raw.ravel()
        return np.array(
            [self._xgb_reverse_map[int(p)] for p in mapped], dtype=np.int8
        )

    def _apply_voting(
        self, hmm_pred: np.ndarray, xgb_pred: np.ndarray
    ) -> np.ndarray:
        strategy = self.config.voting_strategy.lower()
        if strategy == "aggressive":
            return _vote_aggressive(hmm_pred, xgb_pred)
        elif strategy == "conservative":
            return _vote_conservative(hmm_pred, xgb_pred)
        else:
            raise ValueError(
                f"Unknown voting strategy: {strategy}. "
                "Use 'aggressive' or 'conservative'."
            )
