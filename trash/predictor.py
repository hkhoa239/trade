import numpy as np
import pandas as pd
from typing import Tuple, Optional, Dict, List, Union
import warnings

class KalmanFilter:
    def __init__(
        self,
        state_dim: int = 1,
        obs_dim: int = 1,
        Phi: Optional[np.ndarray] = None,
        A: Optional[np.ndarray] = None,
        Q: Optional[np.ndarray] = None,
        R: Optional[np.ndarray] = None,
        mu0: Optional[np.ndarray] = None,
        Sigma0: Optional[np.ndarray] = None
    ):
        self.state_dim = state_dim
        self.obs_dim = obs_dim
        
        self.Phi = Phi if Phi is not None else np.eye(state_dim)
        self.A = A if A is not None else np.ones((obs_dim, state_dim))
        self.Q = Q if Q is not None else 0.01 * np.eye(state_dim)
        self.R = R if R is not None else 0.1 * np.eye(obs_dim)
        self.mu0 = mu0 if mu0 is not None else np.zeros((state_dim, 1))
        self.Sigma0 = Sigma0 if Sigma0 is not None else np.eye(state_dim)
        
        # Storage for filtered and smoothed estimates
        self.filtered_states = None
        self.filtered_covs = None
        self.predicted_states = None
        self.predicted_covs = None
        self.smoothed_states = None
        self.smoothed_covs = None
        self.smoothed_cross_covs = None
        self.innovations = None
        self.innovation_covs = None
        self.log_likelihood = None
        
    def filter(self, Y: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        if Y.ndim == 1:
            Y = Y.reshape(-1, 1)
            
        n = len(Y)
        p, q = self.state_dim, self.obs_dim
        
        # Initialize storage
        # Predicted: x_t^{t-1}, P_t^{t-1}
        x_pred = np.zeros((n, p, 1))
        P_pred = np.zeros((n, p, p))
        
        x_filt = np.zeros((n, p, 1))
        P_filt = np.zeros((n, p, p))
        
        innovations = np.zeros((n, q, 1))
        innovation_covs = np.zeros((n, q, q))
        
        log_lik = 0.0
        
        for t in range(n):
            