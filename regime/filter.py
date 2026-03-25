import numpy as np
import pandas as pd
from typing import Tuple, Optional, Dict, List, Union
import warnings


class KalmanFilter:
    """
    Linear Gaussian State Space Model implementation with Kalman Filter
    for filtering, prediction, and smoothing.
    
    State Equation:     x_t = Φ * x_{t-1} + w_t,    w_t ~ N(0, Q)
    Observation Equation: y_t = A * x_t + v_t,      v_t ~ N(0, R)
    
    Parameters
    ----------
    state_dim : int
        Dimension of the state vector (p)
    obs_dim : int
        Dimension of the observation vector (q)
    Phi : np.ndarray, optional
        State transition matrix (p x p). Default: identity matrix
    A : np.ndarray, optional
        Observation matrix (q x p). Default: ones matrix
    Q : np.ndarray, optional
        State noise covariance (p x p). Default: 0.01 * identity
    R : np.ndarray, optional
        Observation noise covariance (q x q). Default: 0.1 * identity
    mu0 : np.ndarray, optional
        Initial state mean (p x 1). Default: zeros
    Sigma0 : np.ndarray, optional
        Initial state covariance (p x p). Default: identity
    """
    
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
        
        # Initialize parameters with defaults
        self.Phi = Phi if Phi is not None else np.eye(state_dim)
        self.A = A if A is not None else np.ones((obs_dim, state_dim))
        self.Q = Q if Q is not None else 0.01 * np.eye(state_dim)
        self.R = R if R is not None else 0.1 * np.eye(obs_dim)
        self.mu0 = mu0 if mu0 is not None else np.zeros((state_dim, 1))
        self.Sigma0 = Sigma0 if Sigma0 is not None else np.eye(state_dim)
        
        # Ensure correct shapes
        self._validate_parameters()
        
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
    
    def _validate_parameters(self):
        """Validate parameter dimensions."""
        p, q = self.state_dim, self.obs_dim
        
        assert self.Phi.shape == (p, p), f"Phi should be {(p, p)}, got {self.Phi.shape}"
        assert self.A.shape == (q, p), f"A should be {(q, p)}, got {self.A.shape}"
        assert self.Q.shape == (p, p), f"Q should be {(p, p)}, got {self.Q.shape}"
        assert self.R.shape == (q, q), f"R should be {(q, q)}, got {self.R.shape}"
        assert self.mu0.shape == (p, 1), f"mu0 should be {(p, 1)}, got {self.mu0.shape}"
        assert self.Sigma0.shape == (p, p), f"Sigma0 should be {(p, p)}, got {self.Sigma0.shape}"
    
    def filter(self, Y: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """
        Run Kalman Filter forward pass (filtering).
        
        Given observations y_1:n, compute:
            x_t^t = E[x_t | y_1:t]
            P_t^t = Var[x_t | y_1:t]
        
        Parameters
        ----------
        Y : np.ndarray
            Observation matrix of shape (n, q) or (n,) for univariate
        
        Returns
        -------
        filtered_states : np.ndarray
            Filtered state estimates x_t^t, shape (n, p)
        filtered_covs : np.ndarray
            Filtered covariances P_t^t, shape (n, p, p)
        """
        # Ensure Y is 2D
        if Y.ndim == 1:
            Y = Y.reshape(-1, 1)
        
        n = len(Y)
        p, q = self.state_dim, self.obs_dim
        
        # Initialize storage
        # Predicted: x_t^{t-1}, P_t^{t-1}
        x_pred = np.zeros((n, p, 1))
        P_pred = np.zeros((n, p, p))
        
        # Filtered: x_t^t, P_t^t
        x_filt = np.zeros((n, p, 1))
        P_filt = np.zeros((n, p, p))
        
        # Innovations
        innovations = np.zeros((n, q, 1))
        innovation_covs = np.zeros((n, q, q))
        
        # Log-likelihood accumulator
        log_lik = 0.0
        
        for t in range(n):
            y_t = Y[t].reshape(-1, 1)
            
            # === Prediction Step (Equations 11-12) ===
            if t == 0:
                # x_0^{-1} = μ_0, P_0^{-1} = Σ_0
                x_pred[t] = self.Phi @ self.mu0
                P_pred[t] = self.Phi @ self.Sigma0 @ self.Phi.T + self.Q
            else:
                # x_t^{t-1} = Φ * x_{t-1}^{t-1}
                x_pred[t] = self.Phi @ x_filt[t-1]
                # P_t^{t-1} = Φ * P_{t-1}^{t-1} * Φ' + Q
                P_pred[t] = self.Phi @ P_filt[t-1] @ self.Phi.T + self.Q
            
            # === Innovation ===
            # ε_t = y_t - A * x_t^{t-1}  (Equation 17)
            innovation = y_t - self.A @ x_pred[t]
            innovations[t] = innovation
            
            # Σ_t = A * P_t^{t-1} * A' + R  (Equation 13)
            S = self.A @ P_pred[t] @ self.A.T + self.R
            innovation_covs[t] = S
            
            # === Kalman Gain (Equation 14) ===
            # K_t = P_t^{t-1} * A' * Σ_t^{-1}
            try:
                S_inv = np.linalg.inv(S)
            except np.linalg.LinAlgError:
                S_inv = np.linalg.pinv(S)
            
            K = P_pred[t] @ self.A.T @ S_inv
            
            # === Update Step ===
            # x_t^t = x_t^{t-1} + K_t * ε_t  (Equation 15)
            x_filt[t] = x_pred[t] + K @ innovation
            
            # P_t^t = (I - K_t * A) * P_t^{t-1}  (Equation 16)
            P_filt[t] = (np.eye(p) - K @ self.A) @ P_pred[t]
            
            # Ensure P_filt is symmetric
            P_filt[t] = (P_filt[t] + P_filt[t].T) / 2
            
            # Accumulate log-likelihood
            # -0.5 * (q*log(2π) + log|Σ_t| + ε_t' * Σ_t^{-1} * ε_t)
            sign, logdet = np.linalg.slogdet(S)
            if sign > 0:
                log_lik += -0.5 * (q * np.log(2 * np.pi) + logdet + 
                                   float(innovation.T @ S_inv @ innovation))
        
        # Store results
        self.predicted_states = x_pred.squeeze(-1)
        self.predicted_covs = P_pred
        self.filtered_states = x_filt.squeeze(-1)
        self.filtered_covs = P_filt
        self.innovations = innovations.squeeze(-1)
        self.innovation_covs = innovation_covs
        self.log_likelihood = log_lik
        
        return self.filtered_states, self.filtered_covs
        
    def step(self, y_t: float, x_curr: np.ndarray, P_curr: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Perform a single step of the Kalman filter (prediction + update).
        
        Parameters
        ----------
        y_t : float
            Current observation
        x_curr : np.ndarray
            Current state estimate x_{t-1}^{t-1}, shape (p, 1)
        P_curr : np.ndarray
            Current state covariance P_{t-1}^{t-1}, shape (p, p)
            
        Returns
        -------
        x_filt : np.ndarray
            Updated state estimate x_t^t, shape (p, 1)
        P_filt : np.ndarray
            Updated state covariance P_t^t, shape (p, p)
        log_lik_t : float
            Log likelihood of this step observation
        """
        p, q = self.state_dim, self.obs_dim
        y_t_vec = np.array([[y_t]]) if np.isscalar(y_t) else np.asarray(y_t).reshape(-1, 1)
        
        # === Prediction Step ===
        x_pred = self.Phi @ x_curr
        P_pred = self.Phi @ P_curr @ self.Phi.T + self.Q
        
        # === Innovation ===
        innovation = y_t_vec - self.A @ x_pred
        S = self.A @ P_pred @ self.A.T + self.R
        
        # === Kalman Gain ===
        try:
            S_inv = np.linalg.inv(S)
        except np.linalg.LinAlgError:
            S_inv = np.linalg.pinv(S)
            
        K = P_pred @ self.A.T @ S_inv
        
        # === Update Step ===
        x_filt = x_pred + K @ innovation
        P_filt = (np.eye(p) - K @ self.A) @ P_pred
        P_filt = (P_filt + P_filt.T) / 2
        
        return x_filt, P_filt
    
    def smooth(self, Y: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Run Kalman Smoother (Rauch-Tung-Striebel backward pass).
        
        Given observations y_1:n, compute:
            x_t^n = E[x_t | y_1:n]
            P_t^n = Var[x_t | y_1:n]
            P_{t,t-1}^n = Cov[x_t, x_{t-1} | y_1:n]
        
        Parameters
        ----------
        Y : np.ndarray
            Observation matrix of shape (n, q) or (n,) for univariate
        
        Returns
        -------
        smoothed_states : np.ndarray
            Smoothed state estimates x_t^n, shape (n, p)
        smoothed_covs : np.ndarray
            Smoothed covariances P_t^n, shape (n, p, p)
        smoothed_cross_covs : np.ndarray
            Smoothed cross-covariances P_{t,t-1}^n, shape (n, p, p)
        """
        # First run filter if not already done
        if self.filtered_states is None:
            self.filter(Y)
        
        n = len(self.filtered_states)
        p = self.state_dim
        
        # Initialize smoothed estimates with filtered values at t=n
        x_smooth = np.zeros((n, p))
        P_smooth = np.zeros((n, p, p))
        P_cross = np.zeros((n, p, p))  # P_{t,t-1}^n
        
        # Initialize at t = n (last time step)
        x_smooth[-1] = self.filtered_states[-1]
        P_smooth[-1] = self.filtered_covs[-1]
        
        # Backward recursion
        for t in range(n - 2, -1, -1):
            # Smoother gain: J_t = P_t^t * Φ' * (P_{t+1}^t)^{-1}
            try:
                P_pred_inv = np.linalg.inv(self.predicted_covs[t + 1])
            except np.linalg.LinAlgError:
                P_pred_inv = np.linalg.pinv(self.predicted_covs[t + 1])
            
            J = self.filtered_covs[t] @ self.Phi.T @ P_pred_inv
            
            # Smoothed state: x_t^n = x_t^t + J_t * (x_{t+1}^n - x_{t+1}^t)
            x_smooth[t] = self.filtered_states[t] + J @ (x_smooth[t + 1] - self.predicted_states[t + 1])
            
            # Smoothed covariance: P_t^n = P_t^t + J_t * (P_{t+1}^n - P_{t+1}^t) * J_t'
            P_smooth[t] = self.filtered_covs[t] + J @ (P_smooth[t + 1] - self.predicted_covs[t + 1]) @ J.T
            
            # Ensure symmetric
            P_smooth[t] = (P_smooth[t] + P_smooth[t].T) / 2
            
            # Cross-covariance: P_{t+1,t}^n = P_{t+1}^n * J_t'
            P_cross[t + 1] = P_smooth[t + 1] @ J.T
        
        # Handle P_cross[0] (for initial state)
        # P_{1,0}^n needs special handling
        if n > 0:
            try:
                P0_pred_inv = np.linalg.inv(self.predicted_covs[0])
            except np.linalg.LinAlgError:
                P0_pred_inv = np.linalg.pinv(self.predicted_covs[0])
            J0 = self.Sigma0 @ self.Phi.T @ P0_pred_inv
            P_cross[0] = P_smooth[0] @ J0.T
        
        self.smoothed_states = x_smooth
        self.smoothed_covs = P_smooth
        self.smoothed_cross_covs = P_cross
        
        return x_smooth, P_smooth, P_cross
    
    def predict(self, steps: int = 1) -> Tuple[np.ndarray, np.ndarray]:
        """
        Forecast future states and observations.
        
        Parameters
        ----------
        steps : int
            Number of steps to forecast ahead
        
        Returns
        -------
        state_forecast : np.ndarray
            Forecasted states, shape (steps, p)
        obs_forecast : np.ndarray
            Forecasted observations, shape (steps, q)
        """
        if self.filtered_states is None:
            raise ValueError("Must run filter() before predict()")
        
        p, q = self.state_dim, self.obs_dim
        
        # Start from last filtered state
        x_last = self.filtered_states[-1].reshape(-1, 1)
        P_last = self.filtered_covs[-1]
        
        state_forecast = np.zeros((steps, p))
        obs_forecast = np.zeros((steps, q))
        state_cov_forecast = np.zeros((steps, p, p))
        obs_cov_forecast = np.zeros((steps, q, q))
        
        x_curr = x_last
        P_curr = P_last
        
        for h in range(steps):
            # State forecast: x_{t+h|t} = Φ^h * x_t^t
            x_curr = self.Phi @ x_curr
            P_curr = self.Phi @ P_curr @ self.Phi.T + self.Q
            
            state_forecast[h] = x_curr.flatten()
            state_cov_forecast[h] = P_curr
            
            # Observation forecast: y_{t+h|t} = A * x_{t+h|t}
            obs_forecast[h] = (self.A @ x_curr).flatten()
            obs_cov_forecast[h] = self.A @ P_curr @ self.A.T + self.R
        
        return state_forecast, obs_forecast
    
    def one_step_forecast(self) -> np.ndarray:
        """
        Get one-step-ahead forecasts y_{t|t-1} for all t.
        
        Returns
        -------
        forecast : np.ndarray
            One-step-ahead forecasts, shape (n, q)
        """
        if self.predicted_states is None:
            raise ValueError("Must run filter() first")
        
        # y_{t|t-1} = A * x_t^{t-1}
        forecasts = np.zeros((len(self.predicted_states), self.obs_dim))
        for t in range(len(self.predicted_states)):
            forecasts[t] = (self.A @ self.predicted_states[t].reshape(-1, 1)).flatten()
        
        return forecasts