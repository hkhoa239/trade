"""
Kalman Filter Forecaster with EM Algorithm for Parameter Estimation

This module implements a linear State Space Model using Kalman filtering to estimate 
future trading signals. The EM (Expectation-Maximization) algorithm is used to estimate 
initial parameters for the Kalman Filter, improving performance in signal estimation.

State-Space Model:
    State Equation:     x_t = Φ * x_{t-1} + w_t,    w_t ~ N_p(0, Q)
    Observation Equation: y_t = A_t * x_t + v_t,    v_t ~ N_q(0, R)

Where:
    - x_t: p-dimensional hidden/latent state vector
    - y_t: q-dimensional observation vector
    - Φ: p x p state transition matrix
    - A_t: q x p observation matrix
    - Q: p x p state noise covariance matrix
    - R: q x q observation noise covariance matrix
    - μ_0, Σ_0: initial state mean and covariance

References:
    [14] Kalman Filter theory
    [15] EM algorithm with Kalman Filter for parameter estimation

Author: Trading Strategy Implementation
"""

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
                                   float((innovation.T @ S_inv @ innovation).item()))
        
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


class KalmanFilterEM:
    """
    Kalman Filter with EM Algorithm for parameter estimation.
    
    This class implements the EM algorithm to estimate optimal parameters
    for the state-space model:
        State:       x_t = Φ * x_{t-1} + w_t,    w_t ~ N(0, Q)
        Observation: y_t = A * x_t + v_t,        v_t ~ N(0, R)
    
    The EM algorithm iteratively:
        E-step: Run Kalman smoother to compute expected sufficient statistics
        M-step: Update parameters to maximize expected log-likelihood
    
    Parameters
    ----------
    state_dim : int
        Dimension of state vector
    obs_dim : int
        Dimension of observation vector
    max_iter : int
        Maximum EM iterations
    tol : float
        Convergence tolerance for log-likelihood change
    verbose : bool
        Print progress during fitting
    """
    
    def __init__(
        self,
        state_dim: int = 1,
        obs_dim: int = 1,
        max_iter: int = 100,
        tol: float = 1e-6,
        verbose: bool = False
    ):
        self.state_dim = state_dim
        self.obs_dim = obs_dim
        self.max_iter = max_iter
        self.tol = tol
        self.verbose = verbose
        
        self.kf = None
        self.log_likelihoods = []
        self.converged = False
        self.n_iter = 0
    
    def _initialize_parameters(self, Y: np.ndarray) -> Dict[str, np.ndarray]:
        """
        Initialize parameters using simple heuristics.
        
        Parameters
        ----------
        Y : np.ndarray
            Observations, shape (n, q)
        
        Returns
        -------
        params : dict
            Initial parameter estimates
        """
        n, q = Y.shape
        p = self.state_dim
        
        # Initialize Phi as identity (random walk for states)
        Phi = 0.99 * np.eye(p)
        
        # Initialize A based on dimension relationship
        if q == p:
            A = np.eye(q, p)
        elif q > p:
            A = np.vstack([np.eye(p), np.zeros((q - p, p))])
        else:
            A = np.eye(q, p)
        
        # Initialize noise covariances based on data variance
        data_var = np.var(Y, axis=0)
        
        # Q: state noise (smaller than observation noise)
        Q = 0.01 * np.diag(np.ones(p) * np.mean(data_var))
        
        # R: observation noise
        R = 0.1 * np.diag(data_var)
        
        # Initial state mean and covariance
        mu0 = np.zeros((p, 1))
        if p <= q:
            mu0[:, 0] = Y[0, :p]
        else:
            mu0[:q, 0] = Y[0]
        
        Sigma0 = np.eye(p) * np.mean(data_var)
        
        return {
            'Phi': Phi,
            'A': A,
            'Q': Q,
            'R': R,
            'mu0': mu0,
            'Sigma0': Sigma0
        }
    
    def _e_step(self, Y: np.ndarray) -> Tuple[np.ndarray, ...]:
        """
        E-step: Run Kalman smoother and compute expected sufficient statistics.
        
        Computes F11, F10, F00 as defined in equations (22)-(24):
            F11 = Σ_{t=1}^n (x_t^n * x_t^n' + P_t^n)
            F10 = Σ_{t=1}^n (x_t^n * x_{t-1}^n' + P_{t,t-1}^n)
            F00 = Σ_{t=1}^n (x_{t-1}^n * x_{t-1}^n' + P_{t-1}^n)
        
        Parameters
        ----------
        Y : np.ndarray
            Observations
        
        Returns
        -------
        x_smooth : np.ndarray
            Smoothed states
        P_smooth : np.ndarray
            Smoothed covariances
        P_cross : np.ndarray
            Smoothed cross-covariances
        F11, F10, F00 : np.ndarray
            Expected sufficient statistics
        """
        # Run smoother
        x_smooth, P_smooth, P_cross = self.kf.smooth(Y)
        
        n = len(Y)
        p = self.state_dim
        
        # Initialize sufficient statistics
        F11 = np.zeros((p, p))  # Equation (22)
        F10 = np.zeros((p, p))  # Equation (23)
        F00 = np.zeros((p, p))  # Equation (24)
        
        for t in range(1, n):
            x_t = x_smooth[t].reshape(-1, 1)
            x_t1 = x_smooth[t - 1].reshape(-1, 1)
            
            # F11 = Σ (x_t^n * x_t^n' + P_t^n)
            F11 += x_t @ x_t.T + P_smooth[t]
            
            # F10 = Σ (x_t^n * x_{t-1}^n' + P_{t,t-1}^n)
            F10 += x_t @ x_t1.T + P_cross[t]
            
            # F00 = Σ (x_{t-1}^n * x_{t-1}^n' + P_{t-1}^n)
            F00 += x_t1 @ x_t1.T + P_smooth[t - 1]
        
        return x_smooth, P_smooth, P_cross, F11, F10, F00
    
    def _m_step(
        self, 
        Y: np.ndarray,
        x_smooth: np.ndarray,
        P_smooth: np.ndarray,
        F11: np.ndarray,
        F10: np.ndarray,
        F00: np.ndarray
    ) -> Dict[str, np.ndarray]:
        """
        M-step: Update parameters to maximize expected log-likelihood.
        
        Updates according to equations (25)-(29):
            Φ_j = F10 * F00^{-1}                    (Equation 25)
            Q_j = (F11 - F10 * F00^{-1} * F10') / n (Equation 26)
            R_j = Σ[(y_t - A*x_t^n)'(y_t - A*x_t^n) + A*P_t^n*A'] / n  (Equation 27)
            μ_0^j = x_0^n                           (Equation 28)
            Σ_0^j = P_0^n                           (Equation 29)
        
        Parameters
        ----------
        Y : np.ndarray
            Observations
        x_smooth : np.ndarray
            Smoothed states
        P_smooth : np.ndarray
            Smoothed covariances
        F11, F10, F00 : np.ndarray
            Sufficient statistics from E-step
        
        Returns
        -------
        params : dict
            Updated parameters
        """
        n = len(Y)
        p, q = self.state_dim, self.obs_dim
        
        # Φ_j = F10 * F00^{-1}  (Equation 25)
        try:
            F00_inv = np.linalg.inv(F00)
        except np.linalg.LinAlgError:
            F00_inv = np.linalg.pinv(F00)
        
        Phi_new = F10 @ F00_inv
        
        # Q_j = (F11 - F10 * F00^{-1} * F10') / n  (Equation 26)
        Q_new = (F11 - F10 @ F00_inv @ F10.T) / (n - 1)
        # Ensure Q is positive semi-definite and symmetric
        Q_new = (Q_new + Q_new.T) / 2
        eigvals = np.linalg.eigvalsh(Q_new)
        if np.any(eigvals < 0):
            Q_new = Q_new + (abs(min(eigvals)) + 1e-6) * np.eye(p)
        
        # R_j = Σ[(y_t - A*x_t^n)'(y_t - A*x_t^n) + A*P_t^n*A'] / n  (Equation 27)
        R_sum = np.zeros((q, q))
        A = self.kf.A
        for t in range(n):
            y_t = Y[t].reshape(-1, 1)
            x_t = x_smooth[t].reshape(-1, 1)
            residual = y_t - A @ x_t
            R_sum += residual @ residual.T + A @ P_smooth[t] @ A.T
        
        R_new = R_sum / n
        # Ensure R is positive semi-definite and symmetric
        R_new = (R_new + R_new.T) / 2
        eigvals = np.linalg.eigvalsh(R_new)
        if np.any(eigvals < 0):
            R_new = R_new + (abs(min(eigvals)) + 1e-6) * np.eye(q)
        
        # μ_0^j = x_0^n  (Equation 28)
        mu0_new = x_smooth[0].reshape(-1, 1)
        
        # Σ_0^j = P_0^n  (Equation 29)
        Sigma0_new = P_smooth[0]
        
        return {
            'Phi': Phi_new,
            'Q': Q_new,
            'R': R_new,
            'mu0': mu0_new,
            'Sigma0': Sigma0_new
        }
    
    def fit(
        self, 
        Y: np.ndarray,
        A: Optional[np.ndarray] = None
    ) -> 'KalmanFilterEM':
        """
        Fit the state-space model using EM algorithm.
        
        Parameters
        ----------
        Y : np.ndarray
            Observations, shape (n,) or (n, q)
        A : np.ndarray, optional
            Fixed observation matrix. If None, estimated from data.
        
        Returns
        -------
        self : KalmanFilterEM
            Fitted model
        """
        # Ensure Y is 2D
        if Y.ndim == 1:
            Y = Y.reshape(-1, 1)
        
        n, q = Y.shape
        p = self.state_dim
        
        # Initialize parameters
        params = self._initialize_parameters(Y)
        
        # Fix A if provided
        if A is not None:
            params['A'] = A
        
        # Create Kalman Filter with initial parameters
        self.kf = KalmanFilter(
            state_dim=p,
            obs_dim=q,
            **params
        )
        
        self.log_likelihoods = []
        prev_ll = -np.inf
        
        for iteration in range(self.max_iter):
            # E-step: Run smoother and compute sufficient statistics
            x_smooth, P_smooth, P_cross, F11, F10, F00 = self._e_step(Y)
            
            # Store log-likelihood
            current_ll = self.kf.log_likelihood
            self.log_likelihoods.append(current_ll)
            
            if self.verbose:
                print(f"Iteration {iteration + 1}: Log-likelihood = {current_ll:.6f}")
            
            # Check convergence
            if abs(current_ll - prev_ll) < self.tol:
                self.converged = True
                self.n_iter = iteration + 1
                if self.verbose:
                    print(f"Converged after {self.n_iter} iterations")
                break
            
            prev_ll = current_ll
            
            # M-step: Update parameters
            new_params = self._m_step(Y, x_smooth, P_smooth, F11, F10, F00)
            
            # Keep A fixed if provided
            if A is not None:
                new_params['A'] = A
            else:
                new_params['A'] = self.kf.A
            
            # Update Kalman Filter with new parameters
            self.kf = KalmanFilter(
                state_dim=p,
                obs_dim=q,
                **new_params
            )
        
        if not self.converged:
            self.n_iter = self.max_iter
            if self.verbose:
                warnings.warn(f"EM did not converge after {self.max_iter} iterations")
        
        # Final filter pass with optimized parameters
        self.kf.filter(Y)
        
        return self
    
    def get_params(self) -> Dict[str, np.ndarray]:
        """Get estimated parameters."""
        if self.kf is None:
            raise ValueError("Model not fitted. Call fit() first.")
        
        return {
            'Phi': self.kf.Phi,
            'A': self.kf.A,
            'Q': self.kf.Q,
            'R': self.kf.R,
            'mu0': self.kf.mu0,
            'Sigma0': self.kf.Sigma0
        }
    
    def predict(self, steps: int = 1) -> np.ndarray:
        """Forecast future observations."""
        if self.kf is None:
            raise ValueError("Model not fitted. Call fit() first.")
        
        _, obs_forecast = self.kf.predict(steps)
        return obs_forecast
    
    def one_step_forecast(self) -> np.ndarray:
        """Get one-step-ahead forecasts."""
        if self.kf is None:
            raise ValueError("Model not fitted. Call fit() first.")
        
        return self.kf.one_step_forecast()


class KalmanForecaster:
    """
    Kalman Filter-based forecaster for trading signals.
    
    This class provides a high-level interface for using Kalman Filter
    with EM parameter estimation to forecast price movements and generate
    trading signals.
    
    Trading Strategy:
        - Long position: if predicted price for tomorrow > today's price
        - Short position: if predicted price for tomorrow < today's price
        - Close position the next day
    
    Parameters
    ----------
    state_dim : int
        Dimension of hidden state (default: 2 for level + trend)
    em_iterations : int
        Maximum EM iterations for parameter estimation
    em_tol : float
        Convergence tolerance for EM
    smoothing : float
        Smoothing factor (default: 1.0). Higher values = smoother predictions.
        - smoothing > 1: increases R (observation noise), trusts model more
        - smoothing < 1: decreases R, trusts observations more
        - smoothing = 1: use EM-estimated R as-is
        Recommended range: 0.1 to 100
    verbose : bool
        Print progress
    
    Example
    -------
    >>> forecaster = KalmanForecaster(state_dim=2, smoothing=10)
    >>> forecaster.fit(prices_train)
    >>> predictions, signals = forecaster.predict(prices_test)
    """
    
    def __init__(
        self,
        state_dim: int = 2,
        em_iterations: int = 50,
        em_tol: float = 1e-6,
        smoothing: float = 1.0,
        verbose: bool = False
    ):
        self.state_dim = state_dim
        self.em_iterations = em_iterations
        self.em_tol = em_tol
        self.smoothing = smoothing
        self.verbose = verbose
        
        self.model = None
        self.fitted = False
        self._last_state = None
        self._last_cov = None
    
    def _create_observation_matrix(self) -> np.ndarray:
        """
        Create observation matrix A for local level + trend model.
        
        For state x = [level, trend]', observation is y = level = [1, 0] * x
        """
        A = np.zeros((1, self.state_dim))
        A[0, 0] = 1.0  # Observe only the level component
        return A
    
    def fit(
        self, 
        y: Union[np.ndarray, pd.Series],
        prices: Optional[Union[np.ndarray, pd.Series]] = None
    ) -> 'KalmanForecaster':
        """
        Fit the Kalman Filter model using EM algorithm.
        
        Parameters
        ----------
        y : array-like
            Training observations (e.g., prices or returns)
        prices : array-like, optional
            Original prices if y is transformed (for reference)
        
        Returns
        -------
        self : KalmanForecaster
        """
        # Convert to numpy array
        if isinstance(y, pd.Series):
            y = y.values
        y = np.asarray(y).flatten()
        
        # Create observation matrix
        A = self._create_observation_matrix()
        
        # Initialize and fit EM model
        self.model = KalmanFilterEM(
            state_dim=self.state_dim,
            obs_dim=1,
            max_iter=self.em_iterations,
            tol=self.em_tol,
            verbose=self.verbose
        )
        
        self.model.fit(y, A=A)
        self.fitted = True
        
        # Store last state for online updates
        self._last_state = self.model.kf.filtered_states[-1]
        self._last_cov = self.model.kf.filtered_covs[-1]
        
        return self
    
    def predict(
        self,
        y: Union[np.ndarray, pd.Series],
        return_signals: bool = True
    ) -> Tuple[np.ndarray, Optional[np.ndarray]]:
        """
        Generate predictions and trading signals for test data.
        
        This implements online Kalman filtering where we update
        state estimates as new observations arrive.
        
        Parameters
        ----------
        y : array-like
            Test observations
        return_signals : bool
            If True, return trading signals based on predictions
        
        Returns
        -------
        predictions : np.ndarray
            One-step-ahead predictions
        signals : np.ndarray or None
            Trading signals: 1 (long), -1 (short), 0 (hold)
        """
        if not self.fitted:
            raise ValueError("Model not fitted. Call fit() first.")
        
        if isinstance(y, pd.Series):
            y = y.values
        y = np.asarray(y).flatten()
        
        n = len(y)
        predictions = np.zeros(n)
        
        # Get model parameters
        Phi = self.model.kf.Phi
        A = self.model.kf.A
        Q = self.model.kf.Q
        R = self.model.kf.R
        
        # Apply smoothing factor to R
        # Higher smoothing = higher R = trust model more = smoother predictions
        R_smoothed = R * self.smoothing
        
        # Initialize with last state from training
        x_curr = self._last_state.reshape(-1, 1)
        P_curr = self._last_cov
        
        for t in range(n):
            # Prediction step
            x_pred = Phi @ x_curr
            P_pred = Phi @ P_curr @ Phi.T + Q
            
            # One-step-ahead forecast (before seeing y_t)
            y_pred = float(A @ x_pred)
            predictions[t] = y_pred
            
            # Update step with actual observation
            y_t = y[t]
            innovation = y_t - y_pred
            S = A @ P_pred @ A.T + R_smoothed
            
            try:
                K = P_pred @ A.T @ np.linalg.inv(S)
            except np.linalg.LinAlgError:
                K = P_pred @ A.T @ np.linalg.pinv(S)
            
            x_curr = x_pred + K * innovation
            P_curr = (np.eye(self.state_dim) - K @ A) @ P_pred
        
        # Generate trading signals if requested
        signals = None
        if return_signals:
            signals = np.zeros(n, dtype=int)
            for t in range(n - 1):
                # Compare prediction for next period with current price
                if t < n - 1:
                    # If we predict price will go up, go long
                    if predictions[t + 1] > y[t]:
                        signals[t] = 1
                    # If we predict price will go down, go short
                    else:
                        signals[t] = -1
            # Last signal - use direction of last prediction vs actual
            signals[-1] = signals[-2] if n > 1 else 0
        
        return predictions, signals
    
    def calculate_pnl(
        self,
        prices: Union[np.ndarray, pd.Series],
        signals: np.ndarray,
        fee_per_share: float = 0.0
    ) -> Dict[str, float]:
        """
        Calculate profit and loss from trading signals.
        
        Strategy:
            - Long: profit when price goes up
            - Short: profit when price goes down
            - Position is closed the next period
        
        Parameters
        ----------
        prices : array-like
            Actual prices
        signals : np.ndarray
            Trading signals (1 for long, -1 for short)
        fee_per_share : float
            Transaction cost per share traded
        
        Returns
        -------
        results : dict
            PnL metrics including total profit, number of trades, etc.
        """
        if isinstance(prices, pd.Series):
            prices = prices.values
        prices = np.asarray(prices).flatten()
        
        n = len(prices)
        
        # Calculate price changes
        price_changes = np.diff(prices)
        
        # Calculate PnL: position at t-1 * price change at t
        # signals[t] determines position at end of period t
        pnl = np.zeros(n)
        for t in range(1, n):
            pnl[t] = signals[t - 1] * price_changes[t - 1]
        
        # Transaction costs (when position changes)
        position_changes = np.abs(np.diff(np.concatenate([[0], signals])))
        transaction_costs = position_changes * fee_per_share
        
        pnl_after_fees = pnl - transaction_costs
        cumulative_pnl = np.cumsum(pnl_after_fees)
        
        # Calculate metrics
        total_pnl = cumulative_pnl[-1]
        num_trades = np.sum(position_changes > 0)
        winning_trades = np.sum(pnl[1:] > 0)
        losing_trades = np.sum(pnl[1:] < 0)
        win_rate = winning_trades / max(1, winning_trades + losing_trades)
        
        return {
            'total_pnl': total_pnl,
            'total_pnl_per_share': total_pnl / n,
            'cumulative_pnl': cumulative_pnl,
            'num_trades': num_trades,
            'winning_trades': winning_trades,
            'losing_trades': losing_trades,
            'win_rate': win_rate,
            'total_fees': np.sum(transaction_costs),
            'pnl_per_trade': pnl_after_fees
        }


def kalman_forecast(
    train_data: Union[np.ndarray, pd.Series],
    test_data: Union[np.ndarray, pd.Series],
    state_dim: int = 2,
    em_iterations: int = 50,
    verbose: bool = False
) -> Tuple[np.ndarray, np.ndarray, Dict[str, float]]:
    """
    Convenience function for Kalman Filter forecasting.
    
    Parameters
    ----------
    train_data : array-like
        Training data (prices)
    test_data : array-like
        Test data (prices)
    state_dim : int
        State dimension (default: 2 for level + trend)
    em_iterations : int
        Maximum EM iterations
    verbose : bool
        Print progress
    
    Returns
    -------
    predictions : np.ndarray
        One-step-ahead predictions
    signals : np.ndarray
        Trading signals
    metrics : dict
        Performance metrics
    """
    forecaster = KalmanForecaster(
        state_dim=state_dim,
        em_iterations=em_iterations,
        verbose=verbose
    )
    
    # Fit on training data
    forecaster.fit(train_data)
    
    # Predict on test data
    predictions, signals = forecaster.predict(test_data)
    
    # Calculate PnL
    metrics = forecaster.calculate_pnl(test_data, signals)
    
    return predictions, signals, metrics


# ========================== EXAMPLE USAGE ==========================

if __name__ == "__main__":
    import matplotlib.pyplot as plt
    
    # Generate synthetic data for testing
    np.random.seed(42)
    n = 500
    
    # True state-space model
    true_phi = 0.99
    true_q = 0.01
    true_r = 0.05
    
    # Generate hidden states (random walk with drift)
    states = np.zeros(n)
    states[0] = 100
    for t in range(1, n):
        states[t] = true_phi * states[t-1] + np.random.normal(0, np.sqrt(true_q))
    
    # Generate observations
    observations = states + np.random.normal(0, np.sqrt(true_r), n)
    
    # Split into train/test
    train_size = int(0.7 * n)
    train_data = observations[:train_size]
    test_data = observations[train_size:]
    
    print("=" * 60)
    print("KALMAN FILTER FORECASTER - DEMO")
    print("=" * 60)
    
    # Method 1: Using the convenience function
    print("\n1. Using convenience function:")
    predictions, signals, metrics = kalman_forecast(
        train_data, test_data, 
        state_dim=2,
        em_iterations=50,
        verbose=True
    )
    
    print(f"\nResults:")
    print(f"  Total PnL: {metrics['total_pnl']:.4f}")
    print(f"  PnL per share: {metrics['total_pnl_per_share']:.4f}")
    print(f"  Win rate: {metrics['win_rate']:.2%}")
    print(f"  Number of trades: {metrics['num_trades']}")
    
    # Method 2: Using the KalmanForecaster class directly
    print("\n2. Using KalmanForecaster class:")
    forecaster = KalmanForecaster(state_dim=2, em_iterations=50, verbose=False)
    forecaster.fit(train_data)
    preds, sigs = forecaster.predict(test_data)
    pnl_results = forecaster.calculate_pnl(test_data, sigs)
    
    print(f"  Total PnL: {pnl_results['total_pnl']:.4f}")
    
    # Method 3: Low-level Kalman Filter with EM
    print("\n3. Using low-level KalmanFilterEM:")
    em_model = KalmanFilterEM(state_dim=1, obs_dim=1, max_iter=50, verbose=False)
    em_model.fit(train_data)
    params = em_model.get_params()
    print(f"  Estimated Phi: {params['Phi'][0,0]:.4f} (true: {true_phi})")
    print(f"  Estimated Q: {params['Q'][0,0]:.6f} (true: {true_q})")
    print(f"  Estimated R: {params['R'][0,0]:.6f} (true: {true_r})")
    
    # Plot results
    fig, axes = plt.subplots(3, 1, figsize=(14, 10))
    
    # Plot 1: Actual vs Predicted
    ax1 = axes[0]
    ax1.plot(test_data, 'g-', label='Actual', alpha=0.7, linewidth=1)
    ax1.plot(predictions, 'r--', label='Predicted', alpha=0.7, linewidth=1)
    ax1.set_title('Kalman Filter: Actual vs Predicted Prices')
    ax1.set_xlabel('Time')
    ax1.set_ylabel('Price')
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    
    # Plot 2: Trading Signals
    ax2 = axes[1]
    ax2.step(range(len(signals)), signals, 'b-', where='post', linewidth=1)
    ax2.fill_between(range(len(signals)), signals, 0, 
                     where=(np.array(signals) > 0), step='post', color='green', alpha=0.3, label='Long')
    ax2.fill_between(range(len(signals)), signals, 0,
                     where=(np.array(signals) < 0), step='post', color='red', alpha=0.3, label='Short')
    ax2.set_title('Trading Signals')
    ax2.set_xlabel('Time')
    ax2.set_ylabel('Signal')
    ax2.set_ylim(-1.5, 1.5)
    ax2.legend()
    ax2.grid(True, alpha=0.3)
    
    # Plot 3: Cumulative PnL
    ax3 = axes[2]
    ax3.plot(metrics['cumulative_pnl'], 'b-', linewidth=1.5)
    ax3.axhline(y=0, color='gray', linestyle='--', alpha=0.5)
    ax3.fill_between(range(len(metrics['cumulative_pnl'])), metrics['cumulative_pnl'], 0,
                     where=(metrics['cumulative_pnl'] >= 0), color='green', alpha=0.3)
    ax3.fill_between(range(len(metrics['cumulative_pnl'])), metrics['cumulative_pnl'], 0,
                     where=(metrics['cumulative_pnl'] < 0), color='red', alpha=0.3)
    ax3.set_title('Cumulative PnL')
    ax3.set_xlabel('Time')
    ax3.set_ylabel('PnL')
    ax3.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('kalman_filter_demo.png', dpi=150, bbox_inches='tight')
    plt.show()
    
    print("\n" + "=" * 60)
    print("Demo completed. Plot saved as 'kalman_filter_demo.png'")
    print("=" * 60)
