import pandas as pd
import numpy as np
from typing import Union, Dict, Any, Optional

from voting_model import VotingModel
from regime import add_features
from kalman_filter import KalmanFilter

class InferencePipeline:
    def __init__(
        self, 
        model: Union[VotingModel, str],
        max_history: int = 300,
        price_col: str = "close_filtered",
        feature_cols: Optional[list] = None
    ):
        """
        Initialize the InferencePipeline.
        
        Args:
            model: A loaded VotingModel instance, or a string path to a saved model pickle.
            max_history: The maximum number of historical candles to retain for indicator calculations.
                       (At least ~100 to ensure EWMA-based indicators like RSI converge properly).
            price_col: The name of the filtered price column used by the model features.
            feature_cols: The list of feature columns expected by the model. 
                          If None, attempts to extract from the loaded model.
        """
        if isinstance(model, str):
            self.model = VotingModel.load(model)
        else:
            self.model = model
            
        self.max_history = max_history
        self.price_col = price_col
        self.history = pd.DataFrame()
        
        # Initialize internal Kalman Filter state
        self.kf = KalmanFilter(
            state_dim=1,
            obs_dim=1,
            Phi=np.eye(1),
            A=np.eye(1),
            Q=np.array([[0.01]]),  # default process_noise
            R=np.array([[0.1]]),   # default observation_noise
            mu0=np.zeros((1, 1)),
            Sigma0=np.eye(1),
        )
        self.kf_x = None
        self.kf_P = None
        
        if feature_cols:
            self.feature_cols = feature_cols
        elif hasattr(self.model, '_feature_names') and self.model._feature_names is not None:
            self.feature_cols = self.model._feature_names
        else:
            # Fallback based on typical trained models
            self.feature_cols = ["logret_1", "rsi_14", "mfi_14"]
            
    def inference(self, current_data: Union[pd.Series, dict]) -> int:
        """
        Process a single new candle, update history, and predict the regime.
        
        Args:
            current_data: A pandas Series or dictionary containing tracking for the current bar:
                Should include 'Date' (or be named index), 'Open', 'High', 'Low', 'Close', 'Volume'
                
        Returns:
            The predicted regime label directly as an integer (e.g. -1, 0, or 1).
        """
        # Convert input to a single-row DataFrame
        if isinstance(current_data, dict):
            row_df = pd.DataFrame([current_data])
        else:
            row_df = current_data.to_frame().T
            
        # Ensure we properly set the DateTime index if 'Date' exists as a column
        if 'Date' in row_df.columns:
            row_df['Date'] = pd.to_datetime(row_df['Date'])
            row_df = row_df.set_index('Date')
        else:
            # If no 'Date' column, ensure the index is datetime if it's already set 
            if not isinstance(row_df.index, pd.DatetimeIndex):
                try:
                    row_df.index = pd.to_datetime(row_df.index)
                except:
                    pass
        
        # 2. Update Kalman Filter State
        current_close = float(row_df["Close"].iloc[0])
        
        if self.kf_x is None:
            # First observation initialization
            self.kf.mu0 = np.array([[current_close]])
            self.kf_x = self.kf.mu0
            self.kf_P = self.kf.Sigma0
            filtered_price = current_close
        else:
            # O(1) step update
            self.kf_x, self.kf_P = self.kf.step(current_close, self.kf_x, self.kf_P)
            filtered_price = float(self.kf_x.flatten()[0])
            
        row_df[self.price_col] = filtered_price
        
        # 3. Update rolling history
        if self.history.empty:
            self.history = row_df
        else:
            # Append new row
            self.history = pd.concat([self.history, row_df])
            
            # Trim to max_history bound memory and execution time
            if len(self.history) > self.max_history:
                self.history = self.history.iloc[-self.max_history:]
                
        # We need sufficient history to compute indicators; if < 2, just return 0 (neutral) early
        if len(self.history) < 2:
            return 0
            
        # 4. Recompute indicators over the historical window
        work_df = self.history.copy()
        
        # Apply Technical Indicators
        work_df = add_features(work_df, price_col=self.price_col)
        
        # 5. Extract features for model prediction on the latest row
        latest_features = work_df.iloc[[-1]][self.feature_cols].copy()
        
        # Fill NaNs that may occur during early warm-up periods
        if latest_features.isna().any(axis=None):
            latest_features = latest_features.ffill(axis=1).fillna(0)
            
        # 6. Predict Regime
        predicted_regime = self.model.predict(latest_features)[0]
        
        return int(predicted_regime)
