import pandas as pd
import numpy as np
import datetime
from typing import Union, Dict
from technical import _ema, _rsi, _atr, _mfi, _fisher

from inference import InferencePipeline

class RegimeAlphaStrategy:
    def __init__(
        self,
        model_path: str,
        params: dict = None,
        max_history: int = 300,
        price_col: str = "close_filtered"
    ):
        """
        Initializes the streaming strategy wrapper.
        Combines regime prediction (VotingModel/Kalman Filter) with regime_strategy_2 logic.
        """
        if params is None:
            params = {}
            
        self.params = params
        self.price_col = price_col
        
        # Initialize internal streaming ML pipeline
        self.pipeline = InferencePipeline(
            model=model_path,
            max_history=max_history,
            price_col=price_col
        )
        
        # --- Config & Strategy Parameters ---
        # Z-Score
        self.threshold = params.get("threshold", 0.01)
        self.entry_z_long = params.get("entry_z_long", 1.0)
        self.entry_z_short = params.get("entry_z_short", -1.0)
        self.exit_z_long = params.get("exit_z_long", 0.2)
        self.lookback = params.get("lookback", 252)
        self.swing_threshold = params.get("swing_threshold", 0.05)
        
        # MA
        self.W1 = params.get('W1', 10)
        self.W2 = params.get('W2', 20)
        
        # Donchian
        self.donchian_window = params.get("donchian_window", 10)
        
        # MFI / Features
        self.t2 = params.get("t2", 13)
        self.t3 = params.get("t3", 81)
        
        # Entry / Exit multipliers
        self.donchian_break_pct = params.get("donchian_break_pct", 1.02)
        self.peak_min_ratio = params.get("peak_min_ratio", 0.95)
        self.donchian_z_max = params.get("donchian_z_max", 0.5)
        self.macd_long_ratio = params.get("macd_long_ratio", -0.03)
        self.golden_cross_confirm = params.get("golden_cross_confirm", 1.01)
        self.trough_break_pct = params.get("trough_break_pct", 1.05)
        self.lower_break_pct = params.get("lower_break_pct", 1.02)
        self.peak_near_ratio = params.get("peak_near_ratio", 0.99)
        self.short_sl_mult = params.get("short_sl_mult", 1.3)
        self.regime1_tp_mult = params.get("regime1_tp_mult", 2.0)
        self.macd_flip_ratio = params.get("macd_flip_ratio", -0.02)
        self.regime1_stop = params.get("regime1_stop", 0.03)
        
        # Hold-Bar Limits
        self.max_hold_regime1 = params.get("max_hold_regime1", 20)
        self.bars_since_peak_max = params.get('bars_since_peak_max', 10)
        
        # Regime block parameters
        self.regime_confirm_x = params.get("regime_confirm_x", 1.02)
        self.min_regime1_bars = params.get("min_regime1_bars", 5)
        self.regime1_fast_threshold = params.get("regime1_fast_threshold", 1.02)
        
        # Expiration (Assume we don't hold positions into Expiration days at 14:45)
        self.expiration_dates = set() # Optional list of dates where positions must clear at 14:45

        self.reset_state()

    def reset_state(self):
        """Resets the stateful variables inside the trading strategy tracking."""
        self.peak_p = np.nan
        self.trough_p = np.nan
        self.bars_since_peak = 0
        self.actual_regime = 0
        
        self.regime1_start_price = np.nan
        self.regime1_fast_start_price = np.nan
        self.in_regime1_block = False
        self.regime1_bar_count = 0
        
        self.entry_price = np.nan
        self.pos = 0
        self.prev_price = np.nan
        self.prev_ma_short = None
        self.prev_ma_long = None
        self.prev_regime = 0
        self.point_price = np.nan
        
        self.hold_bar = 0
        self.prev_pos = 0
        self.prev_long_profit = 0
        self.prev_short_profit = 0
        self.exit_price = 0
        
        # Custom Flags tracking
        self.long_by_short_profit = False
        self.short_by_donchian = False
        self.take_profit_by_donchian = False
        self.short_by_regime1 = False
        self.short_by_v = False
        
        self.bar_index_entry = 0
        self.current_bar_index = 0

    def get_trailing_value(self, col: str, window: int, agg: str):
        """Helper to get a trailing metric (min/max/mean/std) from the history DataFrame smoothly."""
        if len(self.pipeline.history) == 0:
            return np.nan
        series = self.pipeline.history[col].iloc[-window:]
        if len(series) < window and window >= self.lookback:
            return np.nan # Need sufficient history
            
        if agg == "mean": return series.mean()
        if agg == "std": return series.std(ddof=0)
        if agg == "min": return series.min()
        if agg == "max": return series.max()
        return np.nan

    def get_past_value(self, col: str, lookback_idx: int = 1):
        """Helper to retrieve array[n-lookback_idx] securely."""
        hist = self.pipeline.history
        if len(hist) > lookback_idx:
            return float(hist[col].iloc[-(lookback_idx + 1)])
        return np.nan

    def step(self, current_data: Union[pd.Series, dict]) -> int:
        """
        Process a single new candle, compute ML regime, calculate trailing math features,
        and manage the internal trading state logic from `regime_strategy_2`.
        
        Returns: 
            Position flag (`1`, `0`, or `-1`).
        """
        # 1. Pipeline ML Prediction - Compute Model Math smoothly
        regime = self.pipeline.inference(current_data)
        
        # Extract parsed objects
        row_time = pd.to_datetime(current_data.get('Date', current_data.name if isinstance(current_data, pd.Series) else None))
        price_i = float(current_data['Close'])
        
        # Ensure we have valid rolling initialization values
        if np.isnan(self.peak_p) or np.isnan(self.trough_p):
            self.peak_p = price_i
            self.trough_p = price_i
            
        hist = self.pipeline.history
        if len(hist) < 2:
            return 0 # Still initializing memory
            
        # 2. Extract Trailing Indicators (MFI, Z, MA, Donchian)
        # We know mfi_14 is available because pipeline computes add_features()
        # mfi_i = float(hist["mfi_14"].iloc[-1]) if "mfi_14" in hist.columns else 50.0
        
        if len(hist) >= 15:
            mfi_i = float(_mfi(hist, period=14).iloc[-1])
            if np.isnan(mfi_i):
                mfi_i = 50.0
        else:
            mfi_i = 50.0

        # Calculate trailing Z-score on 'price_col' if history permits
        y_hist = hist[self.price_col].astype(float)
        ma_z = y_hist.rolling(window=self.lookback, min_periods=max(self.lookback, 2)).mean().iloc[-1]
        sd_z = y_hist.rolling(window=self.lookback, min_periods=max(self.lookback, 2)).std(ddof=0).iloc[-1]
        z_i = (float(y_hist.iloc[-1]) - ma_z) / sd_z if sd_z and not np.isnan(sd_z) and sd_z > 0 else 0.0
        
        # Calculates MAs
        ma_short = self.get_trailing_value('Close', self.W1, 'mean')
        ma_long = self.get_trailing_value('Close', self.W2, 'mean')
        macd = (ma_short - ma_long) if (ma_short is not np.nan and ma_long is not np.nan) else 0.0
        
        # Donchian (calculated natively as min/max of previous N-1 points on price_col array)
        upper = self.get_trailing_value(self.price_col, self.donchian_window - 1, 'max')
        lower = self.get_trailing_value(self.price_col, self.donchian_window - 1, 'min')

        # 3. Peak / Trough update
        if price_i > self.peak_p:
            self.peak_p = price_i
            self.bars_since_peak = 0
        else:
            self.bars_since_peak += 1
            
        if price_i < self.trough_p:
            self.trough_p = price_i

        # Actual regime (swing-based) 
        if self.actual_regime >= 0 and price_i <= self.peak_p * (1 - self.swing_threshold):
            self.actual_regime = -1
            self.trough_p = price_i
        elif self.actual_regime <= 0 and price_i >= self.trough_p * (1 + self.swing_threshold):
            self.actual_regime = 1
            self.peak_p = price_i

        # Regime change point 
        if regime != self.prev_regime:
            self.point_price = price_i
            self.prev_regime = regime

        # Strictly-consecutive regime==1 block tracking 
        if regime == 1:
            if not self.in_regime1_block:
                self.regime1_start_price = price_i
                self.in_regime1_block = True
        else:
            self.in_regime1_block = False

        # --- 4. Trading State Machine Logic ---
        # Entry logic
        if self.pos == 0:
            if regime == 1 and z_i >= self.entry_z_long and mfi_i > self.t3:
                self.entry_price = price_i
                self.bar_index_entry = self.current_bar_index
                self.pos = 1
                self.long_by_short_profit = False

            elif regime == 1 and np.isfinite(self.point_price) and price_i > self.point_price * self.donchian_break_pct and price_i > self.peak_p * self.peak_min_ratio:
                self.pos = -1
                self.entry_price = price_i
                self.bar_index_entry = self.current_bar_index
                self.short_by_donchian = True

            elif regime == -1 and not np.isnan(self.point_price) and price_i == self.point_price and self.take_profit_by_donchian:
                self.pos = -1
                self.entry_price = price_i
                self.bar_index_entry = self.current_bar_index
                self.short_by_donchian = True

            elif z_i <= self.entry_z_short:
                if (macd / price_i) <= self.macd_long_ratio:
                    self.entry_price = price_i
                    self.bar_index_entry = self.current_bar_index
                    self.pos = 1
                    self.long_by_short_profit = True
                elif (self.prev_ma_short is not None and self.prev_ma_long is not None and
                      self.prev_ma_short <= self.prev_ma_long and ma_short > ma_long and
                      self.get_past_value(self.price_col, 2) > self.get_past_value(self.price_col, 1) * self.golden_cross_confirm):
                    self.entry_price = price_i
                    self.bar_index_entry = self.current_bar_index
                    self.pos = 1
                    self.long_by_short_profit = True
                elif mfi_i < self.t2:
                    self.entry_price = price_i
                    self.bar_index_entry = self.current_bar_index
                    self.pos = -1

            elif regime == -1 and not np.isnan(lower) and price_i < lower and self.actual_regime == 1 and self.prev_long_profit > 0:
                self.pos = -1
                self.bar_index_entry = self.current_bar_index
                self.entry_price = price_i

            elif self.prev_long_profit < 0 and not np.isnan(upper) and not np.isnan(lower) and price_i > upper and price_i > self.trough_p * self.trough_break_pct and price_i > lower * self.lower_break_pct:
                self.pos = -1
                self.bar_index_entry = self.current_bar_index
                self.entry_price = price_i

            elif self.prev_long_profit < 0 and self.bars_since_peak <= self.bars_since_peak_max and price_i > self.peak_p * self.peak_near_ratio and self.prev_ma_short is not None and self.prev_ma_long is not None and self.prev_ma_short >= self.prev_ma_long and ma_short < ma_long:
                self.pos = -1
                self.bar_index_entry = self.current_bar_index
                self.entry_price = price_i

            elif (regime == -1 and np.isfinite(self.regime1_start_price) and price_i > self.regime1_start_price * self.regime_confirm_x):
                self.pos = -1
                self.bar_index_entry = self.current_bar_index
                self.entry_price = price_i
                self.short_by_regime1 = True

            elif (regime == -1 and np.isfinite(self.regime1_fast_start_price) and self.regime1_bar_count <= self.min_regime1_bars and price_i > self.regime1_fast_start_price * self.regime1_fast_threshold):
                self.pos = -1
                self.bar_index_entry = self.current_bar_index
                self.entry_price = price_i
                self.short_by_regime1 = True
            
            elif self.prev_short_profit < -price_i * 0.04 and regime == -1:
                self.pos = -1
                self.bar_index_entry = self.current_bar_index
                self.entry_price = price_i

            elif self.prev_short_profit < -price_i * 0.02 and regime == -1 and price_i > self.exit_price * 0.99:
                self.pos = -1
                self.bar_index_entry = self.current_bar_index
                self.entry_price = price_i
                self.short_by_v = True

        # Exit long 
        elif self.pos == 1:
            bt_len = self.current_bar_index - self.bar_index_entry
            if self.long_by_short_profit:
                if price_i > self.entry_price * (1 + 7 * self.threshold) and abs(z_i) <= self.exit_z_long:
                    self.pos = 0
                    self.long_by_short_profit = False
                elif self.hold_bar >= 120:
                    self.pos = 0
                    self.long_by_short_profit = False
            else:
                if price_i > self.entry_price * (1 + 10 * self.threshold) and bt_len <= 240:
                    self.pos = -1
                    self.prev_long_profit = price_i - self.entry_price
                elif regime != 1 and abs(z_i) <= self.exit_z_long and price_i > self.entry_price * (1 + self.threshold):
                    self.pos = 0
                    self.prev_long_profit = price_i - self.entry_price
                elif price_i > self.entry_price * (1 + 7 * self.threshold) and bt_len <= 120:
                    self.pos = -1
                    self.prev_long_profit = price_i - self.entry_price
                elif regime != 1 and price_i < self.entry_price * (1 - self.threshold):
                    self.pos = 0
                    self.prev_long_profit = price_i - self.entry_price

        # Exit short 
        elif self.pos == -1:
            if self.short_by_v:
                if price_i > self.entry_price * 1.05:
                    self.pos = 0
                    self.short_by_v = False
                    self.prev_short_profit = self.entry_price - price_i
                elif price_i < self.entry_price * 0.93:
                    self.pos = 0
                    self.short_by_v = False
                    self.prev_short_profit = self.entry_price - price_i
            elif self.short_by_donchian:
                if price_i > self.entry_price * (1 + self.threshold) and abs(z_i) < self.donchian_z_max:
                    self.pos = 0
                    self.short_by_donchian = False
                    self.take_profit_by_donchian = False
                    self.prev_short_profit = self.entry_price - price_i
                elif price_i < self.entry_price * (1 - self.short_sl_mult * self.threshold):
                    self.take_profit_by_donchian = True
                    self.pos = 0
                    self.short_by_donchian = False
                    self.prev_short_profit = self.entry_price - price_i

            elif self.short_by_regime1:
                if regime == 1 and price_i < self.entry_price * (1 - self.regime1_tp_mult * self.threshold):
                    self.pos = 0
                    self.short_by_regime1 = False
                    self.prev_short_profit = self.entry_price - price_i
                elif price_i > self.entry_price * (1 + self.regime1_stop):
                    self.pos = 0
                    self.short_by_regime1 = False
                    self.prev_short_profit = self.entry_price - price_i
                elif self.hold_bar >= self.max_hold_regime1:
                    self.pos = 0
                    self.short_by_regime1 = False
                    self.prev_short_profit = self.entry_price - price_i
            else:
                if (macd / price_i) <= self.macd_flip_ratio:
                    self.entry_price = price_i
                    self.pos = 1
                    self.bar_index_entry = self.current_bar_index
                    self.long_by_short_profit = True
                    self.prev_short_profit = self.entry_price - price_i
                elif price_i > self.entry_price * (1 + self.threshold):
                    self.pos = 0
                    self.prev_short_profit = self.entry_price - price_i
                elif price_i < self.entry_price * (1 - self.short_sl_mult * self.threshold):
                    self.pos = 0
                    self.prev_short_profit = self.entry_price - price_i

        # Expiration logic
        if row_time and hasattr(row_time, 'time') and row_time.time() == datetime.time(14, 45):
            if self.pos != 0 and hasattr(row_time, 'date') and row_time.date() in self.expiration_dates:
                self.pos = 0

        # End-of-bar state updates 
        self.prev_price = price_i
        self.prev_ma_short = ma_short
        self.prev_ma_long = ma_long
        self.prev_regime = regime

        if regime == 1:
            if self.regime1_bar_count == 0:
                self.regime1_fast_start_price = price_i
            self.regime1_bar_count += 1
        else:
            self.regime1_bar_count = 0
        
        if self.pos != self.prev_pos:
            self.exit_price = price_i

        self.hold_bar = self.hold_bar + 1 if self.prev_pos == self.pos else 0
        self.prev_pos = self.pos

        self.current_bar_index += 1
        
        return self.pos
