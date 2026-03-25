"""
Technical Indicators Calculator
Reads data from data1mins.csv, optionally resamples to specified frequency,
calculates all indicators, adds flags, and saves to CSV.

Usage:
    # From command line:
    python technical.py              # Process 1-minute data (no resampling)
    python technical.py 3Min         # Resample to 3-minute data
    python technical.py 5Min         # Resample to 5-minute data
    python technical.py 15Min        # Resample to 15-minute data
    
    # From Python:
    from technical import main
    df = main()                      # Process 1-minute data
    df = main(freq_sample='5Min')    # Resample to 5-minute data
    df = main(freq_sample='3Min')    # Resample to 3-minute data

Output files:
    - data1mins_with_indicators.csv  (if no resampling)
    - data3mins_with_indicators.csv  (if freq_sample='3Min')
    - data5mins_with_indicators.csv  (if freq_sample='5Min')
"""

import pandas as pd
import numpy as np
from ta.momentum import RSIIndicator, StochasticOscillator, ROCIndicator, WilliamsRIndicator
from ta.trend import MACD, CCIIndicator, ADXIndicator, EMAIndicator, SMAIndicator
from ta.volatility import BollingerBands, AverageTrueRange
from ta.volume import MFIIndicator, OnBalanceVolumeIndicator, VolumeWeightedAveragePrice
from scipy.signal import butter, lfilter


def lowpass_filter(signal, ratio):
    """Low-pass filter for noise reduction"""
    b, a = butter(1, ratio, btype='low', analog=False)
    filtered_signal = lfilter(b, a, signal)
    return filtered_signal


def create_price_direction_flag(data, threshold=0.1, column='Price_Change_Pct'):
    """
    Create a price direction flag based on threshold.
    
    Parameters:
    - data: DataFrame with price change percentage column
    - threshold: The threshold value (default: 0.1%)
    - column: The column to use for comparison (default: 'Price_Change_Pct')
    
    Returns:
    - Series with values: 1 (up), 0 (neutral), -1 (down)
    
    Logic:
    - If change_pct >= threshold: 1 (bullish/up move)
    - If -threshold < change_pct < threshold: 0 (neutral/sideways)
    - If change_pct <= -threshold: -1 (bearish/down move)
    """
    return np.where(
        data[column] >= threshold, 1,
        np.where(data[column] <= -threshold, -1, 0)
    )


def calculate_fisher_transform(data, period=10):
    """Calculate Fisher Transform indicator"""
    hl2 = (data['High'] + data['Low']) / 2
    highest_high = hl2.rolling(window=period).max()
    lowest_low = hl2.rolling(window=period).min()
    
    raw_value = 2 * ((hl2 - lowest_low) / (highest_high - lowest_low + 1e-10)) - 1
    raw_value = raw_value.clip(-0.999, 0.999)
    
    smoothed_value = raw_value.ewm(span=5, adjust=False).mean()
    smoothed_value = smoothed_value.clip(-0.999, 0.999)
    
    fisher = 0.5 * np.log((1 + smoothed_value) / (1 - smoothed_value))
    fisher_signal = fisher.shift(1)
    
    return fisher, fisher_signal


def calculate_supertrend(data, period=10, multiplier=3.0):
    """Calculate Supertrend indicator"""
    hl2 = (data['High'] + data['Low']) / 2
    atr = AverageTrueRange(high=data['High'], low=data['Low'], close=data['Close'], window=period).average_true_range()
    
    upper_band = hl2 + (multiplier * atr)
    lower_band = hl2 - (multiplier * atr)
    
    supertrend = pd.Series(index=data.index, dtype=float)
    direction = pd.Series(index=data.index, dtype=int)
    
    for i in range(1, len(data)):
        if data['Close'].iloc[i] > upper_band.iloc[i-1]:
            supertrend.iloc[i] = lower_band.iloc[i]
            direction.iloc[i] = 1  # Bullish
        elif data['Close'].iloc[i] < lower_band.iloc[i-1]:
            supertrend.iloc[i] = upper_band.iloc[i]
            direction.iloc[i] = -1  # Bearish
        else:
            if pd.notna(supertrend.iloc[i-1]):
                if supertrend.iloc[i-1] == lower_band.iloc[i-1]:
                    supertrend.iloc[i] = max(lower_band.iloc[i], supertrend.iloc[i-1])
                    direction.iloc[i] = 1
                else:
                    supertrend.iloc[i] = min(upper_band.iloc[i], supertrend.iloc[i-1])
                    direction.iloc[i] = -1
            else:
                supertrend.iloc[i] = lower_band.iloc[i]
                direction.iloc[i] = 1
    
    return supertrend, direction


def calculate_pivot_points(data):
    """Calculate Fibonacci Pivot Points"""
    data['DateOnly'] = data['Date'].dt.date
    
    daily_data = data.groupby('DateOnly').agg({
        'High': 'max',
        'Low': 'min',
        'Close': 'last'
    }).shift(1)
    
    data['Prev_High'] = data['DateOnly'].map(daily_data['High'])
    data['Prev_Low'] = data['DateOnly'].map(daily_data['Low'])
    data['Prev_Close'] = data['DateOnly'].map(daily_data['Close'])
    
    data['Pivot'] = (data['Prev_High'] + data['Prev_Low'] + data['Prev_Close']) / 3
    data['Range'] = data['Prev_High'] - data['Prev_Low']
    
    # Fibonacci levels
    data['R1'] = data['Pivot'] + (0.382 * data['Range'])
    data['R2'] = data['Pivot'] + (0.618 * data['Range'])
    data['R3'] = data['Pivot'] + (1.000 * data['Range'])
    data['S1'] = data['Pivot'] - (0.382 * data['Range'])
    data['S2'] = data['Pivot'] - (0.618 * data['Range'])
    data['S3'] = data['Pivot'] - (1.000 * data['Range'])
    
    # Clean up temporary columns
    data.drop(columns=['DateOnly', 'Prev_High', 'Prev_Low', 'Prev_Close', 'Range'], inplace=True)
    
    return data


def calculate_all_indicators(data, lowpass_ratio=0.75):
    """
    Calculate all technical indicators and add flags to the dataframe
    
    Parameters:
    - data: DataFrame with Date, Open, High, Low, Close, Volume columns
    - lowpass_ratio: Ratio for lowpass filter (default: 0.75)
    
    Returns:
    - DataFrame with all indicators and flags
    """
    print("Calculating technical indicators...")
    
    # Create a copy to avoid modifying original data
    df = data.copy()
    
    # Apply lowpass filter for noise reduction
    df['Close_Filtered'] = pd.Series(lowpass_filter(df['Close'].values, lowpass_ratio))
    
    # ==================== Moving Averages ====================
    print("  - Moving Averages...")
    df['SMA_5'] = SMAIndicator(close=df['Close'], window=5).sma_indicator()
    df['SMA_10'] = SMAIndicator(close=df['Close'], window=10).sma_indicator()
    df['SMA_20'] = SMAIndicator(close=df['Close'], window=20).sma_indicator()
    df['SMA_50'] = SMAIndicator(close=df['Close'], window=50).sma_indicator()
    df['SMA_200'] = SMAIndicator(close=df['Close'], window=200).sma_indicator()
    
    df['EMA_5'] = EMAIndicator(close=df['Close'], window=5).ema_indicator()
    df['EMA_10'] = EMAIndicator(close=df['Close'], window=10).ema_indicator()
    df['EMA_20'] = EMAIndicator(close=df['Close'], window=20).ema_indicator()
    df['EMA_50'] = EMAIndicator(close=df['Close'], window=50).ema_indicator()
    
    # ==================== RSI ====================
    print("  - RSI...")
    df['RSI_7'] = RSIIndicator(close=df['Close'], window=7).rsi()
    df['RSI_14'] = RSIIndicator(close=df['Close'], window=14).rsi()
    df['RSI_21'] = RSIIndicator(close=df['Close'], window=21).rsi()
    
    # ==================== MACD ====================
    print("  - MACD...")
    macd = MACD(close=df['Close'], window_slow=26, window_fast=12, window_sign=9)
    df['MACD'] = macd.macd()
    df['MACD_Signal'] = macd.macd_signal()
    df['MACD_Histogram'] = macd.macd_diff()
    
    # ==================== Bollinger Bands ====================
    print("  - Bollinger Bands...")
    bb = BollingerBands(close=df['Close'], window=20, window_dev=2)
    df['BB_Upper'] = bb.bollinger_hband()
    df['BB_Middle'] = bb.bollinger_mavg()
    df['BB_Lower'] = bb.bollinger_lband()
    df['BB_Width'] = bb.bollinger_wband()
    df['BB_Percent'] = bb.bollinger_pband()
    
    # ==================== Stochastic ====================
    print("  - Stochastic...")
    stoch = StochasticOscillator(high=df['High'], low=df['Low'], close=df['Close'], window=14, smooth_window=3)
    df['Stoch_K'] = stoch.stoch()
    df['Stoch_D'] = stoch.stoch_signal()
    
    # ==================== CCI ====================
    print("  - CCI...")
    df['CCI_14'] = CCIIndicator(high=df['High'], low=df['Low'], close=df['Close'], window=14).cci()
    df['CCI_20'] = CCIIndicator(high=df['High'], low=df['Low'], close=df['Close'], window=20).cci()
    
    # ==================== ADX ====================
    print("  - ADX...")
    adx = ADXIndicator(high=df['High'], low=df['Low'], close=df['Close'], window=14)
    df['ADX'] = adx.adx()
    df['ADX_Pos'] = adx.adx_pos()  # +DI
    df['ADX_Neg'] = adx.adx_neg()  # -DI
    
    # ==================== ATR ====================
    print("  - ATR...")
    df['ATR_14'] = AverageTrueRange(high=df['High'], low=df['Low'], close=df['Close'], window=14).average_true_range()
    df['ATR_20'] = AverageTrueRange(high=df['High'], low=df['Low'], close=df['Close'], window=20).average_true_range()
    
    # ==================== MFI ====================
    print("  - MFI...")
    df['MFI_14'] = MFIIndicator(high=df['High'], low=df['Low'], close=df['Close'], volume=df['Volume'], window=14).money_flow_index()
    df['MFI_20'] = MFIIndicator(high=df['High'], low=df['Low'], close=df['Close'], volume=df['Volume'], window=20).money_flow_index()
    
    # ==================== OBV ====================
    print("  - OBV...")
    df['OBV'] = OnBalanceVolumeIndicator(close=df['Close'], volume=df['Volume']).on_balance_volume()
    
    # ==================== Williams %R ====================
    print("  - Williams %R...")
    df['Williams_R'] = WilliamsRIndicator(high=df['High'], low=df['Low'], close=df['Close'], lbp=14).williams_r()
    
    # ==================== ROC ====================
    print("  - ROC...")
    df['ROC_10'] = ROCIndicator(close=df['Close'], window=10).roc()
    df['ROC_20'] = ROCIndicator(close=df['Close'], window=20).roc()
    
    # ==================== Fisher Transform ====================
    print("  - Fisher Transform...")
    df['Fisher'], df['Fisher_Signal'] = calculate_fisher_transform(df, period=10)
    
    # ==================== Supertrend ====================
    print("  - Supertrend...")
    df['Supertrend'], df['Supertrend_Direction'] = calculate_supertrend(df, period=10, multiplier=3.0)
    
    # ==================== Pivot Points ====================
    print("  - Pivot Points...")
    df = calculate_pivot_points(df)
    
    # ==================== VWAP ====================
    print("  - VWAP...")
    df['VWAP'] = VolumeWeightedAveragePrice(high=df['High'], low=df['Low'], close=df['Close'], volume=df['Volume']).volume_weighted_average_price()
    
    # ==================== Price Changes ====================
    print("  - Price Changes...")
    df['Price_Change'] = df['Close'].diff()
    df['Price_Change_Pct'] = df['Close'].pct_change() * 100
    df['High_Low_Range'] = df['High'] - df['Low']
    df['Body'] = df['Close'] - df['Open']
    df['Body_Pct'] = (df['Body'] / df['Open']) * 100
    
    # ==================== FLAGS / SIGNALS ====================
    print("  - Calculating Flags...")
    
    # Trend Flags
    df['Flag_Uptrend_SMA'] = (df['Close'] > df['SMA_20']).astype(int)
    df['Flag_Downtrend_SMA'] = (df['Close'] < df['SMA_20']).astype(int)
    df['Flag_Golden_Cross'] = ((df['SMA_50'] > df['SMA_200']) & (df['SMA_50'].shift(1) <= df['SMA_200'].shift(1))).astype(int)
    df['Flag_Death_Cross'] = ((df['SMA_50'] < df['SMA_200']) & (df['SMA_50'].shift(1) >= df['SMA_200'].shift(1))).astype(int)
    
    # RSI Flags
    df['Flag_RSI_Oversold'] = (df['RSI_14'] < 30).astype(int)
    df['Flag_RSI_Overbought'] = (df['RSI_14'] > 70).astype(int)
    df['Flag_RSI_Bullish_Div'] = ((df['RSI_14'] > df['RSI_14'].shift(1)) & (df['Close'] < df['Close'].shift(1))).astype(int)
    df['Flag_RSI_Bearish_Div'] = ((df['RSI_14'] < df['RSI_14'].shift(1)) & (df['Close'] > df['Close'].shift(1))).astype(int)
    
    # MACD Flags
    df['Flag_MACD_Bullish_Cross'] = ((df['MACD'] > df['MACD_Signal']) & (df['MACD'].shift(1) <= df['MACD_Signal'].shift(1))).astype(int)
    df['Flag_MACD_Bearish_Cross'] = ((df['MACD'] < df['MACD_Signal']) & (df['MACD'].shift(1) >= df['MACD_Signal'].shift(1))).astype(int)
    df['Flag_MACD_Positive'] = (df['MACD_Histogram'] > 0).astype(int)
    
    # Bollinger Bands Flags
    df['Flag_BB_Upper_Touch'] = (df['Close'] >= df['BB_Upper']).astype(int)
    df['Flag_BB_Lower_Touch'] = (df['Close'] <= df['BB_Lower']).astype(int)
    df['Flag_BB_Squeeze'] = (df['BB_Width'] < df['BB_Width'].rolling(20).mean()).astype(int)
    
    # Stochastic Flags
    df['Flag_Stoch_Oversold'] = ((df['Stoch_K'] < 20) & (df['Stoch_D'] < 20)).astype(int)
    df['Flag_Stoch_Overbought'] = ((df['Stoch_K'] > 80) & (df['Stoch_D'] > 80)).astype(int)
    df['Flag_Stoch_Bullish_Cross'] = ((df['Stoch_K'] > df['Stoch_D']) & (df['Stoch_K'].shift(1) <= df['Stoch_D'].shift(1))).astype(int)
    df['Flag_Stoch_Bearish_Cross'] = ((df['Stoch_K'] < df['Stoch_D']) & (df['Stoch_K'].shift(1) >= df['Stoch_D'].shift(1))).astype(int)
    
    # ADX Flags
    df['Flag_ADX_Strong_Trend'] = (df['ADX'] > 25).astype(int)
    df['Flag_ADX_Very_Strong_Trend'] = (df['ADX'] > 50).astype(int)
    df['Flag_ADX_Bullish'] = (df['ADX_Pos'] > df['ADX_Neg']).astype(int)
    df['Flag_ADX_Bearish'] = (df['ADX_Neg'] > df['ADX_Pos']).astype(int)
    
    # CCI Flags
    df['Flag_CCI_Overbought'] = (df['CCI_14'] > 100).astype(int)
    df['Flag_CCI_Oversold'] = (df['CCI_14'] < -100).astype(int)
    
    # MFI Flags
    df['Flag_MFI_Overbought'] = (df['MFI_14'] > 80).astype(int)
    df['Flag_MFI_Oversold'] = (df['MFI_14'] < 20).astype(int)
    
    # Fisher Transform Flags
    df['Flag_Fisher_Bullish_Cross'] = ((df['Fisher'] > df['Fisher_Signal']) & (df['Fisher'].shift(1) <= df['Fisher_Signal'].shift(1))).astype(int)
    df['Flag_Fisher_Bearish_Cross'] = ((df['Fisher'] < df['Fisher_Signal']) & (df['Fisher'].shift(1) >= df['Fisher_Signal'].shift(1))).astype(int)
    df['Flag_Fisher_Overbought'] = (df['Fisher'] > 1.5).astype(int)
    df['Flag_Fisher_Oversold'] = (df['Fisher'] < -1.5).astype(int)
    
    # Supertrend Flags
    df['Flag_Supertrend_Bullish'] = (df['Supertrend_Direction'] == 1).astype(int)
    df['Flag_Supertrend_Bearish'] = (df['Supertrend_Direction'] == -1).astype(int)
    
    # Pivot Point Flags
    df['Flag_Above_Pivot'] = (df['Close'] > df['Pivot']).astype(int)
    df['Flag_Below_Pivot'] = (df['Close'] < df['Pivot']).astype(int)
    df['Flag_Near_R1'] = (abs(df['Close'] - df['R1']) < df['ATR_14']).astype(int)
    df['Flag_Near_S1'] = (abs(df['Close'] - df['S1']) < df['ATR_14']).astype(int)
    
    # VWAP Flags
    df['Flag_Above_VWAP'] = (df['Close'] > df['VWAP']).astype(int)
    df['Flag_Below_VWAP'] = (df['Close'] < df['VWAP']).astype(int)
    
    # Volume Flags
    df['Volume_MA_20'] = df['Volume'].rolling(20).mean()
    df['Flag_High_Volume'] = (df['Volume'] > df['Volume_MA_20'] * 1.5).astype(int)
    df['Flag_Low_Volume'] = (df['Volume'] < df['Volume_MA_20'] * 0.5).astype(int)
    
    # Candle Pattern Flags
    df['Flag_Bullish_Candle'] = (df['Close'] > df['Open']).astype(int)
    df['Flag_Bearish_Candle'] = (df['Close'] < df['Open']).astype(int)
    df['Flag_Doji'] = (abs(df['Body']) < df['High_Low_Range'] * 0.1).astype(int)
    df['Flag_Long_Upper_Shadow'] = ((df['High'] - df[['Open', 'Close']].max(axis=1)) > df['High_Low_Range'] * 0.6).astype(int)
    df['Flag_Long_Lower_Shadow'] = ((df[['Open', 'Close']].min(axis=1) - df['Low']) > df['High_Low_Range'] * 0.6).astype(int)
    
    # Williams %R Flags
    df['Flag_Williams_Overbought'] = (df['Williams_R'] > -20).astype(int)
    df['Flag_Williams_Oversold'] = (df['Williams_R'] < -80).astype(int)
    
    # Price Direction Flag (based on price change percentage threshold)
    # 1 = up move (>= threshold), 0 = neutral, -1 = down move (<= -threshold)
    price_threshold = 0.1  # Default threshold: 0.1%
    df['Flag_Price_Direction'] = np.where(
        df['Price_Change_Pct'] >= price_threshold, 1,
        np.where(df['Price_Change_Pct'] <= -price_threshold, -1, 0)
    )
    
    # Multiple threshold levels for different sensitivities
    df['Flag_Price_Direction_0.05'] = np.where(
        df['Price_Change_Pct'] >= 0.05, 1,
        np.where(df['Price_Change_Pct'] <= -0.05, -1, 0)
    )
    df['Flag_Price_Direction_0.1'] = np.where(
        df['Price_Change_Pct'] >= 0.1, 1,
        np.where(df['Price_Change_Pct'] <= -0.1, -1, 0)
    )
    df['Flag_Price_Direction_0.2'] = np.where(
        df['Price_Change_Pct'] >= 0.2, 1,
        np.where(df['Price_Change_Pct'] <= -0.2, -1, 0)
    )
    df['Flag_Price_Direction_0.5'] = np.where(
        df['Price_Change_Pct'] >= 0.5, 1,
        np.where(df['Price_Change_Pct'] <= -0.5, -1, 0)
    )
    
    # Composite Signal Flags
    df['Flag_Strong_Buy'] = (
        (df['Flag_RSI_Oversold'] == 1) & 
        (df['Flag_MACD_Bullish_Cross'] == 1) & 
        (df['Flag_Stoch_Oversold'] == 1)
    ).astype(int)
    
    df['Flag_Strong_Sell'] = (
        (df['Flag_RSI_Overbought'] == 1) & 
        (df['Flag_MACD_Bearish_Cross'] == 1) & 
        (df['Flag_Stoch_Overbought'] == 1)
    ).astype(int)
    
    print("All indicators calculated successfully!")
    return df


def resample_ohlcv(data, freq):
    """
    Resample OHLCV data to a different frequency.
    
    Parameters:
    - data: DataFrame with Date, Open, High, Low, Close, Volume columns
    - freq: Resample frequency string (e.g., '3Min', '5Min', '15Min', '1H')
    
    Returns:
    - Resampled DataFrame
    """
    ohlc_dict = {
        'Open': 'first',
        'High': 'max',
        'Low': 'min',
        'Close': 'last',
        'Volume': 'sum'
    }
    
    # Set Date as index for resampling
    df = data.copy()
    df = df.set_index('Date')
    
    # Resample
    resampled = df.resample(freq).agg(ohlc_dict).dropna()
    
    # Reset index to have Date as column
    resampled = resampled.reset_index()
    
    return resampled

def _ema(s: pd.Series, span: int) -> pd.Series:
    return s.ewm(span=span, adjust=False).mean()

def _rsi(close: pd.Series, period: int = 14) -> pd.Series:
    delta = close.diff()
    gain = delta.clip(lower=0)
    loss = (-delta).clip(lower=0)
    avg_gain = gain.ewm(alpha=1/period, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1/period, adjust=False).mean()
    rs = avg_gain / (avg_loss + 1e-12)
    return  100 - (100 / (1 + rs))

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
    
    # Sum over period
    positive_mf = positive_flow.rolling(window=period).sum()
    negative_mf = negative_flow.rolling(window=period).sum()
    
    # Money Flow Ratio
    money_flow_ratio = positive_mf / (negative_mf + 1e-12)
    
    # Money Flow Index
    mfi = 100 - (100 / (1 + money_flow_ratio))
    
    return mfi

def _fisher(df: pd.DataFrame, period: int = 14) -> tuple[pd.Series, pd.Series]:
    high = df['High'].astype(float)
    low = df['Low'].astype(float)
    median_price = (high + low) / 2
    
    min_low = low.rolling(window=period).min()
    max_high = high.rolling(window=period).max()
    
    price_range = max_high - min_low
    price_range = price_range.replace(0, 1e-12)
    normalized = 2 * ((median_price - min_low) / price_range) - 1
    
    fisher_raw = 0.5 * np.log((1 + normalized) / (1 - normalized + 1e-12))
    fisher = fisher_raw.ewm(span=5, adjust=False).mean()
    trigger = fisher.shift(1)
    return fisher, trigger

def main(freq_sample=None, input_file='data1mins.csv'):
    """
    Main function to process data and save with indicators.
    
    Parameters:
    - freq_sample: Resample frequency (e.g., '3Min', '5Min', '15Min', '1H')
                   If None, uses original 1-minute data
    - input_file: Input CSV file path (default: 'data1mins.csv')
    
    Returns:
    - DataFrame with all indicators
    """
    print("=" * 60)
    print("       TECHNICAL INDICATORS CALCULATOR")
    print("=" * 60)
    
    # Read data
    print(f"\nReading data from {input_file}...")
    data = pd.read_csv(input_file)
    
    # Check and rename columns if needed
    if 'Unnamed: 0' in data.columns:
        data = data.drop(columns=['Unnamed: 0'])
    
    # Ensure proper column names
    expected_columns = ['Date', 'Open', 'High', 'Low', 'Close', 'Volume']
    if len(data.columns) == 6:
        data.columns = expected_columns
    
    # Convert Date to datetime
    data['Date'] = pd.to_datetime(data['Date'])
    
    print(f"Original data loaded: {len(data):,} rows")
    print(f"Date range: {data['Date'].min()} to {data['Date'].max()}")
    
    # Resample if frequency is specified
    if freq_sample is not None:
        print(f"\nResampling to {freq_sample}...")
        data = resample_ohlcv(data, freq_sample)
        print(f"Resampled data: {len(data):,} rows")
        
        # Create output filename based on frequency
        # Extract number from frequency (e.g., '5Min' -> '5', '15Min' -> '15')
        freq_num = ''.join(filter(str.isdigit, freq_sample))
        freq_unit = ''.join(filter(str.isalpha, freq_sample)).lower()
        
        if freq_unit in ['min', 't']:
            output_file = f'data{freq_num}mins_with_indicators.csv'
        elif freq_unit in ['h']:
            output_file = f'data{freq_num}hours_with_indicators.csv'
        else:
            output_file = f'data{freq_sample}_with_indicators.csv'
    else:
        output_file = 'data1mins_with_indicators.csv'
    
    # Calculate all indicators
    print("\n" + "-" * 40)
    data_with_indicators = calculate_all_indicators(data)
    
    # Save to CSV
    print(f"\nSaving to {output_file}...")
    data_with_indicators.to_csv(output_file, index=False)
    
    print(f"\nDone! File saved as '{output_file}'")
    print(f"Total columns: {len(data_with_indicators.columns)}")
    print(f"Total rows: {len(data_with_indicators):,}")
    
    # Print column summary
    print("\n" + "=" * 60)
    print("COLUMN SUMMARY")
    print("=" * 60)
    
    indicator_cols = [c for c in data_with_indicators.columns if c not in expected_columns]
    flag_cols = [c for c in indicator_cols if c.startswith('Flag_')]
    other_cols = [c for c in indicator_cols if not c.startswith('Flag_')]
    
    print(f"\nOriginal columns: {len(expected_columns)}")
    print(f"Indicator columns: {len(other_cols)}")
    print(f"Flag columns: {len(flag_cols)}")
    
    print("\nIndicator columns:")
    for i, col in enumerate(other_cols, 1):
        print(f"  {i}. {col}")
    
    print("\nFlag columns:")
    for i, col in enumerate(flag_cols, 1):
        print(f"  {i}. {col}")
    
    return data_with_indicators


if __name__ == "__main__":
    import sys
    
    # Check if frequency argument is provided
    if len(sys.argv) > 1:
        freq = sys.argv[1]  # e.g., '5Min', '3Min', '15Min'
        print(f"Using resample frequency: {freq}")
        result = main(freq_sample=freq)
    else:
        # Default: no resampling (1-minute data)
        result = main()
