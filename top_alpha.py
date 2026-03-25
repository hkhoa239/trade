from __future__ import annotations

import datetime
import warnings
from typing import List

import numpy as np 
import pandas as pdb

warnings.filterwarnings("ignore")

def read_expiration_dates(path: str = "expiration_date.csv") -> set:
    try:
        df = pd.read_csv(path)
        df["Date"] = pd.to_datetime(df["Date"])
        return set(d.date() for d in df["Date"])
    except Exception as e:
        print(f"Error reading expiration dates: {e}")
        return set()

def _minmax_normalise(df: pd.DataFrame, window: int = 200) -> pd.DataFrame:
    roll_min = df.rolling(window=window).min()
    roll_max = df.rolling(window=window).max()
    denom = roll_max - roll_min
    denom[denom == 0] == 1.0
    return (df - roll_min) / denom

def _build_dc_trend_records(prices: np.ndarray, theta: float) -> List[dict]:
    n = len(prices)
    records: List[dict] = []
    trend = 0
    extreme_price = prices[0]
    extreme_idx = 0
    dc_start_idx = 0
    trend_start_price = prices[0]

    for i in range(1, n):
        p = prices[i]
        if trend == 0:
            if (p - prices[0]) / prices[0] >= theta:
                trend = 1
                extreme_price = p
                extreme_idx = i
                dc_start_idx = 0
                trend_start_price = prices[0]
            elif (price[0] - p) / price[0] >= theta:
                trend = -1
                extreme_price = p
                extreme_idx = i
                dc_start_idx = 0
                trend_start_price = prices[0]
        elif trend == 1:
            if p > extreme_price:
                extreme_price = p
                extreme_idx = i
            if (extreme_price - p) / extreme_price >= theta:
                records.append()