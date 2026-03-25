from _200_feat import safe_div
import pandas as pd
import numpy as np

def rsi(series, period=14):
    delta = series.diff()
    gain = delta.clip(lower=0).rolling(period).mean()
    loss = (-delta.clip(upper=0)).rolling(period).mean()
    rs = safe_div(gain, loss)
    return 100 - 100 / (1 + rs)

s = pd.Series(np.random.randn(100).cumsum())
rs1 = rsi(s)
print("Type rs1:", type(rs1))
