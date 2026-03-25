import pandas as pd
import numpy as np
from _200_feat import build_table1_technical, build_table2_microstructure

df = pd.DataFrame({
    'Open': np.random.randn(100).cumsum() + 100,
    'High': np.random.randn(100).cumsum() + 105,
    'Low': np.random.randn(100).cumsum() + 95,
    'Close': np.random.randn(100).cumsum() + 100,
    'Volume': np.random.randint(100, 1000, 100)
})

try:
    print("Running table1")
    t1 = build_table1_technical(df)
    print("Table1 done")
    print("Running table2")
    t2 = build_table2_microstructure(df)
    print("Table2 done")
except Exception as e:
    import traceback
    traceback.print_exc()
