"""
example_profit_after_fee.py
===========================
Demonstrates how to use `dc_gp_alpha` from genetic.py to evolve a
population that maximises **Profit_after_fee** (cumulative PnL after
deducting a per-trade fee, matching F4.BacktestInformation.Profit_after_fee).

The fee logic mirrors F4.py:
  - fee/2 is subtracted at every bar where the position changes
  - default fee = 0.4 (one-way fee per contract, same as F4.py default)
"""

import pandas as pd
from genetic import dc_gp_alpha, apply_alpha

# ── 1. Load your OHLCV data ───────────────────────────────────────────────────
# Example: load daily data for a ticker
# data = pd.read_csv("your_data.csv", parse_dates=["Date"]).set_index("Date")

# For a quick runnable demo we use F4.get_stock_data (adjust to your loader):
from F4 import get_stock_data
data = get_stock_data("VIC", start_date="2018-01-01")   # returns a DataFrame with OHLCV
data = data.set_index("Date") if "Date" in data.columns else data


# ── 2a. Optimise for Profit_after_fee ONLY (single-objective, fastest) ────────
print("=" * 60)
print("Case A: Maximise Profit_after_fee only")
print("=" * 60)

pareto_paf = dc_gp_alpha(data, params={
    "theta"               : 0.01,
    "horizon"             : 1,        # 1-bar ahead label
    "pop_size"            : 100,
    "n_gen"               : 50,
    "train_frac"          : 0.7,
    "seed"                : 42,
    "fee"                 : 0.4,      # one-way cost per contract (F4.py default)
    # Objectives: only Profit_after_fee
    "obj_hit_rate"        : False,
    "obj_return"          : False,
    "obj_mdd"             : False,
    "obj_profit_after_fee": True,
})

print("\nPareto front (train):")
print(pareto_paf[["hit_rate", "return_pct", "mdd_pct", "profit_after_fee", "tree_repr"]])

# Best alpha = row 0 (most diverse; single-obj mode → just one row)
best_row = pareto_paf.iloc[0]
print(f"\nBest tree : {best_row['tree_repr']}")
print(f"Profit after fee (train): {best_row['profit_after_fee']:.1f} pts")
print(f"HitRate (train)         : {best_row['hit_rate']:+.4f}")


# ── 2b. Multi-objective: Profit_after_fee + HitRate (NSGA-II Pareto) ─────────
print("\n" + "=" * 60)
print("Case B: Multi-objective – Profit_after_fee + HitRate")
print("=" * 60)

pareto_multi = dc_gp_alpha(data, params={
    "theta"               : 0.01,
    "horizon"             : 1,
    "pop_size"            : 100,
    "n_gen"               : 50,
    "train_frac"          : 0.7,
    "seed"                : 42,
    "fee"                 : 0.4,
    "obj_hit_rate"        : True,
    "obj_return"          : False,
    "obj_mdd"             : False,
    "obj_profit_after_fee": True,
})

print("\nFull Pareto front (train):")
print(pareto_multi[["hit_rate", "profit_after_fee", "tree_repr"]])

# Pick the solution with highest profit_after_fee from the Pareto front
best_idx = pareto_multi["profit_after_fee"].idxmax()
print(f"\nBest solution (max PAF at pareto_rank={best_idx}):")
print(pareto_multi.loc[best_idx, ["hit_rate", "return_pct", "mdd_pct", "profit_after_fee", "tree_repr"]])


# ── 3. Apply the best alpha to the full dataset ───────────────────────────────
out_df = apply_alpha(pareto_multi, data, solution_idx=best_idx)
print("\nSample output (last 5 rows):")
print(out_df[["Close", "alpha", "hit_rate", "profit_after_fee"]].tail())


# ── 4. Quick backtest with F4.BacktestInformation to cross-check ──────────────
from F4 import BacktestInformation

# Build position column (alpha is already ±1, convert to long/short convention)
out_df = out_df.reset_index()           # make sure 'Date' is a column
bt = BacktestInformation(
    Datetime = out_df["Date" if "Date" in out_df.columns else out_df.index.name or "index"],
    Position = out_df["alpha"],
    Close    = out_df["Close"],
    fee      = 0.4,
)

print("\n── F4 backtest cross-check ──")
print(f"Profit after fee : {bt.Profit_after_fee()}")
print(f"HitRate          : {bt.Hitrate():.4f}")
print(f"Sharpe           : {bt.Sharp()}")
bt.Plot_PNL()
