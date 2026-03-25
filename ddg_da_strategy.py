"""
ddg_da_strategy.py
==================
Integrates DDG-DA concept-drift-aware predictions with the existing
alpha/back-test infrastructure.

How it works
------------
1. Run `ddg_da.run_ddgda_pipeline(X, y)` — exactly as in ddg_da.py.
2. The returned runner exposes `runner.test_prob_series`, a pd.Series
   aligned to the **original datetime index** of D_test periods.
3. Call `build_ddgda_df(data, runner)` to attach `prob` to your raw
   OHLCV DataFrame (only the test-period rows that DDG-DA covers).
4. Pass the resulting DataFrame to `ddg_da_strategy(data_with_prob, params)`,
   which is a drop-in replacement for `light_gbm_strategy`.
5. Optimise thresholds with the same `optimize_parameter` you already use.

Quick demo (run this file directly)
------------------------------------
    python ddg_da_strategy.py
"""

from __future__ import annotations

import warnings
warnings.filterwarnings("ignore")

import importlib
import sys
import os

import numpy as np
import pandas as pd

# ── local imports ──────────────────────────────────────────────────────────────
sys.path.insert(0, os.path.dirname(__file__))

import _200_feat
from _200_feat import load_and_prepare, make_target, preprocess

import ddg_da
from ddg_da import run_ddgda_pipeline, DDGDARunner

from regime import add_kalman_filtered_price, add_features

# alpha + back-test helpers
import alpha as _alpha_module
from alpha import optimize_parameter

import F4
from F4 import BacktestInformation, Sharp


# ══════════════════════════════════════════════════════════════════════════════
# 1.  Build a DataFrame ready for the strategy
# ══════════════════════════════════════════════════════════════════════════════

def build_ddgda_df(
    raw_data: pd.DataFrame,
    runner: DDGDARunner,
) -> pd.DataFrame:
    """
    Attach DDG-DA predicted probabilities to the raw OHLCV frame.

    Parameters
    ----------
    raw_data : pd.DataFrame
        The full raw OHLCV data (index = DatetimeIndex).
    runner   : DDGDARunner
        A runner that has already had `evaluate()` called on it.
        Exposes `runner.test_prob_series`.

    Returns
    -------
    pd.DataFrame
        Subset of raw_data covering only the DDG-DA test period, with an
        extra column ``prob`` (float in [0, 1]).
        Also adds ``Date`` column (copy of index) for compatibility with
        the F4 / alpha back-test routines that expect a ``Date`` column.
    """
    prob_series = runner.test_prob_series           # DatetimeIndex aligned
    # Keep only rows that have a probability prediction
    df = raw_data.loc[raw_data.index.isin(prob_series.index)].copy()
    df["prob"] = prob_series.reindex(df.index)
    df["Date"] = df.index                           # F4 needs a 'Date' column
    df = df.dropna(subset=["prob"])
    df = df.reset_index(drop=True)
    return df


# ══════════════════════════════════════════════════════════════════════════════
# 2.  Strategy function (drop-in for light_gbm_strategy)
# ══════════════════════════════════════════════════════════════════════════════

def ddg_da_strategy(data: pd.DataFrame, params: dict | None = None) -> pd.DataFrame:
    """
    DDG-DA trading strategy — mirrors `light_gbm_strategy`.

    Expects ``data`` to contain columns:
        - ``prob`` : float 0-1, the DDG-DA predicted probability of price UP
        - ``Date`` : datetime (used for expiration handling)
        - ``Close``: price (used by F4 back-test)

    Parameters
    ----------
    long_sig  (default 0.52) : enter LONG  when prob > long_sig
    short_sig (default 0.48) : enter SHORT when prob < short_sig
    (set short_sig to a large value like 4 to disable shorts)

    Returns
    -------
    data with column ``pos`` added  (+1 long, -1 short, 0 flat).
    """
    import datetime

    if params is None:
        params = {}

    long_sig  = params.get("long_sig",  0.52)
    short_sig = params.get("short_sig", 0.48)

    # Optional: read expiration dates (same as light_gbm_strategy)
    try:
        from alpha import read_expiration_date
        expiration_dates = read_expiration_date()
    except Exception:
        expiration_dates = set()

    pos = 0
    positions = []

    for i in range(len(data)):
        prob = data["prob"].iloc[i]

        if prob > long_sig:
            pos = 1
        elif prob < short_sig:
            pos = -1

        # Expiration reset (same logic as light_gbm_strategy)
        row_date = data["Date"].iloc[i]
        if hasattr(row_date, "time") and row_date.time() == datetime.time(14, 45):
            if len(positions) > 0 and hasattr(row_date, "date"):
                if row_date.date() in expiration_dates:
                    pos = 0

        positions.append(pos)

    data = data.copy()
    data["pos"] = positions
    return data


# ══════════════════════════════════════════════════════════════════════════════
# 3.  Convenience: run full pipeline + optimise thresholds
# ══════════════════════════════════════════════════════════════════════════════

def run_full_pipeline(
    data_path: str = "data/data15mins.csv",
    # DDG-DA hyper-parameters
    memory_bars:  int   = 3000,
    test_bars:    int   = 250,
    n_epochs:     int   = 20,
    lr:           float = 5e-4,
    hidden_dim:   int   = 64,
    n_downstream: int   = 200,
    # Feature columns (must match your data)
    feature_cols: list | None = None,
    # Back-test
    fee:          float = 0.4,
    # Threshold grid for optimize_parameter
    long_sig_values:  list | None = None,
    short_sig_values: list | None = None,
    verbose: bool = True,
) -> dict:
    """
    End-to-end pipeline:
      1. Load data (15-min OHLCV).
      2. Build features + target.
      3. Run DDG-DA meta-training + evaluation.
      4. Build df_test (OHLCV + prob).
      5. Optimise long_sig / short_sig on df_test.
      6. Return results dict.

    Returns
    -------
    dict with keys:
        runner      : DDGDARunner (has test_prob_series)
        df_test     : pd.DataFrame with prob + pos columns
        opt_results : output of optimize_parameter
    """
    if feature_cols is None:
        feature_cols = [
            "ret_1", "logret_1", "logret_10", "logret_20", "logret_50",
            "atr_14", "atrp_14", "rsi_14", "mfi_14", "fisher_14",
            "fisher_trigger_14",
        ]
    if long_sig_values is None:
        long_sig_values  = [0.50, 0.51, 0.52, 0.53, 0.54, 0.55, 0.56, 0.57, 0.58]
    if short_sig_values is None:
        short_sig_values = [0, 4, 0.41, 0.42, 0.43, 0.44, 0.45, 0.46, 0.47, 0.48, 0.49, 0.50]

    # ── 1. Load raw data ──────────────────────────────────────────────────────
    print("\n[1/5] Loading data …")
    raw_data = load_and_prepare(data_path)
    y        = make_target(raw_data, forward_bars=4, threshold_pct=0.0)
    raw_data = add_kalman_filtered_price(raw_data, price_col="Close", out_col="close_filtered")
    raw_data = add_features(raw_data, price_col="close_filtered", use_period=True)
    raw_data.dropna(inplace=True)

    X_feat = raw_data[feature_cols]
    X, y   = preprocess(X_feat, y)

    # ── 2. DDG-DA ─────────────────────────────────────────────────────────────
    print("\n[2/5] Running DDG-DA …")
    runner, eval_results = run_ddgda_pipeline(
        X, y,
        memory_bars  = memory_bars,
        test_bars    = test_bars,
        n_epochs     = n_epochs,
        lr           = lr,
        hidden_dim   = hidden_dim,
        n_downstream = n_downstream,
        device_str   = "cpu",
        verbose      = verbose,
        plot         = False,
    )

    # ── 3. Build df_test ──────────────────────────────────────────────────────
    print("\n[3/5] Attaching probabilities to raw OHLCV …")
    df_test = build_ddgda_df(raw_data, runner)
    print(f"  Test period: {df_test['Date'].iloc[0]} → {df_test['Date'].iloc[-1]}")
    print(f"  Rows: {len(df_test):,} | prob range: "
          f"{df_test['prob'].min():.4f} – {df_test['prob'].max():.4f}")

    # ── 4. Quick single-run with default thresholds ───────────────────────────
    print("\n[4/5] Single back-test run (default thresholds) …")
    df_result = ddg_da_strategy(df_test.copy(), params={
        "long_sig": 0.52, "short_sig": 0.46
    })
    bi = BacktestInformation(
        Datetime=df_result["Date"],
        Position=df_result["pos"],
        Close=df_result["Close"],
        fee=fee
    )
    bi.Profit_per_year()

    # ── 5. Threshold optimisation ─────────────────────────────────────────────
    print("\n[5/5] Optimising long_sig / short_sig …")
    opt_results = optimize_parameter(
        strategy_func      = ddg_da_strategy,
        data               = df_test.copy(),
        params_to_optimize = ["long_sig", "short_sig"],
        test_values        = [long_sig_values, short_sig_values],
        base_params        = {},
        fee                = fee,
        verbose            = verbose,
    )
    print("\nBest params:", opt_results["best_params"])
    print(f"Best profit/year: {opt_results['best_profit_per_year']:.2f}")

    return {
        "runner":      runner,
        "df_test":     df_test,
        "eval_results": eval_results,
        "opt_results": opt_results,
    }


# ══════════════════════════════════════════════════════════════════════════════
# 4.  Entry point
# ══════════════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    results = run_full_pipeline(
        data_path    = "data/data15mins.csv",
        memory_bars  = 3000,
        test_bars    = 250,
        n_epochs     = 20,
        lr           = 5e-4,
        hidden_dim   = 64,
        n_downstream = 200,
        fee          = 0.4,
        verbose      = True,
    )

    runner  = results["runner"]
    df_test = results["df_test"]
    opt     = results["opt_results"]

    # ── Plot with best params ──────────────────────────────────────────────────
    best = opt["best_params"]
    df_best = ddg_da_strategy(df_test.copy(), params=best)

    from utils import visualize_long_short_point
    visualize_long_short_point(df_best)

    from F4 import BacktestInformation
    bi = BacktestInformation(
        Datetime=df_best["Date"],
        Position=df_best["pos"],
        Close=df_best["Close"],
        fee=0.4
    )
    bi.Profit_per_year()

