"""
optimize_strategies.py
======================
Tìm optimal parameters cho regime_strategy_2 và hmm_ao_strategy.

Có thể chạy trực tiếp:
    python optimize_strategies.py

Hoặc copy từng cell vào regime_alpha.ipynb.

Yêu cầu: DataFrame `work` đã có cột:
  - regime_pred, mfi_14, Close, High, Low, Open, Date, Volume
"""

# ============================================================
# CELL 1 – Reload & import
# ============================================================
import importlib
import alpha as _alpha_mod
importlib.reload(_alpha_mod)
from alpha import (
    optimize_parameter,
    regime_strategy_2,
    hmm_ao_strategy,
)
import numpy as np
import pandas as pd
from F4 import BacktestInformation


# ============================================================
# CELL 2 – Base params
# ============================================================

# Params chung cho cả 2 strategy
BASE_PARAMS = dict(
    # MFI thresholds (required bởi cả 2)
    t2=30,
    t3=70,

    # z-score
    threshold     = 0.01,
    entry_z_long  = 1.0,
    entry_z_short = -1.0,
    exit_z_long   = 0.2,
    lookback      = 252,

    # MA windows
    W1=10,
    W2=20,

    # Donchian
    donchian_window=10,

    # Exit multipliers  
    short_sl_mult    = 1.3,
    regime1_tp_mult  = 2.0,
    regime1_stop     = 0.03,
    max_hold         = 12,
    max_hold_regime1 = 20,
)

# Extra params cho hmm_ao_strategy
BASE_PARAMS_AO = {
    **BASE_PARAMS,
    'ao_fast'         : 7,
    'ao_slow'         : 30,
    'swing_period'    : 7,
    'atr_period'      : 7,
    'atr_stop_mult'   : 3.0,
    'min_hold_bars_ao': 20,
}


# ============================================================
# CELL 3 – Helper: run & report
# ============================================================

def run_and_report(name, strategy_func, data, params, fee=0.3):
    """Chạy strategy và in Profit/year."""
    df = strategy_func(data.copy(), params=params)
    bt = BacktestInformation(df['Date'], df['pos'], df['Close'], fee=fee)
    ppy = float(bt.Profit_per_year())
    print(f"{'─'*55}")
    print(f"  {name}")
    print(f"  Profit/year : {ppy:.2f}")
    print(f"{'─'*55}")
    return df, ppy


# ============================================================
# CELL 4 – Optimize regime_strategy_2  (bước 1: MFI thresholds)
# ============================================================
# ⚠️  Đổi `work` thành `work_test` để test out-of-sample

def optimize_regime_strategy_2(data, base_params=None, fee=0.3):
    """
    Tìm optimal params cho regime_strategy_2 theo 2 bước:
      Bước 1: tối ưu MFI thresholds (t2, t3)
      Bước 2: tối ưu z-score entry (entry_z_long, entry_z_short)

    Trả về dict best_params tổng hợp.
    """
    if base_params is None:
        base_params = BASE_PARAMS

    print("\n" + "="*60)
    print("OPTIMIZE regime_strategy_2")
    print("="*60)

    # Bước 1 – MFI thresholds
    res1 = optimize_parameter(
        strategy_func      = regime_strategy_2,
        data               = data,
        params_to_optimize = ['t2', 't3'],
        test_values        = [
            [20, 25, 30, 35, 40],     # t2: MFI oversold
            [60, 65, 70, 75, 80],     # t3: MFI overbought
        ],
        base_params        = base_params,
        fee                = fee,
        verbose            = True,
    )
    print(f"\n✅ Bước 1 best → t2={res1['best_params']['t2']}, "
          f"t3={res1['best_params']['t3']}, "
          f"Profit/year={res1['best_profit_per_year']:.2f}")

    # Bước 2 – z-score entry (dùng t2/t3 tốt nhất từ bước 1)
    res2 = optimize_parameter(
        strategy_func      = regime_strategy_2,
        data               = data,
        params_to_optimize = ['entry_z_long', 'entry_z_short'],
        test_values        = [
            [0.5, 0.7, 1.0, 1.3, 1.5],       # entry_z_long
            [-0.5, -0.7, -1.0, -1.3, -1.5],  # entry_z_short
        ],
        base_params        = res1['best_params'],
        fee                = fee,
        verbose            = True,
    )
    print(f"\n✅ Bước 2 best → "
          f"entry_z_long={res2['best_params']['entry_z_long']}, "
          f"entry_z_short={res2['best_params']['entry_z_short']}, "
          f"Profit/year={res2['best_profit_per_year']:.2f}")

    return {
        'best_params'           : res2['best_params'],
        'best_profit_per_year'  : res2['best_profit_per_year'],
        'step1_results'         : res1['results'],
        'step2_results'         : res2['results'],
    }


# ============================================================
# CELL 5 – Optimize hmm_ao_strategy (bước 1: MFI, bước 2: AO params)
# ============================================================

def optimize_hmm_ao_strategy(data, base_params=None, fee=0.3):
    """
    Tìm optimal params cho hmm_ao_strategy theo 2 bước:
      Bước 1: tối ưu MFI thresholds (t2, t3)
      Bước 2: tối ưu AO/ATR params (atr_stop_mult, min_hold_bars_ao, swing_period)

    Trả về dict best_params tổng hợp.
    """
    if base_params is None:
        base_params = BASE_PARAMS_AO

    print("\n" + "="*60)
    print("OPTIMIZE hmm_ao_strategy")
    print("="*60)

    # Bước 1 – MFI thresholds
    res1 = optimize_parameter(
        strategy_func      = hmm_ao_strategy,
        data               = data,
        params_to_optimize = ['t2', 't3'],
        test_values        = [
            [20, 25, 30, 35, 40],
            [60, 65, 70, 75, 80],
        ],
        base_params        = base_params,
        fee                = fee,
        verbose            = True,
    )
    print(f"\n✅ Bước 1 best → t2={res1['best_params']['t2']}, "
          f"t3={res1['best_params']['t3']}, "
          f"Profit/year={res1['best_profit_per_year']:.2f}")

    # Bước 2 – AO / ATR params
    res2 = optimize_parameter(
        strategy_func      = hmm_ao_strategy,
        data               = data,
        params_to_optimize = ['atr_stop_mult', 'min_hold_bars_ao', 'swing_period'],
        test_values        = [
            [2.0, 2.5, 3.0, 3.5, 4.0],   # atr_stop_mult
            [10, 15, 20, 25, 30],          # min_hold_bars_ao
            [5, 7, 10],                    # swing_period
        ],
        base_params        = res1['best_params'],
        fee                = fee,
        verbose            = True,
    )
    print(f"\n✅ Bước 2 best → "
          f"atr_stop_mult={res2['best_params']['atr_stop_mult']}, "
          f"min_hold_bars_ao={res2['best_params']['min_hold_bars_ao']}, "
          f"swing_period={res2['best_params']['swing_period']}, "
          f"Profit/year={res2['best_profit_per_year']:.2f}")

    return {
        'best_params'           : res2['best_params'],
        'best_profit_per_year'  : res2['best_profit_per_year'],
        'step1_results'         : res1['results'],
        'step2_results'         : res2['results'],
    }


# ============================================================
# CELL 6 – Chạy tối ưu & so sánh
# ============================================================

def compare_strategies(data, fee=0.3):
    """
    Tối ưu cả 2 strategy trên cùng data rồi in bảng so sánh.

    Ví dụ:
        compare_strategies(work)          # in-sample
        compare_strategies(work_test)     # out-of-sample
    """
    out_r2 = optimize_regime_strategy_2(data, fee=fee)
    out_ao = optimize_hmm_ao_strategy(data, fee=fee)

    _, ppy_r2 = run_and_report('regime_strategy_2', regime_strategy_2,
                                data, out_r2['best_params'], fee=fee)
    _, ppy_ao = run_and_report('hmm_ao_strategy',   hmm_ao_strategy,
                                data, out_ao['best_params'], fee=fee)

    summary = pd.DataFrame({
        'Strategy'    : ['regime_strategy_2', 'hmm_ao_strategy'],
        'Profit/year' : [ppy_r2, ppy_ao],
        'best_params' : [str(out_r2['best_params']), str(out_ao['best_params'])],
    }).set_index('Strategy')

    print("\n" + "="*60)
    print("COMPARISON")
    print("="*60)
    print(summary[['Profit/year']].to_string())

    return {
        'regime_strategy_2': out_r2,
        'hmm_ao_strategy'  : out_ao,
        'summary'          : summary,
    }


# ============================================================
# Khi chạy standalone
# ============================================================
if __name__ == '__main__':
    print("Chạy file này từ notebook bằng cách import hoặc copy từng cell.")
    print("Ví dụ trong notebook:")
    print("  from optimize_strategies import compare_strategies")
    print("  results = compare_strategies(work)          # in-sample")
    print("  results = compare_strategies(work_test)     # out-of-sample")
    print("  results['summary']")
