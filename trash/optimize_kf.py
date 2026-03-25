import pandas as pd
import numpy as np
import warnings
warnings.filterwarnings('ignore')

from alpha import optimize_parameter
from adaptive_kf_strategy import adaptive_kf_strategy

def main():
    print("Loading data...")
    # Use 15-minute data as an example
    data_path = 'data/data15mins.csv'
    try:
        df = pd.read_csv(data_path)
    except FileNotFoundError:
        print(f"File {data_path} not found. Trying another default...")
        data_path = 'data/strategy.csv' # fallback
        df = pd.read_csv(data_path)
        
    if 'Date' in df.columns:
        df['Date'] = pd.to_datetime(df['Date'])
    else:
        # F4 BacktestInformation expects a Date column,
        # if not present, create a dummy or try Time
        df['Date'] = pd.date_range(start='2020-01-01', periods=len(df), freq='15min')

    # Define base params
    base_params = {
        'min_process_noise': 0.001,
        'max_process_noise': 0.1,
        'min_measurement_noise': 0.001,
        'max_measurement_noise': 0.1,
        'smoothing_factor': 1.0,
        'atr_period': 14,
        'atr_sma_period': 50,
        'trail_percent': 0.02,
        'price_col': 'Close'
    }
    
    # Parameters to optimize
    # You can change these to test different parameters
    params_to_optimize = ['max_process_noise', 'smoothing_factor', 'trail_percent']
    
    test_values = [
        [0.05, 0.1, 0.2],         # max_process_noise tests
        [0.5, 1.0, 2.0],          # smoothing_factor tests
        [0.01, 0.02, 0.03, 0.05]  # trail_percent tests
    ]
    
    print("Starting optimization...")
    results = optimize_parameter(
        strategy_func=adaptive_kf_strategy,
        data=df,
        params_to_optimize=params_to_optimize,
        test_values=test_values,
        base_params=base_params,
        fee=0.3, # Depending on instrument fee
        verbose=True
    )
    
    print("\nOptimization finished!")
    print("Best params:")
    for k, v in results['best_params'].items():
        print(f"  {k}: {v}")
    print(f"Best profit per year: {results['best_profit_per_year']:.2f}")
    
    # Save results to csv for further analysis
    results['results'].to_csv('kf_optimization_results.csv', index=False)
    print("Full results sorted by profit saved to 'kf_optimization_results.csv'")

if __name__ == "__main__":
    main()
