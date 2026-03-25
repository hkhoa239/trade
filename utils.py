import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import numpy as np
import pandas as pd
from typing import Tuple, Optional
def visualize_long_short_point(data, start_date='2023-01-01', end_date='2023-01-01', show_PnL=False, fee=0.3):
    """
    Visualize long/short entry points with price chart.
    
    Parameters:
    - data: DataFrame with 'Date', 'Close', 'pos' columns
    - start_date: Start date for visualization
    - end_date: End date for visualization
    - show_PnL: If True, show cumulative PnL chart
    - fee: Transaction fee per trade (default: 0.3)
    """
    mask = (data['Date'] >= start_date) & (data['Date'] <= end_date)
    plot_data = data[mask].copy()
    
    plot_data['Long_Entry'] = (plot_data['pos'] == 1) & (plot_data['pos'].shift(1) != 1)
    plot_data['Long_Exit'] = (plot_data['pos'] != 1) & (plot_data['pos'].shift(1) == 1)
    
    plot_data['Short_Entry'] = (plot_data['pos'] == -1) & (plot_data['pos'].shift(1) != -1)
    plot_data['Short_Exit'] = (plot_data['pos'] != -1) & (plot_data['pos'].shift(1) == -1)
    
    # Calculate PnL if requested
    if show_PnL:
        # Calculate price changes
        plot_data['price_change'] = plot_data['Close'].diff()
        
        # Calculate PnL: long position gains when price goes up, short gains when price goes down
        plot_data['pnl'] = plot_data['pos'].shift(1) * plot_data['price_change']
        plot_data['pnl'] = plot_data['pnl'].fillna(0)
        
        # Calculate transaction costs (fee applied when position changes)
        plot_data['pos_change'] = plot_data['pos'].diff().abs()
        plot_data['transaction_cost'] = plot_data['pos_change'] * fee
        plot_data['transaction_cost'] = plot_data['transaction_cost'].fillna(0)
        
        # Net PnL after fees
        plot_data['pnl_after_fee'] = plot_data['pnl'] - plot_data['transaction_cost']
        
        # Cumulative PnL
        plot_data['cumulative_pnl'] = plot_data['pnl'].cumsum()
        plot_data['cumulative_pnl_after_fee'] = plot_data['pnl_after_fee'].cumsum()
        
        # Create figure with 3 subplots
        fig, axes = plt.subplots(3, 1, figsize=(16, 14), gridspec_kw={'height_ratios': [3, 1, 2]})
    else:
        fig, axes = plt.subplots(2, 1, figsize=(16, 10), gridspec_kw={'height_ratios': [3, 1]})
    
    ax1 = axes[0]
    
    ax1.plot(plot_data['Date'], plot_data['Close'], label='Close Price', color='#2196F3', linewidth=1, alpha=0.8)

    # Mark Long entries (green triangle up)
    long_entries = plot_data[plot_data['Long_Entry']]
    ax1.scatter(long_entries['Date'], long_entries['Close'], 
                marker='^', color='#4CAF50', s=150, label='Long Entry', zorder=5, edgecolors='darkgreen', linewidths=1)

    # Mark Long exits (green triangle down, hollow)
    long_exits = plot_data[plot_data['Long_Exit']]
    ax1.scatter(long_exits['Date'], long_exits['Close'], 
                marker='v', color='#4CAF50', s=100, label='Long Exit', zorder=5, alpha=0.5, edgecolors='darkgreen', linewidths=1)

    # Mark Short entries (red triangle down)
    short_entries = plot_data[plot_data['Short_Entry']]
    ax1.scatter(short_entries['Date'], short_entries['Close'], 
                marker='v', color='#F44336', s=150, label='Short Entry', zorder=5, edgecolors='darkred', linewidths=1)

    # Mark Short exits (red triangle up, hollow)
    short_exits = plot_data[plot_data['Short_Exit']]
    ax1.scatter(short_exits['Date'], short_exits['Close'], 
                marker='^', color='#F44336', s=100, label='Short Exit', zorder=5, alpha=0.5, edgecolors='darkred', linewidths=1)

    # Shade long periods (green)
    in_long = plot_data['pos'] == 1
    ax1.fill_between(plot_data['Date'], plot_data['Close'].min(), plot_data['Close'].max(),
                    where=in_long, color='#4CAF50', alpha=0.1, label='Long Position')

    # Shade short periods (red)
    in_short = plot_data['pos'] == -1
    ax1.fill_between(plot_data['Date'], plot_data['Close'].min(), plot_data['Close'].max(),
                    where=in_short, color='#F44336', alpha=0.1, label='Short Position')

    ax1.set_ylabel('Price', fontsize=12)
    ax1.set_title(f'Fisher Transform Strategy - Long/Short Signals ({start_date} to {end_date})', fontsize=14, fontweight='bold')
    ax1.legend(loc='upper left', fontsize=9)
    ax1.grid(True, alpha=0.3)
    ax1.xaxis.set_major_formatter(mdates.DateFormatter('%Y-%m-%d'))
    ax1.xaxis.set_major_locator(mdates.WeekdayLocator(interval=1))
    plt.setp(ax1.xaxis.get_majorticklabels(), rotation=45)

    # ==================== Plot 2: Position Over Time ====================
    # ax2 = axes[1]

    # ax2.step(plot_data['Date'], plot_data['pos'], where='post', color='#333333', linewidth=1.5)
    # ax2.fill_between(plot_data['Date'], plot_data['pos'], 0, 
    #                 where=(plot_data['pos'] > 0), step='post', color='#4CAF50', alpha=0.5, label='Long')
    # ax2.fill_between(plot_data['Date'], plot_data['pos'], 0, 
    #                 where=(plot_data['pos'] < 0), step='post', color='#F44336', alpha=0.5, label='Short')
    # ax2.axhline(y=0, color='gray', linestyle='-', alpha=0.5)
    # ax2.set_ylabel('Position', fontsize=12)
    # ax2.set_xlabel('Date', fontsize=12)
    # ax2.set_ylim(-1.5, 1.5)
    # ax2.set_yticks([-1, 0, 1])
    # ax2.set_yticklabels(['Short (-1)', 'Neutral (0)', 'Long (1)'])
    # ax2.legend(loc='upper left', fontsize=9)
    # ax2.grid(True, alpha=0.3)
    # ax2.xaxis.set_major_formatter(mdates.DateFormatter('%Y-%m-%d'))
    # ax2.xaxis.set_major_locator(mdates.WeekdayLocator(interval=1))
    # plt.setp(ax2.xaxis.get_majorticklabels(), rotation=45)

    # ==================== Plot 3: PnL (if show_PnL is True) ====================
    if show_PnL:
        ax3 = axes[1]
        
        # Plot cumulative PnL
        ax3.plot(plot_data['Date'], plot_data['cumulative_pnl'], 
                 label='Cumulative PnL (before fee)', color='#2196F3', linewidth=1.5, alpha=0.7)
        ax3.plot(plot_data['Date'], plot_data['cumulative_pnl_after_fee'], 
                 label='Cumulative PnL (after fee)', color='#4CAF50', linewidth=2)
        
        # Fill positive/negative areas
        ax3.fill_between(plot_data['Date'], plot_data['cumulative_pnl_after_fee'], 0,
                         where=(plot_data['cumulative_pnl_after_fee'] >= 0), 
                         color='#4CAF50', alpha=0.3, label='Profit')
        ax3.fill_between(plot_data['Date'], plot_data['cumulative_pnl_after_fee'], 0,
                         where=(plot_data['cumulative_pnl_after_fee'] < 0), 
                         color='#F44336', alpha=0.3, label='Loss')
        
        ax3.axhline(y=0, color='gray', linestyle='-', alpha=0.5)
        ax3.set_ylabel('Cumulative PnL', fontsize=12)
        ax3.set_xlabel('Date', fontsize=12)
        ax3.set_title('Cumulative Profit & Loss', fontsize=12, fontweight='bold')
        ax3.legend(loc='upper left', fontsize=9)
        ax3.grid(True, alpha=0.3)
        ax3.xaxis.set_major_formatter(mdates.DateFormatter('%Y-%m-%d'))
        ax3.xaxis.set_major_locator(mdates.WeekdayLocator(interval=1))
        plt.setp(ax3.xaxis.get_majorticklabels(), rotation=45)
        
        # Print PnL summary
        total_pnl = plot_data['cumulative_pnl_after_fee'].iloc[-1]
        max_pnl = plot_data['cumulative_pnl_after_fee'].max()
        min_pnl = plot_data['cumulative_pnl_after_fee'].min()
        total_trades = plot_data['pos_change'].sum() / 2  # Each trade has entry and exit
        total_fees = plot_data['transaction_cost'].sum()
        
        # print(f"\n📊 PnL Summary ({start_date} to {end_date}):")
        # print(f"   Total PnL (after fee): {total_pnl:,.2f}")
        # print(f"   Max PnL:               {max_pnl:,.2f}")
        # print(f"   Min PnL:               {min_pnl:,.2f}")
        # print(f"   Total Fees Paid:       {total_fees:,.2f}")
        # print(f"   Estimated Trades:      {total_trades:.0f}")

    plt.tight_layout()
    plt.show()
    
    # Return plot_data for further analysis if needed
    if show_PnL:
        return plot_data[['Date', 'Close', 'pos', 'pnl', 'cumulative_pnl_after_fee']]


def visualize_long_short_predict_actual_point(data, start_date='2023-01-01', end_date='2023-01-01', 
                                               show_PnL=False, fee=0.3, prediction_col='prediction'):
    """
    Visualize long/short entry points with both actual and predicted price charts.
    
    Parameters:
    - data: DataFrame with 'Date', 'Close', 'pos', and prediction column
    - start_date: Start date for visualization
    - end_date: End date for visualization
    - show_PnL: If True, show cumulative PnL chart
    - fee: Transaction fee per trade (default: 0.3)
    - prediction_col: Column name for predicted prices (default: 'prediction')
    """
    mask = (data['Date'] >= start_date) & (data['Date'] <= end_date)
    plot_data = data[mask].copy()
    
    # Check if prediction column exists
    if prediction_col not in plot_data.columns:
        raise ValueError(f"Column '{prediction_col}' not found in data. Available columns: {list(plot_data.columns)}")
    
    plot_data['Long_Entry'] = (plot_data['pos'] == 1) & (plot_data['pos'].shift(1) != 1)
    plot_data['Long_Exit'] = (plot_data['pos'] != 1) & (plot_data['pos'].shift(1) == 1)
    
    plot_data['Short_Entry'] = (plot_data['pos'] == -1) & (plot_data['pos'].shift(1) != -1)
    plot_data['Short_Exit'] = (plot_data['pos'] != -1) & (plot_data['pos'].shift(1) == -1)
    
    # Calculate difference between actual and predicted
    plot_data['diff'] = plot_data['Close'] - plot_data[prediction_col]
    
    # Calculate PnL if requested
    if show_PnL:
        plot_data['price_change'] = plot_data['Close'].diff()
        plot_data['pnl'] = plot_data['pos'].shift(1) * plot_data['price_change']
        plot_data['pnl'] = plot_data['pnl'].fillna(0)
        plot_data['pos_change'] = plot_data['pos'].diff().abs()
        plot_data['transaction_cost'] = plot_data['pos_change'] * fee
        plot_data['transaction_cost'] = plot_data['transaction_cost'].fillna(0)
        plot_data['pnl_after_fee'] = plot_data['pnl'] - plot_data['transaction_cost']
        plot_data['cumulative_pnl'] = plot_data['pnl'].cumsum()
        plot_data['cumulative_pnl_after_fee'] = plot_data['pnl_after_fee'].cumsum()
        
        fig, axes = plt.subplots(4, 1, figsize=(16, 18), gridspec_kw={'height_ratios': [3, 1.5, 1, 2]})
    else:
        fig, axes = plt.subplots(3, 1, figsize=(16, 14), gridspec_kw={'height_ratios': [3, 1.5, 1]})
    
    # ==================== Plot 1: Actual vs Predicted Price ====================
    ax1 = axes[0]
    
    # Plot actual price
    ax1.plot(plot_data['Date'], plot_data['Close'], label='Actual Price', 
             color='#2196F3', linewidth=1.5, alpha=0.9)
    
    # Plot predicted price
    ax1.plot(plot_data['Date'], plot_data[prediction_col], label='Predicted Price', 
             color='#FF9800', linewidth=1.5, alpha=0.8, linestyle='--')
    
    # Mark Long entries (green triangle up)
    long_entries = plot_data[plot_data['Long_Entry']]
    ax1.scatter(long_entries['Date'], long_entries['Close'], 
                marker='^', color='#4CAF50', s=150, label='Long Entry', zorder=5, 
                edgecolors='darkgreen', linewidths=1)

    # Mark Long exits (green triangle down, hollow)
    long_exits = plot_data[plot_data['Long_Exit']]
    ax1.scatter(long_exits['Date'], long_exits['Close'], 
                marker='v', color='#4CAF50', s=100, label='Long Exit', zorder=5, 
                alpha=0.5, edgecolors='darkgreen', linewidths=1)

    # Mark Short entries (red triangle down)
    short_entries = plot_data[plot_data['Short_Entry']]
    ax1.scatter(short_entries['Date'], short_entries['Close'], 
                marker='v', color='#F44336', s=150, label='Short Entry', zorder=5, 
                edgecolors='darkred', linewidths=1)

    # Mark Short exits (red triangle up, hollow)
    short_exits = plot_data[plot_data['Short_Exit']]
    ax1.scatter(short_exits['Date'], short_exits['Close'], 
                marker='^', color='#F44336', s=100, label='Short Exit', zorder=5, 
                alpha=0.5, edgecolors='darkred', linewidths=1)

    # Shade long periods (green)
    in_long = plot_data['pos'] == 1
    ax1.fill_between(plot_data['Date'], plot_data['Close'].min(), plot_data['Close'].max(),
                    where=in_long, color='#4CAF50', alpha=0.1, label='Long Position')

    # Shade short periods (red)
    in_short = plot_data['pos'] == -1
    ax1.fill_between(plot_data['Date'], plot_data['Close'].min(), plot_data['Close'].max(),
                    where=in_short, color='#F44336', alpha=0.1, label='Short Position')

    ax1.set_ylabel('Price', fontsize=12)
    ax1.set_title(f'Kalman Crossover Strategy - Actual vs Predicted ({start_date} to {end_date})', 
                  fontsize=14, fontweight='bold')
    ax1.legend(loc='upper left', fontsize=9, ncol=2)
    ax1.grid(True, alpha=0.3)
    ax1.xaxis.set_major_formatter(mdates.DateFormatter('%Y-%m-%d'))
    ax1.xaxis.set_major_locator(mdates.WeekdayLocator(interval=1))
    plt.setp(ax1.xaxis.get_majorticklabels(), rotation=45)

    # ==================== Plot 2: Difference (Actual - Predicted) ====================
    ax2 = axes[1]
    
    ax2.plot(plot_data['Date'], plot_data['diff'], color='#9C27B0', linewidth=1)
    ax2.axhline(y=0, color='gray', linestyle='-', alpha=0.5)
    ax2.fill_between(plot_data['Date'], plot_data['diff'], 0,
                     where=(plot_data['diff'] >= 0), color='#4CAF50', alpha=0.4, label='Price > Predicted')
    ax2.fill_between(plot_data['Date'], plot_data['diff'], 0,
                     where=(plot_data['diff'] < 0), color='#F44336', alpha=0.4, label='Price < Predicted')
    
    ax2.set_ylabel('Difference', fontsize=12)
    ax2.set_title('Price - Prediction Difference (Crossover Signal)', fontsize=12, fontweight='bold')
    ax2.legend(loc='upper left', fontsize=9)
    ax2.grid(True, alpha=0.3)
    ax2.xaxis.set_major_formatter(mdates.DateFormatter('%Y-%m-%d'))
    ax2.xaxis.set_major_locator(mdates.WeekdayLocator(interval=1))
    plt.setp(ax2.xaxis.get_majorticklabels(), rotation=45)

    # ==================== Plot 3: Position Over Time ====================
    ax3 = axes[2]
    
    ax3.step(plot_data['Date'], plot_data['pos'], where='post', color='#333333', linewidth=1.5)
    ax3.fill_between(plot_data['Date'], plot_data['pos'], 0, 
                    where=(plot_data['pos'] > 0), step='post', color='#4CAF50', alpha=0.5, label='Long')
    ax3.fill_between(plot_data['Date'], plot_data['pos'], 0, 
                    where=(plot_data['pos'] < 0), step='post', color='#F44336', alpha=0.5, label='Short')
    ax3.axhline(y=0, color='gray', linestyle='-', alpha=0.5)
    ax3.set_ylabel('Position', fontsize=12)
    ax3.set_ylim(-1.5, 1.5)
    ax3.set_yticks([-1, 0, 1])
    ax3.set_yticklabels(['Short (-1)', 'Flat (0)', 'Long (1)'])
    ax3.set_title('Position Over Time', fontsize=12, fontweight='bold')
    ax3.legend(loc='upper left', fontsize=9)
    ax3.grid(True, alpha=0.3)
    ax3.xaxis.set_major_formatter(mdates.DateFormatter('%Y-%m-%d'))
    ax3.xaxis.set_major_locator(mdates.WeekdayLocator(interval=1))
    plt.setp(ax3.xaxis.get_majorticklabels(), rotation=45)

    # ==================== Plot 4: PnL (if show_PnL is True) ====================
    if show_PnL:
        ax4 = axes[3]
        
        ax4.plot(plot_data['Date'], plot_data['cumulative_pnl'], 
                 label='Cumulative PnL (before fee)', color='#2196F3', linewidth=1.5, alpha=0.7)
        ax4.plot(plot_data['Date'], plot_data['cumulative_pnl_after_fee'], 
                 label='Cumulative PnL (after fee)', color='#4CAF50', linewidth=2)
        
        ax4.fill_between(plot_data['Date'], plot_data['cumulative_pnl_after_fee'], 0,
                         where=(plot_data['cumulative_pnl_after_fee'] >= 0), 
                         color='#4CAF50', alpha=0.3, label='Profit')
        ax4.fill_between(plot_data['Date'], plot_data['cumulative_pnl_after_fee'], 0,
                         where=(plot_data['cumulative_pnl_after_fee'] < 0), 
                         color='#F44336', alpha=0.3, label='Loss')
        
        ax4.axhline(y=0, color='gray', linestyle='-', alpha=0.5)
        ax4.set_ylabel('Cumulative PnL', fontsize=12)
        ax4.set_xlabel('Date', fontsize=12)
        ax4.set_title('Cumulative Profit & Loss', fontsize=12, fontweight='bold')
        ax4.legend(loc='upper left', fontsize=9)
        ax4.grid(True, alpha=0.3)
        ax4.xaxis.set_major_formatter(mdates.DateFormatter('%Y-%m-%d'))
        ax4.xaxis.set_major_locator(mdates.WeekdayLocator(interval=1))
        plt.setp(ax4.xaxis.get_majorticklabels(), rotation=45)
        
        # Print summary
        total_pnl = plot_data['cumulative_pnl_after_fee'].iloc[-1]
        max_pnl = plot_data['cumulative_pnl_after_fee'].max()
        min_pnl = plot_data['cumulative_pnl_after_fee'].min()
        total_trades = plot_data['pos_change'].sum() / 2
        total_fees = plot_data['transaction_cost'].sum()
        
        # Calculate prediction metrics
        mae = np.abs(plot_data['diff']).mean()
        rmse = np.sqrt((plot_data['diff'] ** 2).mean())
        
        print(f"\n📊 Summary ({start_date} to {end_date}):")
        print(f"   Prediction MAE:        {mae:.4f}")
        print(f"   Prediction RMSE:       {rmse:.4f}")
        print(f"   Total PnL (after fee): {total_pnl:,.2f}")
        print(f"   Max PnL:               {max_pnl:,.2f}")
        print(f"   Min PnL:               {min_pnl:,.2f}")
        print(f"   Total Fees Paid:       {total_fees:,.2f}")
        print(f"   Estimated Trades:      {total_trades:.0f}")

    plt.tight_layout()
    plt.show()
    
    # Return plot_data for further analysis
    if show_PnL:
        return plot_data[['Date', 'Close', prediction_col, 'diff', 'pos', 'pnl', 'cumulative_pnl_after_fee']]
    else:
        return plot_data[['Date', 'Close', prediction_col, 'diff', 'pos']]


def plot_volume_price(data, start_date=None, end_date=None, interval='1min', show_ma=True, ma_period=20):
    """
    Plot volume and close price for the given data.
    
    Parameters:
    - data: DataFrame with 'Date', 'Close', 'Volume' columns
    - start_date: Start date for visualization (optional, defaults to first date in data)
    - end_date: End date for visualization (optional, defaults to last date in data)
    - interval: Data interval for title display (default: '1min')
    - show_ma: If True, show moving average on price chart (default: True)
    - ma_period: Period for moving average (default: 20)
    """
    # Filter data by date range
    plot_data = data.copy()
    
    if start_date is not None:
        plot_data = plot_data[plot_data['Date'] >= start_date]
    if end_date is not None:
        plot_data = plot_data[plot_data['Date'] <= end_date]
    
    if len(plot_data) == 0:
        print("No data found for the specified date range.")
        return
    
    # Create figure with 2 subplots sharing x-axis
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(16, 10), sharex=True, 
                                    gridspec_kw={'height_ratios': [2, 1], 'hspace': 0.05})
    
    # ==================== Plot 1: Close Price ====================
    ax1.plot(plot_data['Date'], plot_data['Close'], label='Close Price', 
             color='#2196F3', linewidth=1.2)
    
    # Add moving average if requested
    if show_ma and len(plot_data) >= ma_period:
        plot_data['MA'] = plot_data['Close'].rolling(window=ma_period).mean()
        ax1.plot(plot_data['Date'], plot_data['MA'], label=f'MA({ma_period})', 
                 color='#FF9800', linewidth=1, alpha=0.8)
    
    # Add high/low of the day markers
    plot_data['DateOnly'] = plot_data['Date'].dt.date
    daily_high = plot_data.groupby('DateOnly')['Close'].transform('max')
    daily_low = plot_data.groupby('DateOnly')['Close'].transform('min')
    
    ax1.fill_between(plot_data['Date'], daily_low, daily_high, 
                     color='#E3F2FD', alpha=0.3, label='Daily Range')
    
    ax1.set_ylabel('Close Price', fontsize=12)
    ax1.set_title(f'Price & Volume Chart ({interval} interval)', fontsize=14, fontweight='bold')
    ax1.legend(loc='upper left', fontsize=9)
    ax1.grid(True, alpha=0.3)
    
    # ==================== Plot 2: Volume ====================
    # Color bars based on price movement
    colors = []
    for i in range(len(plot_data)):
        if i == 0:
            colors.append('#4CAF50')  # Green for first bar
        else:
            if plot_data['Close'].iloc[i] >= plot_data['Close'].iloc[i-1]:
                colors.append('#4CAF50')  # Green for up
            else:
                colors.append('#F44336')  # Red for down
    
    ax2.bar(plot_data['Date'], plot_data['Volume'], color=colors, alpha=0.7, width=0.0005)
    
    # Add volume moving average
    if len(plot_data) >= ma_period:
        plot_data['Volume_MA'] = plot_data['Volume'].rolling(window=ma_period).mean()
        ax2.plot(plot_data['Date'], plot_data['Volume_MA'], 
                 color='#FF9800', linewidth=1.5, label=f'Volume MA({ma_period})')
    
    ax2.set_ylabel('Volume', fontsize=12)
    ax2.set_xlabel('Date/Time', fontsize=12)
    ax2.legend(loc='upper left', fontsize=9)
    ax2.grid(True, alpha=0.3)
    
    # Format x-axis based on data range
    date_range = (plot_data['Date'].max() - plot_data['Date'].min()).days
    
    if date_range <= 1:
        # Intraday view
        ax2.xaxis.set_major_formatter(mdates.DateFormatter('%H:%M'))
        ax2.xaxis.set_major_locator(mdates.HourLocator(interval=1))
    elif date_range <= 7:
        # Weekly view
        ax2.xaxis.set_major_formatter(mdates.DateFormatter('%m-%d %H:%M'))
        ax2.xaxis.set_major_locator(mdates.HourLocator(interval=6))
    else:
        # Longer view
        ax2.xaxis.set_major_formatter(mdates.DateFormatter('%Y-%m-%d'))
        ax2.xaxis.set_major_locator(mdates.DayLocator(interval=max(1, date_range // 10)))
    
    plt.setp(ax2.xaxis.get_majorticklabels(), rotation=45)
    
    plt.tight_layout()
    plt.show()


def plot_intraday_volume_price(data, date='2023-01-01', show_vwap=True):
    """
    Plot detailed intraday volume and price for a single trading day.
    
    Parameters:
    - data: DataFrame with 'Date', 'Open', 'High', 'Low', 'Close', 'Volume' columns
    - date: The specific date to visualize
    - show_vwap: If True, show VWAP (Volume Weighted Average Price)
    """
    import pandas as pd
    
    # Filter for the specific date
    plot_data = data[data['Date'].dt.date == pd.to_datetime(date).date()].copy()
    
    if len(plot_data) == 0:
        print(f"No data found for {date}. Please choose a valid trading date.")
        return
    
    # Calculate VWAP
    if show_vwap:
        plot_data['Typical_Price'] = (plot_data['High'] + plot_data['Low'] + plot_data['Close']) / 3
        plot_data['TP_Volume'] = plot_data['Typical_Price'] * plot_data['Volume']
        plot_data['Cumulative_TP_Volume'] = plot_data['TP_Volume'].cumsum()
        plot_data['Cumulative_Volume'] = plot_data['Volume'].cumsum()
        plot_data['VWAP'] = plot_data['Cumulative_TP_Volume'] / plot_data['Cumulative_Volume']
    
    # Create figure
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(16, 10), sharex=True,
                                    gridspec_kw={'height_ratios': [2, 1], 'hspace': 0.05})
    
    # ==================== Plot 1: Price with OHLC info ====================
    # Plot close price line
    ax1.plot(plot_data['Date'], plot_data['Close'], label='Close', 
             color='#2196F3', linewidth=1.5)
    
    # Plot high/low range
    ax1.fill_between(plot_data['Date'], plot_data['Low'], plot_data['High'],
                     color='#E3F2FD', alpha=0.5, label='High-Low Range')
    
    # Plot VWAP if requested
    if show_vwap:
        ax1.plot(plot_data['Date'], plot_data['VWAP'], label='VWAP',
                 color='#9C27B0', linewidth=1.5, linestyle='--')
    
    # Mark open and close
    ax1.scatter(plot_data['Date'].iloc[0], plot_data['Open'].iloc[0],
                marker='o', color='#4CAF50', s=100, label='Open', zorder=5)
    ax1.scatter(plot_data['Date'].iloc[-1], plot_data['Close'].iloc[-1],
                marker='s', color='#F44336', s=100, label='Close', zorder=5)
    
    ax1.set_ylabel('Price', fontsize=12)
    ax1.set_title(f'Intraday Price & Volume - {date}', fontsize=14, fontweight='bold')
    ax1.legend(loc='upper left', fontsize=9)
    ax1.grid(True, alpha=0.3)
    
    # ==================== Plot 2: Volume ====================
    colors = ['#4CAF50' if plot_data['Close'].iloc[i] >= plot_data['Open'].iloc[i] 
              else '#F44336' for i in range(len(plot_data))]
    
    ax2.bar(plot_data['Date'], plot_data['Volume'], color=colors, alpha=0.7, width=0.0005)
    
    # Highlight high volume bars (above average)
    avg_volume = plot_data['Volume'].mean()
    high_volume = plot_data[plot_data['Volume'] > avg_volume * 1.5]
    if len(high_volume) > 0:
        ax2.bar(high_volume['Date'], high_volume['Volume'], 
                color='#FF9800', alpha=0.8, width=0.0005, label='High Volume')
    
    ax2.axhline(y=avg_volume, color='#9C27B0', linestyle='--', alpha=0.7, label=f'Avg Volume')
    
    ax2.set_ylabel('Volume', fontsize=12)
    ax2.set_xlabel('Time', fontsize=12)
    ax2.legend(loc='upper left', fontsize=9)
    ax2.grid(True, alpha=0.3)
    ax2.xaxis.set_major_formatter(mdates.DateFormatter('%H:%M'))
    ax2.xaxis.set_major_locator(mdates.MinuteLocator(interval=30))
    plt.setp(ax2.xaxis.get_majorticklabels(), rotation=45)
    
    plt.tight_layout()
    plt.show()
    
def plot_regime_and_price(
    df: pd.DataFrame,
    price_col: str = "Close",
    regime_col: str = "regime_oracle_str",
    figsize: Tuple[float, float] = (14, 6),
    title: str = "Close Price & Regime (Bull / Neutral / Bear)",
    save_path: Optional[str] = None,
) -> None:
    """Plot close price with regime shown as colored background."""
    df = df.sort_index()
    x = df.index
    price = df[price_col].astype(float)
    regime = df[regime_col]

    fig, ax = plt.subplots(figsize=figsize)

    # Colored background by regime: find contiguous segments
    regime_codes = regime.map({"bull": 1, "neutral": 0, "bear": -1}).fillna(0)
    boundaries = np.where(np.diff(regime_codes.values, prepend=regime_codes.iloc[0]) != 0)[0]
    boundaries = np.r_[0, boundaries, len(regime_codes)]

    bg_colors = {
        "bull": (0.20, 0.40, 0.20),    # Deep Green
        "bear": (0.50, 0.15, 0.15),    # Deep Red
        "neutral": (0.30, 0.30, 0.35)  # Muted Dark Grey/Blue
    }
    line_colors = {"bull": "#0d7d0d", "bear": "#c0392b", "neutral": "#5d6d7e"}  # green, red, gray
    legend_added = {"bull": False, "bear": False, "neutral": False}
    for i in range(len(boundaries) - 1):
        start_idx, end_idx = boundaries[i], boundaries[i + 1]
        lab = regime.iloc[start_idx]
        if lab not in bg_colors:
            lab = "neutral"
        ax.axvspan(
            x[start_idx],
            x[end_idx - 1] if end_idx > start_idx else x[start_idx],
            color=bg_colors.get(lab, bg_colors["neutral"]),
            alpha=0.5,
            zorder=0,
        )
        # Price line segment colored by regime
        seg_x = x[start_idx:end_idx]
        seg_price = price.iloc[start_idx:end_idx]
        lc = line_colors.get(lab, line_colors["neutral"])
        label = f"Close ({lab})" if not legend_added.get(lab, False) else None
        if label:
            legend_added[lab] = True
        ax.plot(seg_x, seg_price, color=lc, linewidth=0.9, label=label, zorder=1)
    ax.set_xlabel("Date")
    ax.set_ylabel("Close Price")
    ax.set_title(title)
    ax.legend(loc="upper left")
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))
    ax.xaxis.set_major_locator(mdates.MonthLocator(interval=3))
    plt.xticks(rotation=45)
    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.show()
    