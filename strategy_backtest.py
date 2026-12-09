import pandas as pd
import pandas_ta as ta
import numpy as np
from backtesting import Backtest, Strategy
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
import multiprocessing as mp
import os

# Configure plotting settings for consistent visualization across all charts
plt.rcParams['font.family'] = 'Times New Roman'  # Set font to Times New Roman for professional appearance
plt.rcParams['font.size'] = 12  # Set font size to 12 for readability
# Suppress non-critical warnings to reduce console clutter
warnings.filterwarnings('ignore', category=UserWarning)  # Ignore UserWarnings from libraries
warnings.filterwarnings('ignore', category=RuntimeWarning)  # Ignore RuntimeWarnings, e.g., division by zero

# Configure multiprocessing to ensure compatibility with Windows
# 'spawn' method is used to avoid issues with forked processes on Windows
mp.set_start_method('spawn', force=True)
from backtesting import Pool
Pool = mp.Pool  # Alias for multiprocessing Pool to parallelize backtesting if needed

class MyStrategy(Strategy):
    """
    A trading strategy combining Relative Strength Index (RSI), Bollinger Bands, and Average True Range (ATR).
    The strategy buys when price crosses above the lower Bollinger Band and RSI is above a threshold,
    and sells when price crosses below the upper Bollinger Band and RSI is below a threshold.
    Stop-loss and take-profit are set based on ATR multiples.
    """
    
    # Configurable parameters for the strategy
    rsi_period = 14  # Period for RSI calculation
    bb_window = 20  # Period for Bollinger Bands calculation
    bb_std = 2  # Number of standard deviations for Bollinger Bands
    rsi_buy_threshold = 40  # RSI threshold for buy signals
    rsi_sell_threshold = 60  # RSI threshold for sell signals
    sl_atr_mult = 1.5  # Multiplier for stop-loss based on ATR
    tp_atr_mult = 2.5  # Multiplier for take-profit based on ATR
    trade_size = 0.1  # Position size as a fraction of available capital

    def init(self):
        """
        Initialize technical indicators (RSI, Bollinger Bands, ATR) for the strategy.
        Validates input data for NaN, infinity, or invalid values before computing indicators.
        Indicators are registered using self.I to ensure they are synchronized with the backtesting framework.
        """
        close = self.data.Close.s  # Close prices as pandas Series
        high = self.data.High.s    # High prices as pandas Series
        low = self.data.Low.s      # Low prices as pandas Series
        
        # Validate input data to ensure it is clean and usable
        if np.any(np.isnan(close)) or np.any(np.isinf(close)) or np.any(close <= 0):
            raise ValueError("Close price data contains NaN, infinite, or invalid (zero/negative) values")
        if np.any(np.isnan(high)) or np.any(np.isinf(high)) or np.any(high <= 0):
            raise ValueError("High price data contains NaN, infinite, or invalid (zero/negative) values")
        if np.any(np.isnan(low)) or np.any(np.isinf(low)) or np.any(low <= 0):
            raise ValueError("Low price data contains NaN, infinite, or invalid (zero/negative) values")
        
        # Calculate RSI (Relative Strength Index) to measure momentum
        try:
            rsi_series = ta.rsi(close, self.rsi_period)
            if rsi_series is None or rsi_series.isna().all():
                raise ValueError(f"RSI calculation with period {self.rsi_period} failed. Output is None or all NaN.")
            print(f"Length of RSI series: {len(rsi_series)}")
            self.rsi = self.I(ta.rsi, close, self.rsi_period)
        except Exception as e:
            raise ValueError(f"Error in RSI calculation: {str(e)}")
        
        # Calculate Bollinger Bands to identify volatility and price boundaries
        try:
            bb = ta.bbands(close, length=self.bb_window, std=self.bb_std, plot=False)
            if bb is None or bb.isna().all().any():
                raise ValueError(f"Bollinger Bands calculation with period {self.bb_window} failed")
            print(f"Length of Bollinger Bands series: {len(bb)}")
            self.bb = self.I(ta.bbands, close, self.bb_window, self.bb_std, plot=False)
            self.bb_upper = self.I(lambda: self.bb[2], name='Upper Band')
            self.bb_lower = self.I(lambda: self.bb[0], name='Lower Band')
        except Exception as e:
            raise ValueError(f"Error in Bollinger Bands calculation: {str(e)}")
        
        # Calculate ATR (Average True Range) to measure volatility for stop-loss and take-profit
        try:
            atr_series = ta.atr(high, low, close, length=14)
            if atr_series is None or atr_series.isna().all():
                raise ValueError("ATR calculation failed. Output is None or all NaN.")
            print(f"Length of ATR series: {len(atr_series)}")
            self.atr = self.I(ta.atr, high, low, close)
        except Exception as e:
            raise ValueError(f"Error in ATR calculation: {str(e)}")

    def next(self):
        """
        Execute trading logic for each data point in the backtest.
        Checks for entry/exit signals based on price crossing Bollinger Bands and RSI thresholds.
        Applies stop-loss and take-profit based on ATR multiples.
        """
        # Skip trading until enough data points are available for indicators
        if len(self.data.Close) < max(self.rsi_period, self.bb_window, 14):  # 14 for ATR
            return
            
        price = self.data.Close[-1]  # Current close price
        rsi = self.rsi[-1]  # Current RSI value
        lower_band = self.bb_lower[-1]  # Current lower Bollinger Band
        upper_band = self.bb_upper[-1]  # Current upper Bollinger Band
        atr = self.atr[-1]  # Current ATR value

        # Calculate stop-loss and take-profit distances
        sl = atr * self.sl_atr_mult  # Stop-loss distance
        tp = atr * self.tp_atr_mult  # Take-profit distance

        # Close existing positions based on RSI overbought/oversold conditions
        if self.position:
            if self.position.is_long and rsi > 70:  # Close long position if RSI indicates overbought
                self.position.close()
            elif self.position.is_short and rsi < 30:  # Close short position if RSI indicates oversold
                self.position.close()

        # Open new long position if price crosses above lower Bollinger Band and RSI is above threshold
        elif price > lower_band and self.data.Close[-2] < self.bb_lower[-2] and rsi > self.rsi_buy_threshold:
            self.buy(size=self.trade_size, sl=price - sl, tp=price + tp)

        # Open new short position if price crosses below upper Bollinger Band and RSI is below threshold
        elif price < upper_band and self.data.Close[-2] > self.bb_upper[-2] and rsi < self.rsi_sell_threshold:
            self.sell(size=self.trade_size, sl=price + sl, tp=price - tp)

def load_data(file_path, condition, expected_start, expected_end, resample_to_1h=False):
    """
    Load and preprocess CSV data into a pandas DataFrame for a specific market condition.
    Validates column names, converts data types, handles missing values, and ensures data integrity.
    Optionally resamples data to 1-hour intervals if specified (e.g., for Downward condition).
    Returns a cleaned DataFrame indexed by timestamp.
    
    Parameters:
        file_path (str): Path to the CSV file
        condition (str): Market condition (Upward, Downward, Sideways)
        expected_start (str): Expected start date (e.g., '2021-11-10')
        expected_end (str): Expected end date (e.g., '2022-11-10')
        resample_to_1h (bool): Whether to resample data to 1-hour intervals
    """
    try:
        # Read and display the first 100 lines of the CSV file for debugging
        with open(file_path, 'r') as file:
            print(f"First 100 lines of file {file_path} ({condition}):")
            print(''.join(file.readlines()[:100]))
        
        # Load CSV data into a pandas DataFrame
        data = pd.read_csv(file_path)
        print(f"Raw data loaded for {condition}:")
        print(data.head())
        
        # Validate column names against expected structure
        expected_columns = ["Timestamp", "Open", "High", "Low", "Close", "Volume"]
        if list(data.columns) != expected_columns:
            print(f"Warning: File columns {data.columns} do not match expected columns {expected_columns} for {condition}")
            data.columns = expected_columns  # Force column names to match expected
        
        # Convert Timestamp column to datetime format
        data['Timestamp'] = pd.to_datetime(data['Timestamp'], errors='coerce')
        if data['Timestamp'].isna().any():
            print(f"Warning: Some Timestamps could not be converted to datetime in {file_path} for {condition}. Expected format: YYYY-MM-DD HH:MM:SS.")
            print(f"Invalid Timestamps:\n{data[data['Timestamp'].isna()]['Timestamp']}")
        
        # Convert price and volume columns to numeric, coercing errors to NaN
        for col in ['Open', 'High', 'Low', 'Close', 'Volume']:
            data[col] = pd.to_numeric(data[col], errors='coerce')
        
        # Handle missing (NaN) values by dropping incomplete rows
        if data.isna().any().any():
            print(f"Warning: Missing (NaN) values found in {file_path} for {condition}. Dropping incomplete rows.")
            print(f"Number of rows with NaN:\n{data.isna().sum()}")
        data = data.dropna().set_index('Timestamp').sort_index()
        
        # Ensure the DataFrame is not empty after preprocessing
        if data.empty:
            raise ValueError(f"DataFrame is empty after preprocessing for {condition}. Please check the input file {file_path}.")
        
        # Validate Close prices to ensure no infinite or non-positive values
        if np.any(np.isinf(data['Close'].values)) or np.any(data['Close'] <= 0):
            raise ValueError(f"Close price data contains invalid values (infinite or zero/negative) for {condition}")
        
        # Filter data to the expected time period
        data = data[(data.index >= expected_start) & (data.index <= expected_end)]
        
        # Resample to 1-hour intervals if specified (e.g., for Downward condition)
        if resample_to_1h:
            data = data.resample('1h').agg({
                'Open': 'first',  # Take first Open price in each 1-hour period
                'High': 'max',    # Take maximum High price
                'Low': 'min',     # Take minimum Low price
                'Close': 'last',  # Take last Close price
                'Volume': 'sum'   # Sum Volume over the period
            }).dropna()
        
        # Print data range and size for debugging
        print(f"Data time range for {condition}:")
        print(f"Earliest timestamp: {data.index.min()}")
        print(f"Latest timestamp: {data.index.max()}")
        print(f"Total number of rows: {len(data)}")
        print(f"Processed data for {condition}:")
        print(data.head())
        
        # Validate that data covers the expected period
        if data.empty:
            print(f"Warning: No data available for {condition} in {file_path}. Expected period: {expected_start} to {expected_end}.")
        else:
            # Check time intervals for debugging
            time_diffs = data.index.to_series().diff().dropna()
            print(f"Time intervals for {condition}:\n{time_diffs.value_counts().head()}")
        
        return data
    
    except Exception as e:
        print(f"Error reading file {file_path} for {condition}: {str(e)}")
        return None

def load_market_data():
    """
    Load data for each market condition from separate CSV files.
    Returns a dictionary with DataFrames for Upward, Downward, Sideways, and Optimization conditions.
    Downward data is resampled from 5-hour to 1-hour intervals.
    """
    try:
        # Define file paths and expected periods for each market condition
        market_files = {
            'Downward': {
                'file_path': 'data/btc-downward.csv',
                'start': '2021-11-10',
                'end': '2022-11-10',
                'resample_to_1h': True  # Resample 5-hour data to 1-hour
            },
            'Upward': {
                'file_path': 'data/btc-upward.csv',
                'start': '2023-03-15',
                'end': '2024-03-15',
                'resample_to_1h': False  # 1-hour data, no resampling neededa
            },
            'Sideways': {
                'file_path': 'data/btc-sideways.csv',
                'start': '2022-08-01',
                'end': '2023-08-01',
                'resample_to_1h': False  # 1-hour data, no resampling needed
            }
        }
        
        market_data = {}
        combined_data = []  # For Optimization condition
        
        # Load and process each file
        for condition, config in market_files.items():
            data = load_data(
                file_path=config['file_path'],
                condition=condition,
                expected_start=config['start'],
                expected_end=config['end'],
                resample_to_1h=config['resample_to_1h']
            )
            if data is None or data.empty:
                print(f"Warning: Failed to load or empty data for {condition}. Skipping.")
                continue
            market_data[condition] = data
            combined_data.append(data)  # Collect for Optimization
        
        # Combine all data for Optimization condition
        if combined_data:
            combined_df = pd.concat(combined_data).sort_index()
            print(f"Combined data for Optimization:")
            print(f"Earliest timestamp: {combined_df.index.min()}")
            print(f"Latest timestamp: {combined_df.index.max()}")
            print(f"Total number of rows: {len(combined_df)}")
            market_data['Optimization'] = combined_df
        else:
            print("Warning: No data available for Optimization condition.")
        
        return market_data
    
    except Exception as e:
        print(f"Error loading market data: {str(e)}")
        return {}

def calculate_sqn(stats):
    """
    Calculate the System Quality Number (SQN) to evaluate strategy performance.
    SQN is computed as the mean return divided by the standard deviation of returns, scaled by the square root of the number of trades.
    Returns 0 if there are insufficient trades or if the standard deviation is zero/NaN.
    """
    trades = stats['_trades']  # Extract trade data from backtest statistics
    if trades is None or len(trades) < 2:
        return 0  # Return 0 if there are fewer than 2 trades
    
    returns = trades['ReturnPct']  # Percentage returns of trades
    mean_return = returns.mean()  # Average return
    std_return = returns.std()  # Standard deviation of returns
    
    if std_return == 0 or np.isnan(std_return):
        return 0  # Return 0 if standard deviation is zero or NaN
        
    return (mean_return / std_return) * np.sqrt(len(trades))  # Calculate SQN

def run_backtest(data, strategy_class, optimize=False, file_name=''):
    """
    Run a backtest or optimization for the given data using the specified strategy.
    Supports parameter optimization if optimize=True, otherwise runs a single backtest.
    Returns backtest statistics and the Backtest object.
    """
    try:
        print(f"Starting backtest for {file_name}...")
        # Initialize Backtest with high initial capital and realistic commission
        bt = Backtest(data, strategy_class, 
                     cash=1000000,  # High initial capital to avoid cash constraints
                     commission=0.001,  # 0.1% commission per trade
                     exclusive_orders=True)  # Prevent multiple simultaneous orders
        
        if optimize:
            print(f"Running optimization for {file_name}...")
            # Optimize strategy parameters using a grid search with random sampling
            stats = bt.optimize(
                rsi_period=range(10, 21, 2),  # RSI periods: 10, 12, 14, 16, 18, 20
                bb_window=range(10, 31, 5),  # Bollinger Bands periods: 10, 15, 20, 25, 30
                bb_std=[1.5, 2.0, 2.5],  # Bollinger Bands standard deviations
                rsi_buy_threshold=range(30, 50, 5),  # RSI buy thresholds: 30, 35, 40, 45
                rsi_sell_threshold=range(50, 70, 5),  # RSI sell thresholds: 50, 55, 60, 65
                sl_atr_mult=[1.0, 1.5, 2.0],  # Stop-loss ATR multipliers
                tp_atr_mult=[2.0, 2.5, 3.0],  # Take-profit ATR multipliers
                maximize='Return [%]',  # Optimize for maximum return percentage
                max_tries=50  # Limit to 50 random combinations for efficiency
            )
            # Check if the number of trades meets the minimum requirement
            if stats['_trades'].size < 50:
                print(f"Warning: Only {stats['_trades'].size} trades for {file_name}. Minimum 50 trades required.")
        else:
            print(f"Running backtest without optimization for {file_name}...")
            stats = bt.run()  # Run a single backtest with default parameters
            if stats['_trades'].size < 50:
                print(f"Warning: Only {stats['_trades'].size} trades for {file_name}. Minimum 50 trades required.")
        
        print(f"Backtest completed for {file_name}.")
        stats['SQN'] = calculate_sqn(stats)  # Add SQN to backtest statistics
        return stats, bt
    
    except Exception as e:
        print(f"Error in backtest for {file_name}: {str(e)}")
        return None, None

def save_results_table(stats_dict, filename_prefix='market_analysis'):
    """
    Save performance metrics for different market conditions to a CSV file.
    Metrics include Return, Sharpe Ratio, Win Rate, Total Trades, and SQN.
    Returns a DataFrame with the results.
    """
    try:
        # Create a DataFrame with performance metrics for each market condition
        results_df = pd.DataFrame({
            'Market Condition': stats_dict.keys(),
            'Return [%]': [stats['Return [%]'] for stats in stats_dict.values()],
            'Sharpe Ratio': [stats['Sharpe Ratio'] for stats in stats_dict.values()],
            'Win Rate (%)': [stats['Win Rate (Daily)'] * 100 if 'Win Rate (Daily)' in stats else 0 for stats in stats_dict.values()],
            'Total Trades': [stats['_trades'].size for stats in stats_dict.values()],
            'SQN': [stats['SQN'] for stats in stats_dict.values()]
        })
        results_path = f'{filename_prefix}_metrics.csv'  # Output CSV file path
        results_df.to_csv(results_path, index=False)  # Save DataFrame to CSV
        if os.path.exists(results_path):
            print(f"Performance metrics saved to {results_path}")
        else:
            print(f"Error: File {results_path} could not be saved.")
        return results_df
    except Exception as e:
        print(f"Error saving results table: {str(e)}")
        return None

def plot_charts(stats_dict, filename_prefix='result'):
    """
    Generate and save three types of charts for each market condition:
    1. Equity Curve: Shows the growth of capital over time.
    2. Boxplot: Displays the distribution of trade returns.
    3. Heatmap: Shows the correlation between performance metrics across conditions.
    Ensures robust handling of edge cases to prevent empty or invalid plots.
    """
    try:
        # Collect performance metrics for all market conditions into a single DataFrame
        metrics_data = []
        for condition, stats in stats_dict.items():
            metrics_data.append({
                'Market Condition': condition,
                'Return [%]': stats['Return [%]'] if not np.isnan(stats['Return [%]']) else 0,
                'Sharpe Ratio': stats['Sharpe Ratio'] if not np.isnan(stats['Sharpe Ratio']) else 0,
                'Win Rate (%)': (stats['Win Rate (Daily)'] * 100 if 'Win Rate (Daily)' in stats else 0) if not np.isnan(stats.get('Win Rate (Daily)', 0)) else 0,
                'Total Trades': stats['_trades'].size if stats['_trades'] is not None else 0,
                'SQN': stats['SQN'] if not np.isnan(stats['SQN']) else 0
            })
        metrics = pd.DataFrame(metrics_data)
        
        # Print metrics DataFrame for debugging
        print("\nMetrics DataFrame for Heatmap:")
        print(metrics)
        
        # Check if the metrics DataFrame has enough data for meaningful analysis
        if metrics.empty or len(metrics) < 2:
            print("Warning: Cannot create heatmap. Fewer than 2 market conditions available.")
            return
        
        # Generate plots for each market condition
        for condition, stats in stats_dict.items():
            prefix = f"{filename_prefix}_{condition.lower().replace(' ', '_')}"
            
            # Plot Equity Curve to visualize capital growth
            plt.figure(figsize=(10, 6))
            stats['_equity_curve'].Equity.plot(title=f'Equity Curve - {condition}')
            plt.xlabel('Time')
            plt.ylabel('Equity ($)')
            plt.legend(['Equity'], loc='lower center')
            equity_path = f'{prefix}_equity.png'
            plt.savefig(equity_path)
            plt.close()
            if os.path.exists(equity_path):
                print(f"Equity chart saved to {equity_path}")
            else:
                print(f"Error: File {equity_path} could not be saved.")
            
            # Plot Boxplot to show the distribution of trade returns
            trades = stats['_trades']
            if trades is not None and len(trades) > 0:
                plt.figure(figsize=(8, 6))
                sns.boxplot(y=trades['ReturnPct'] * 100)
                plt.title(f'Boxplot of Trade Returns (%) - {condition}')
                plt.ylabel('Return (%)')
                plt.legend(['Returns'], loc='lower center')
                boxplot_path = f'{prefix}_boxplot.png'
                plt.savefig(boxplot_path)
                plt.close()
                if os.path.exists(boxplot_path):
                    print(f"Boxplot chart saved to {boxplot_path}")
                else:
                    print(f"Error: File {boxplot_path} could not be saved.")
            else:
                print(f"Warning: No trades available for Boxplot in {condition}.")
        
        # Generate Heatmap to show correlation of performance metrics across all conditions
        numeric_metrics = metrics[['Return [%]', 'Sharpe Ratio', 'Win Rate (%)', 'Total Trades', 'SQN']].dropna()
        if len(numeric_metrics) >= 2:
            # Filter out columns with insufficient variation or all NaN values
            valid_columns = [col for col in numeric_metrics.columns if numeric_metrics[col].std() > 1e-6 and not numeric_metrics[col].isna().all()]
            if len(valid_columns) >= 2:
                correlation_matrix = numeric_metrics[valid_columns].corr()
                if not correlation_matrix.empty and not correlation_matrix.isna().all().all():
                    plt.figure(figsize=(8, 6))
                    sns.heatmap(correlation_matrix, annot=True, cmap='coolwarm', center=0, vmin=-1, vmax=1)
                    plt.title('Correlation Heatmap of Performance Metrics - All Conditions')
                    heatmap_path = f'{filename_prefix}_heatmap.png'
                    plt.savefig(heatmap_path)
                    plt.close()
                    if os.path.exists(heatmap_path):
                        print(f"Heatmap chart saved to {heatmap_path}")
                    else:
                        print(f"Error: File {heatmap_path} could not be saved.")
                else:
                    print("Warning: Cannot create heatmap. Correlation matrix is empty or contains only NaN values.")
            else:
                print(f"Warning: Cannot create heatmap. Fewer than 2 valid columns with sufficient variation: {valid_columns}")
        else:
            print("Warning: Cannot create heatmap. Fewer than 2 valid rows after dropping NaN values.")
    
    except Exception as e:
        print(f"Error in plotting charts: {str(e)}")

def main():
    """
    Main execution function to orchestrate data loading, backtesting, and visualization.
    Loads data from three separate CSV files (btc-upward.csv, btc-downward.csv, btc-sideways.csv),
    runs backtests for each market condition using MyStrategy, saves results, and generates charts.
    Handles errors gracefully and provides detailed debugging output.
    """
    try:
        # Print the current working directory for reference
        print("Current working directory:", os.getcwd())
        
        # Load data for all market conditions
        print("\nLoading market data...")
        market_data = load_market_data()
        if not market_data:
            print("Error: Failed to load market data")
            return
        
        # Run backtests for each market condition
        stats_dict = {}
        bt_dict = {}
        for condition, data_subset in market_data.items():
            if data_subset.empty:
                print(f"Warning: No data available for {condition}. Skipping backtest.")
                continue
            
            # Run backtest, optimizing parameters only for the 'Optimization' condition
            optimize = (condition == 'Optimization')
            stats, bt = run_backtest(data_subset, MyStrategy, optimize=optimize, file_name=condition)
            if stats is None or bt is None:
                print(f"Error: Backtest failed for {condition}")
                continue
            
            stats_dict[condition] = stats
            bt_dict[condition] = bt
        
        # Save performance metrics to a CSV file
        if stats_dict:
            results_df = save_results_table(stats_dict)
            if results_df is not None:
                print("\nPerformance metrics table:")
                print(results_df)
        else:
            print("Error: No backtest results available to save.")
        
        # Generate and save charts for all conditions
        if stats_dict:
            plot_charts(stats_dict)
        
        # Save an interactive HTML chart for the Optimization condition
        if 'Optimization' in bt_dict:
            html_path = os.path.join(os.getcwd(), 'MyStrategy.html')
            print(f"Saving interactive chart to: {html_path}")
            bt_dict['Optimization'].plot(filename=html_path)
            if os.path.exists(html_path):
                print(f"Interactive chart successfully saved to {html_path}")
            else:
                print(f"Error: File {html_path} could not be saved.")
        
    except Exception as e:
        print(f"Unexpected error: {str(e)}")

if __name__ == "__main__":
    main()