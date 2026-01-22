import yfinance as yf
import pandas as pd
import numpy as np
import os
from sklearn.preprocessing import MinMaxScaler
from sklearn.model_selection import train_test_split
from statsmodels.tsa.stattools import adfuller
import warnings
warnings.filterwarnings('ignore')

def clean_stock_data(df):
    """
    Handles missing values and duplicates (in case they exist).
    """

    # Remove duplicates
    df = df.drop_duplicates(subset=["date"])

    # Fill missing numeric data using forward fill (common for time series)
    df = df.sort_values(by="date")
    df = df.ffill()

    df = df.reset_index(drop=True)

    return df


def handle_missing_values(df, method='ffill'):
    """
    Handles missing values in stock data.
    
    Args:
        df: DataFrame with stock data
        method: 'ffill' (forward fill) or 'interpolate'
    
    Returns:
        DataFrame with missing values filled
    """
    print(f"Missing values before handling:\n{df.isnull().sum()}")
    
    if method == 'ffill':
        df = df.ffill()
    elif method == 'interpolate':
        df = df.interpolate(method='linear')
    
    print(f"Missing values after handling:\n{df.isnull().sum()}\n")
    return df


def feature_engineering(df):
    """
    Extracts useful features like moving averages and daily returns.
    
    Args:
        df: DataFrame with 'close' column
    
    Returns:
        DataFrame with new engineered features
    """
    print("Adding engineered features")
    
    df['7_day_MA'] = df['close'].rolling(window=7).mean()
    df['50_day_MA'] = df['close'].rolling(window=50).mean()
    df['Daily_Return'] = df['close'].pct_change()
    
    df = df.dropna()
    
    print(f"New features added. DataFrame shape: {df.shape}\n")
    return df


def scale_data(df, feature_column='close', feature_range=(0, 1)):
    """
    Scales data using MinMax Scaling for LSTM model.
    
    Args:
        df: DataFrame with data to scale
        feature_column: Column name to scale
        feature_range: Tuple (min, max) for scaling range
    
    Returns:
        tuple: (scaled_data array, scaler object)
    """
    print(f"Scaling '{feature_column}' data")
    
    scaler = MinMaxScaler(feature_range=feature_range)
    scaled_data = scaler.fit_transform(df[[feature_column]].values)
    
    print(f"Data scaled to range {feature_range}\n")
    return scaled_data, scaler


def check_stationarity(series, column_name='Close'):
    """
    Checks for stationarity using Augmented Dickey-Fuller (ADF) test.
    
    A stationary time series has constant mean and variance.
    
    Args:
        series: Time series data (pandas Series)
        column_name: Name of the column for display
    
    Returns:
        bool: True if stationary (p-value < 0.05), False otherwise
    """
    print(f"ADF Stationarity Test for {column_name}")
    
    result = adfuller(series.dropna())
    
    print(f"ADF Statistic: {result[0]:.6f}")
    print(f"p-value: {result[1]:.6f}")
    print(f"Critical Values:")
    for key, value in result[4].items():
        print(f"\t{key}: {value:.3f}")
    
    is_stationary = result[1] < 0.05
    
    if is_stationary:
        print(f"Result: The series is STATIONARY (p-value < 0.05)")
    else:
        print(f"Result: The series is NOT STATIONARY (p-value > 0.05)")
        print(f"Consider applying differencing for modeling")
    
    print(f"{'='*50}\n")
    return is_stationary


def create_dataset(dataset, look_back=30):
    """
    Creates sequences for LSTM model training.
    
    Args:
        dataset: 1D or 2D array of data
        look_back: Number of previous time steps to use as input variables (default: 30)
    
    Returns:
        tuple: (X, Y) arrays for model training
    """
    X, Y = [], []
    
    for i in range(len(dataset) - look_back):
        X.append(dataset[i:(i + look_back)])
        Y.append(dataset[i + look_back])
    
    return np.array(X), np.array(Y)


def train_test_split_timeseries(X, Y, test_size=0.2, shuffle=False):
    """
    Splits time series data into train and test sets (80:20 ratio).
    
    Args:
        X: Feature array
        Y: Target array
        test_size: Proportion of data for testing (default: 0.2)
        shuffle: Whether to shuffle data (default: False for time series)
    
    Returns:
        tuple: (trainX, testX, trainY, testY)
    """
    print(f"Splitting data into train ({1-test_size:.0%}) and test ({test_size:.0%}) sets...")
    
    trainX, testX, trainY, testY = train_test_split(
        X, Y, test_size=test_size, shuffle=shuffle
    )
    
    print(f"Training set size: {len(trainX)}")
    print(f"Testing set size: {len(testX)}\n")
    
    return trainX, testX, trainY, testY


def full_preprocessing_pipeline(df, look_back=30, test_size=0.2, feature_column='close'):
    """
    Complete data preprocessing pipeline combining all steps.
    
    Args:
        df: Raw DataFrame with stock data
        look_back: Window size for LSTM sequences
        test_size: Proportion of data for testing
        feature_column: Column to use for modeling
    
    Returns:
        dict: Dictionary containing processed data and scalers
    """
    print("STARTING DATA PREPROCESSING PIPELINE")
    
    # Step 1: Handle Missing Values
    print("STEP 1: Handling Missing Values")
    df = handle_missing_values(df, method='ffill')
    
    # Step 2: Feature Engineering
    print("STEP 2: Feature Engineering")
    df = feature_engineering(df)
    
    # Step 3: Check Stationarity
    print("STEP 3: Checking Stationarity")
    is_stationary = check_stationarity(df[feature_column], column_name=feature_column)
    
    # Step 4: Scale Data
    print("STEP 4: Scaling Data")
    scaled_data, scaler = scale_data(df, feature_column=feature_column, feature_range=(0, 1))
    
    # Step 5: Create LSTM Sequences
    print("STEP 5: Creating LSTM Sequences")
    X, Y = create_dataset(scaled_data, look_back=look_back)
    print(f"Sequences created - X shape: {X.shape}, Y shape: {Y.shape}\n")
    
    # Step 6: Train-Test Split
    print("STEP 6: Train-Test Split")
    trainX, testX, trainY, testY = train_test_split_timeseries(
        X, Y, test_size=test_size, shuffle=False
    )
    
    print("DATA PREPROCESSING COMPLETED SUCCESSFULLY!")
    
    return {
        'df': df,
        'scaled_data': scaled_data,
        'scaler': scaler,
        'X': X,
        'Y': Y,
        'trainX': trainX,
        'testX': testX,
        'trainY': trainY,
        'testY': testY,
        'is_stationary': is_stationary,
        'look_back': look_back
    }


def download_single_stock(ticker, start_date, end_date, save_csv=False, base_dir="data/stocks", retries=3):
    """
    Download and format data for a single stock.
    Returns a clean DataFrame with standardized column names.
    """
    os.makedirs(base_dir, exist_ok=True)

    for attempt in range(retries):
        try:
            df = yf.download(ticker, start=start_date, end=end_date)

            if not df.empty:
                df = df.reset_index()

                df = df[["Date", "Open", "High", "Low", "Close", "Volume"]]
                df.columns = ["date", "open", "high", "low", "close", "volume"]

                df = clean_stock_data(df)

                if save_csv:
                    csv_path = os.path.join(base_dir, f"{ticker}.csv")

                    # Clear existing CSV (overwrite)
                    open(csv_path, "w").close()

                    # Save new CSV
                    df.to_csv(csv_path, index=False)
                    print(f"Saved: {csv_path}")

        except Exception as e:
            print(f"Attempt {attempt+1} failed for {ticker}: {e}")

    return pd.DataFrame()


def download_multiple_stocks(ticker_list, years_back=5, save_csv=False, base_dir="data/stocks"):
    """
    Downloads data for multiple tickers and returns a combined DataFrame.
    Optionally saves the combined dataset to a CSV file.
    """
    # end_date = datetime.today().strftime("%Y-%m-%d")
    # start_date = (datetime.today() - timedelta(days=years_back * 365)).strftime("%Y-%m-%d")

    end_date = "2025-11-01"
    start_date = "2020-11-01"

    os.makedirs(base_dir, exist_ok=True)

    for ticker in ticker_list:
        print(f"Downloading {ticker} ...")
        download_single_stock(ticker, start_date, end_date, save_csv, base_dir)

if __name__ == "__main__":
    # Example usage for data collection and preprocessing
    tickers = ["AAPL", "MSFT", "GOOGL"]
    
    # Download stock data
    print("DOWNLOADING STOCK DATA")
    download_multiple_stocks(tickers, years_back=3, save_csv=True)
    
    # Load and preprocess AAPL data as example
    print("PREPROCESSING AAPL STOCK DATA")
    
    aapl_df = pd.read_csv("data/stocks/AAPL.csv")
    print(f"Original data shape: {aapl_df.shape}")
    print(f"First few rows:\n{aapl_df.head()}\n")
    
    # Run full preprocessing pipeline
    preprocessing_results = full_preprocessing_pipeline(
        aapl_df,
        look_back=30,
        test_size=0.2,
        feature_column='close'
    )
    
    # Access results
    processed_df = preprocessing_results['df']
    scaled_data = preprocessing_results['scaled_data']
    scaler = preprocessing_results['scaler']
    trainX = preprocessing_results['trainX']
    testX = preprocessing_results['testX']
    trainY = preprocessing_results['trainY']
    testY = preprocessing_results['testY']
    is_stationary = preprocessing_results['is_stationary']
    
    print(f"Processed data ready for LSTM model training!")
    print(f"Training features shape: {trainX.shape}")
    print(f"Training targets shape: {trainY.shape}")
