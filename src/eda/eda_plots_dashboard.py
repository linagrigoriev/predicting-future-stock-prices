import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import pandas as pd
import seaborn as sns
import os

from src.data_collection_preprocessing.fetch_data import download_single_stock, full_preprocessing_pipeline

def save_plot(fig, filename, save_dir="data/plots"):
    os.makedirs(save_dir, exist_ok=True)
    path = os.path.join(save_dir, filename)
    fig.savefig(path, bbox_inches='tight')
    print(f"Saved plot: {path}")

def stock_eda_dashboard(df, ticker):
    """
    Generates an EDA dashboard for a stock:
    - Trading volume with moving average
    - Closing price with moving averages (50 & 200 days)
    - Daily returns with moving average
    - Correlation heatmap
    """
    # Convert date to datetime
    df['date'] = pd.to_datetime(df['date'])
    
    # Prepare additional columns
    df['volume_million'] = df['volume'] / 1e6
    # df['200_day_MA'] = df['close'].rolling(200).mean()
    df['returns'] = df['close'].pct_change()
    df['returns_ma20'] = df['returns'].rolling(20).mean()
    
    fig, axes = plt.subplots(2, 2, figsize=(18, 12))
    
    # ---------------- Volume ----------------
    axes[0, 0].plot(df['date'], df['volume_million'], alpha=0.5, label='Daily Volume')
    axes[0, 0].plot(df['date'], df['50_day_MA'], color='red', label='50-day MA')
    axes[0, 0].set_title(f"{ticker} Trading Volume (Millions)", pad=20)
    axes[0, 0].set_xlabel("Year")
    axes[0, 0].set_ylabel("Volume (M)")
    axes[0, 0].xaxis.set_major_locator(mdates.YearLocator())
    axes[0, 0].xaxis.set_major_formatter(mdates.DateFormatter('%Y'))
    axes[0, 0].grid(True)
    axes[0, 0].legend()
    
    # ---------------- Moving Averages ----------------
    axes[0, 1].plot(df['date'], df['close'], label='Close', color='blue')
    axes[0, 1].plot(df['date'], df['7_day_MA'], label='7-day MA', color='orange')
    axes[0, 1].plot(df['date'], df['50_day_MA'], label='50-day MA', color='green')
    # axes[0, 1].plot(df['date'], df['200_day_MA'], label='200-day MA', color='green')
    axes[0, 1].set_title(f"{ticker} Closing price", pad=20)
    axes[0, 1].set_xlabel("Year")
    axes[0, 1].set_ylabel("Price (USD)")
    axes[0, 1].xaxis.set_major_locator(mdates.YearLocator())
    axes[0, 1].xaxis.set_major_formatter(mdates.DateFormatter('%Y'))
    axes[0, 1].grid(True)
    axes[0, 1].legend()
    
    # ---------------- Daily Returns ----------------
    axes[1, 0].plot(df['date'], df['returns'], alpha=0.5, label='Daily Returns', color='purple')
    axes[1, 0].plot(df['date'], df['returns_ma20'], color='red', label='20-day MA')
    axes[1, 0].set_title(f"{ticker} Daily Returns", pad=20)
    axes[1, 0].set_xlabel("Year")
    axes[1, 0].set_ylabel("Return")
    axes[1, 0].xaxis.set_major_locator(mdates.YearLocator())
    axes[1, 0].xaxis.set_major_formatter(mdates.DateFormatter('%Y'))
    axes[1, 0].grid(True)
    axes[1, 0].legend()
    
    # ---------------- Correlation Heatmap ----------------
    corr = df[['open', 'high', 'low', 'close', 'volume']].corr()
    sns.heatmap(corr, annot=True, cmap='coolwarm', ax=axes[1, 1])
    axes[1, 1].set_title(f"{ticker} Feature Correlation", pad=20)
    
    # Increase vertical spacing between rows
    plt.subplots_adjust(hspace=0.35, wspace=0.3)

    save_plot(fig, f"{ticker}_eda_dashboard.png", save_dir="data/plots")
    
    plt.show()

if __name__ == "__main__":
    ticker = "AAPL"
    df = download_single_stock(ticker, years_back=3)

    preprocessing_results = full_preprocessing_pipeline(
        df,
        look_back=30,
        test_size=0.2,
        feature_column='close'
    )
    processed_df = preprocessing_results['df']
    print(processed_df.head())
    # Convert 'date' column to datetime
    # df['date'] = pd.to_datetime(df['date'])
    stock_eda_dashboard(processed_df, ticker)