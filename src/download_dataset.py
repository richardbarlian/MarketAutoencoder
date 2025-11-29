import yfinance as yf
import pandas as pd
import os
import numpy as np

tickers = [
    "SPY",
    "TLT",
    "GLD",
    "UUP",
    "USO",
    "QQQ",
    "IWM",
    "EFA",
    "EEM",
    "VNQ",
    "AAPL",
    "MSFT",
    "AMZN",
    "GOOGL",
    "TSLA",
    "NVDA",
]

interval = "1d"
start_date = "2015-01-01"
save_folder = "dataset"
os.makedirs(save_folder, exist_ok=True)

for ticker in tickers:
    print(f"Downloading {ticker}...")
    df = yf.download(
        tickers=ticker,
        interval=interval,
        start=start_date,
        auto_adjust=True,
        progress=False,
    )

    if df.empty:
        print(f"Warning: {ticker} returned no data. Skipping.")
        continue

    # flatten MultiIndex columns if present
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = [col[0] for col in df.columns]

    # compute daily log returns
    df["Return"] = np.log(df["Close"] / df["Close"].shift(1))

    # drop first row (NaN return)
    df = df.dropna(subset=["Return"])

    # reset index to get Date as a column
    df.reset_index(inplace=True)

    # save to CSV
    csv_file = os.path.join(save_folder, f"{ticker}.csv")
    df.to_csv(csv_file, index=False)
    print(f"{ticker} returns saved: {len(df)} rows -> {csv_file}\n")

print("Finished downloading and computing daily returns for all tickers!")
