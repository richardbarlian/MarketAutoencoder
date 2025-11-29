import pandas as pd
import glob
import os

data_folder = "dataset/"
files = glob.glob(f"{data_folder}/*.csv")
print("Starting dataset cleaning for daily returns...")

for f in files:
    df = pd.read_csv(f, parse_dates=["Date"])
    ticker = os.path.basename(f).split(".")[0]
    print(f"\nChecking {ticker}")

    # sort by date
    df.sort_values("Date", inplace=True)
    df.reset_index(drop=True, inplace=True)

    # check for duplicates
    dup_count = df.duplicated(subset=["Date"]).sum()
    if dup_count > 0:
        print(f"  - Found {dup_count} duplicate dates. Dropping them.")
        df = df.drop_duplicates(subset=["Date"])

    # drop NaN returns (usually first row)
    nan_count = df["Return"].isna().sum()
    if nan_count > 0:
        print(f"  - Found {nan_count} NaNs in returns, dropping them")
        df = df.dropna(subset=["Return"])

    # reset index after dropping
    df.reset_index(drop=True, inplace=True)

    # save cleaned CSV back
    df.to_csv(f, index=False)
    print(f"  - Cleaned CSV saved: {len(df)} rows -> {f}")

print("\nFinished cleaning all tickers")
