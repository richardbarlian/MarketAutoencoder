import pandas as pd
import os
import numpy as np
import glob

data_folder = "dataset/"
files = glob.glob(os.path.join(data_folder, "*.csv"))

all_data = []

for f in files:
    ticker = os.path.basename(f).split(".")[0]
    df = pd.read_csv(f, parse_dates=["Date"])

    # compute daily log returns if not present
    if "Return" not in df.columns:
        df["Return"] = np.log(df["Close"] / df["Close"].shift(1))

    # rename return column to ticker name
    df = df[["Date", "Return"]].rename(columns={"Return": ticker})
    all_data.append(df.set_index("Date"))

# align all tickers by Date
stacked_df = pd.concat(all_data, axis=1).dropna()
print("Stacked returns shape:", stacked_df.shape)

# save
stacked_csv = os.path.join(data_folder, "daily_returns_stacked.csv")
stacked_df.to_csv(stacked_csv)
print(f"Stacked daily returns saved to {stacked_csv}")
