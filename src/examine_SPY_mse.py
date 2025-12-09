import os
import torch
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from src.models.AE import AE
from src.data.returns_dataset import ReturnsDataset

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

csv_file = "dataset/daily_returns_stacked.csv"
checkpoint_path = "checkpoints/ae_model_cluster.pt"

ROLLING_WINDOW = 60
LATENT_DIM = 3
SIGMA_MULTIPLIER = 3

# config: must match training script
TRAIN_END_DATE = "2023-12-31"
VAL_END_DATE = "2024-06-30"
TEST_START_DATE = "2024-07-01"  # test period start

print("Temporal Inference Configuration:")
print(f"  Model trained on: up to {TRAIN_END_DATE}")
print(f"  Model validated on: {TRAIN_END_DATE} to {VAL_END_DATE}")
print(f"  Testing on (UNSEEN): {TEST_START_DATE} onwards")

# load full dataset
df = pd.read_csv(csv_file, parse_dates=["Date"])
df_dates = df["Date"].copy()

# get the 15 tickers the model was trained on (excluding SPY)
training_tickers = [col for col in df.columns if col not in ["Date", "SPY"]]
# print(f"\nTraining tickers (model trained on these): {training_tickers}")

# prepare the 15-ticker dataset that matches model training
df_features_no_spy = df[training_tickers].copy()

# prepare SPY separately
spy_series = df["SPY"].copy()

# get training stats from only the training period (not validation)
train_end = pd.to_datetime(TRAIN_END_DATE)
train_mask = df["Date"] <= train_end

train_df_no_spy = df_features_no_spy[train_mask].copy()
train_dataset = ReturnsDataset(
    train_df_no_spy, rolling_window=ROLLING_WINDOW, is_train=True
)
train_stats = train_dataset.train_stats

print(
    f"\nTraining stats computed from: {df[train_mask]['Date'].min()} to {df[train_mask]['Date'].max()}"
)
print(f"  Total training days: {len(train_df_no_spy)}")

# load model
model = AE(
    input_dim=len(training_tickers),
    latent_dim=LATENT_DIM,
    num_clusters=3,
    hidden_dims=[64, 32],
    dropout=0.2,
).to(DEVICE)
model.load_state_dict(
    torch.load(checkpoint_path, map_location=DEVICE, weights_only=True)
)
model.eval()

print(f"\nModel loaded. Input dim: {len(training_tickers)}")

# create SPY dataset for the test period only
test_start = pd.to_datetime(TEST_START_DATE)
test_mask = df["Date"] >= test_start

spy_series_test = spy_series[test_mask].copy()
dates_test = df_dates[test_mask].copy()

print(f"\nTest period: {dates_test.min()} to {dates_test.max()}")
print(f"  Total test days: {len(spy_series_test)}")

# normalize SPY using training period stats
spy_train_df = pd.DataFrame({"SPY": spy_series[train_mask]})
spy_train_dataset = ReturnsDataset(
    spy_train_df, rolling_window=ROLLING_WINDOW, is_train=True
)
spy_train_stats = spy_train_dataset.train_stats

# create SPY dataset for test period using training stats
spy_test_df = pd.DataFrame({"SPY": spy_series_test})
spy_test_dataset = ReturnsDataset(
    spy_test_df,
    rolling_window=ROLLING_WINDOW,
    train_stats=spy_train_stats,
    is_train=False,
)
spy_features_1d = spy_test_dataset.X  # shape: (n_samples, 1)

print(f"\nSPY test features shape after rolling window: {spy_features_1d.shape}")

# replicate SPY across all 15 dimensions (treating it as if all tickers moved like SPY)
spy_features_replicated = spy_features_1d.repeat(1, len(training_tickers)).to(DEVICE)

# calculate reconstruction error when market = SPY everywhere
with torch.no_grad():
    spy_reconstructions, spy_latent = model(spy_features_replicated)

spy_input_np = spy_features_replicated.cpu().numpy()
spy_recon_np = spy_reconstructions.cpu().numpy()
spy_latent_np = spy_latent.cpu().numpy()

# MSE: how well can the model reconstruct "SPY everywhere" given it learned from diverse tickers?
mse_t = np.mean((spy_input_np - spy_recon_np) ** 2, axis=1)

# align dates with MSE results (account for rolling window)
correct_start_idx = len(dates_test) - len(mse_t)
aligned_dates = dates_test.iloc[correct_start_idx:].reset_index(drop=True)

print(f"\nMSE computed for {len(mse_t)} days")
print(f"  Date range: {aligned_dates.min()} to {aligned_dates.max()}\n")

# create output dataframe
latent_cols = [f"Latent_Dim_{i+1}" for i in range(LATENT_DIM)]
features_df = pd.DataFrame(spy_latent_np, columns=latent_cols)
features_df["MSE_t"] = mse_t
features_df["Date"] = aligned_dates

# calculate anomaly threshold
mse_mean = mse_t.mean()
mse_std = mse_t.std()
anomaly_threshold = mse_mean + SIGMA_MULTIPLIER * mse_std

anomalies = features_df[features_df["MSE_t"] > anomaly_threshold].copy()

print("SPY Recon Error Analysis (test period only, out of sample):")
print(f"  Test Period: {aligned_dates.min()} to {aligned_dates.max()}")
print(f"  MSE Mean: {mse_mean:.6f}")
print(f"  MSE Std Dev: {mse_std:.6f}")
print(f"  Anomaly Threshold (Mean + {SIGMA_MULTIPLIER}σ): {anomaly_threshold:.6f}")
print(f"  Total Anomalies Detected: {len(anomalies)}")

if len(anomalies) > 0:
    print("\nAnomalous Dates (SPY diverging from learned market structure):")
    current_month = None
    for index, row in anomalies.iterrows():
        date = row["Date"]
        month = date.strftime("%Y-%m")
        if month != current_month:
            if current_month is not None:
                print()
            print(f"[{month}]")
            current_month = month
        print(f"  {date.strftime('%Y-%m-%d')} (MSE: {row['MSE_t']:.3f})")
else:
    print("\nNo anomalies detected in test period")

# visualization
os.makedirs("graphs", exist_ok=True)

plt.figure(figsize=(14, 6))
plt.plot(
    aligned_dates, mse_t, label="SPY Reconstruction Error", color="gray", alpha=0.5
)
plt.axhline(
    anomaly_threshold,
    color="red",
    linestyle="--",
    linewidth=2,
    label=f"{SIGMA_MULTIPLIER}σ Threshold",
)

if len(anomalies) > 0:
    plt.scatter(
        anomalies["Date"],
        anomalies["MSE_t"],
        color="darkred",
        edgecolor="black",
        s=60,
        zorder=5,
        label=f"Anomalies (> {SIGMA_MULTIPLIER}σ)",
    )

plt.title(
    f"SPY Anomaly Detection: Out-of-Sample Test Period\n"
    f"(Model trained on 15 tickers up to {TRAIN_END_DATE}, tested on {TEST_START_DATE} onwards)"
)
plt.xlabel("Date")
plt.ylabel("Mean Squared Error (MSE)")
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()
plt.savefig("graphs/spy_reconstruction_error_test_period.png", dpi=150)
plt.show()

# summary statistics
print("\nSummary statistics:")
print(f"  Test period days: {len(mse_t)}")
print(f"  Mean MSE: {mse_mean:.6f}")
print(f"  Median MSE: {np.median(mse_t):.6f}")
print(f"  Max MSE: {np.max(mse_t):.6f} on {aligned_dates[np.argmax(mse_t)]}")
print(f"  Anomaly rate: {len(anomalies)/len(mse_t)*100:.2f}%")
