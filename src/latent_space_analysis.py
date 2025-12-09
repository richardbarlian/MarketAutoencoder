import os
import torch
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.manifold import TSNE
from pandas.plotting import scatter_matrix
import seaborn as sns
from pandas.api.types import is_datetime64_any_dtype

from src.models.AE import AE
from src.data.returns_dataset import ReturnsDataset

# setup
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {DEVICE}")

os.makedirs("graphs", exist_ok=True)

EXCLUDED_TICKER = "SPY"
CSV_FILE = "dataset/daily_returns_stacked.csv"
CHECKPOINT_PATH = "checkpoints/ae_model_cluster.pt"
ROLLING_WINDOW = 60
ROLLING_WINDOW_SHORT = 20

# load and prepare data
df = pd.read_csv(CSV_FILE, parse_dates=["Date"])
print(f"Total rows loaded from CSV: {len(df)}")

df_features = df.drop(columns=["Date"], errors="ignore")
df_features = df_features.drop(columns=[EXCLUDED_TICKER], errors="ignore")

# train/val split
n_val = int(len(df_features) * 0.2)
train_df = df_features.iloc[:-n_val].copy()

# datasets
train_dataset = ReturnsDataset(train_df, rolling_window=ROLLING_WINDOW, is_train=True)
full_dataset = ReturnsDataset(
    df_features,
    rolling_window=ROLLING_WINDOW,
    train_stats=train_dataset.train_stats,
    is_train=False,
)
features = full_dataset.X.to(DEVICE)
n_samples = len(features)
dates = df["Date"].iloc[-n_samples:].reset_index(drop=True)

# load model
input_dim = features.shape[1]
model = AE(input_dim=input_dim, num_clusters=3, latent_dim=3, hidden_dims=[64, 32], dropout=0.1).to(
    DEVICE
)
model.load_state_dict(torch.load(CHECKPOINT_PATH, map_location=DEVICE))
model.eval()
print(f"Model loaded from {CHECKPOINT_PATH}")

# extract embeddings
with torch.no_grad():
    recon_tensor, latent_tensor = model(features)
    latent_vectors = latent_tensor.cpu().numpy()
    recon = recon_tensor.cpu().numpy()
    features_np = features.cpu().numpy()

print(
    f"shapes: features {features_np.shape}, recon {recon.shape}, latent {latent_vectors.shape}"
)
print(f"\nLatent mean: {latent_vectors.mean(axis=0)}")
print(f"Latent std: {latent_vectors.std(axis=0)}")
print(f"\nLatent correlations:\n{np.corrcoef(latent_vectors.T)}")

# latent dataframe
latent_df = pd.DataFrame(latent_vectors, columns=["z0", "z1", "z2"], index=dates)

# reconstruction errors
recon_errors = np.mean((features_np - recon) ** 2, axis=1)
latent_magnitude = np.linalg.norm(latent_vectors, axis=1)


def save_plot(filename):
    plt.tight_layout()
    plt.savefig(f"graphs/{filename}", dpi=150)
    print(f"Saved: graphs/{filename}")
    plt.close()


# tsne visualization
tsne = TSNE(n_components=2, random_state=42, perplexity=30)
latent_2d = tsne.fit_transform(latent_vectors)

plt.figure(figsize=(10, 6))
scatter = plt.scatter(
    latent_2d[:, 0],
    latent_2d[:, 1],
    c=range(len(latent_2d)),
    cmap="viridis",
    alpha=0.6,
    s=10,
)
plt.colorbar(scatter, label="Time (days)")
plt.title("Latent Space Trajectory Over Time (t-SNE)")
plt.xlabel("t-SNE Dimension 1")
plt.ylabel("t-SNE Dimension 2")
save_plot("latent_space_trajectory.png")

# 3d latent space
fig = plt.figure(figsize=(12, 8))
ax = fig.add_subplot(111, projection="3d")
scatter = ax.scatter(
    latent_vectors[:, 0],
    latent_vectors[:, 1],
    latent_vectors[:, 2],
    c=range(len(latent_vectors)),
    cmap="viridis",
    alpha=0.6,
    s=10,
)
ax.set_xlabel("Latent Dim 1")
ax.set_ylabel("Latent Dim 2")
ax.set_zlabel("Latent Dim 3")
ax.set_title("3D Latent Space Over Time")
plt.colorbar(scatter, label="Time (days)", shrink=0.5)
save_plot("latent_space_3d.png")

# reconstruction error timeseries
plt.figure(figsize=(12, 4))
plt.plot(dates, recon_errors, lw=1)
plt.title("Reconstruction Error (MSE) over time")
plt.xlabel("Date")
plt.ylabel("MSE")
save_plot("reconstruction_error_timeseries.png")

# reconstruction error histogram
plt.figure(figsize=(8, 4))
plt.hist(recon_errors, bins=80, alpha=0.8)
plt.title("Histogram of Reconstruction Errors")
plt.xlabel("MSE")
plt.ylabel("Count")
save_plot("reconstruction_error_hist.png")

# latent timeseries with rolling stats
fig, axes = plt.subplots(3, 2, figsize=(14, 9), gridspec_kw={"width_ratios": [3, 1]})
for i, col in enumerate(latent_df.columns):
    ax_ts, ax_hist = axes[i, 0], axes[i, 1]

    ax_ts.plot(latent_df.index, latent_df[col], lw=0.8)
    ax_ts.plot(
        latent_df.index,
        latent_df[col].rolling(ROLLING_WINDOW_SHORT).mean(),
        lw=1,
        label="rolling mean",
    )
    ax_ts.plot(
        latent_df.index,
        latent_df[col].rolling(ROLLING_WINDOW_SHORT).std(),
        lw=1,
        label="rolling std",
    )
    ax_ts.set_title(f"{col} time series")
    ax_ts.legend(loc="upper right", fontsize="small")

    latent_df[col].hist(bins=80, ax=ax_hist, orientation="horizontal")
    ax_hist.set_title("hist")
    ax_hist.yaxis.set_ticks_position("right")

save_plot("latent_timeseries_and_hist.png")

# pairwise scatter matrix
plt.figure(figsize=(8, 8))
scatter_matrix(latent_df, alpha=0.6, diagonal="kde", figsize=(9, 9))
plt.suptitle("Pairwise scatter matrix (latents)")
save_plot("latent_pairwise_scatter_matrix.png")

# correlation heatmap
plt.figure(figsize=(5, 4))
sns.heatmap(latent_df.corr(), annot=True, fmt=".3f", cmap="vlag", vmin=-1, vmax=1)
plt.title("Latent Pearson Correlation")
save_plot("latent_correlation_heatmap.png")

# autocorrelation plots
max_lag = 50
fig, axs = plt.subplots(3, 1, figsize=(10, 8))
for i, col in enumerate(latent_df.columns):
    acfs = [latent_df[col].autocorr(lag=lag) for lag in range(1, max_lag + 1)]
    axs[i].bar(range(1, max_lag + 1), acfs)
    axs[i].set_title(f"Autocorrelation for {col}")
    axs[i].set_xlabel("Lag")
    axs[i].set_ylabel("ACF")
save_plot("latent_autocorr.png")

# latent magnitude timeseries
plt.figure(figsize=(12, 4))
plt.plot(dates, latent_magnitude, lw=0.8, label="||z||")
plt.plot(
    dates,
    pd.Series(latent_magnitude).rolling(ROLLING_WINDOW_SHORT).mean(),
    lw=1,
    label="rolling mean",
)
plt.title("Latent magnitude over time")
plt.legend()
save_plot("latent_magnitude_timeseries.png")

# recon error vs magnitude
plt.figure(figsize=(6, 5))
plt.scatter(latent_magnitude, recon_errors, s=8, alpha=0.6)
plt.xlabel("||z||")
plt.ylabel("Reconstruction MSE")
plt.title("Recon error vs latent magnitude")
save_plot("recon_error_vs_mag.png")

# spy correlation analysis
if EXCLUDED_TICKER in df.columns:
    spy_series = df[EXCLUDED_TICKER].reset_index(drop=True)
    rolling_offset = ROLLING_WINDOW - 1

    # align spy with latent vectors
    if len(spy_series) >= rolling_offset + len(latent_df):
        spy_aligned = spy_series.iloc[
            rolling_offset : rolling_offset + len(latent_df)
        ].reset_index(drop=True)
    elif is_datetime64_any_dtype(latent_df.index):
        df_spy = df[["Date", EXCLUDED_TICKER]].copy().set_index("Date")
        spy_aligned = df_spy.reindex(latent_df.index)[EXCLUDED_TICKER].reset_index(
            drop=True
        )
    else:
        spy_aligned = pd.Series([np.nan] * len(latent_df))

    # check alignment
    if len(spy_aligned) == len(latent_df) and not spy_aligned.isnull().all():
        # pearson correlations
        for col in latent_df.columns:
            valid_mask = (~np.isnan(latent_df[col].values)) & (
                ~np.isnan(spy_aligned.values)
            )
            if valid_mask.sum() >= 3:
                r = np.corrcoef(
                    latent_df[col].values[valid_mask], spy_aligned.values[valid_mask]
                )[0, 1]
                print(f"Pearson corr {col} vs {EXCLUDED_TICKER}: {r:.3f}")

        # scatter plots
        fig, axs = plt.subplots(1, 3, figsize=(14, 4))
        for i, col in enumerate(latent_df.columns):
            axs[i].scatter(latent_df[col], spy_aligned, s=10, alpha=0.6)
            axs[i].set_xlabel(col)
            axs[i].set_ylabel(EXCLUDED_TICKER)
            axs[i].set_title(f"{col} vs {EXCLUDED_TICKER}")
        save_plot("latent_vs_spy_scatter.png")

        # rolling correlation
        roll_corr_df = pd.DataFrame(index=latent_df.index)
        for col in latent_df.columns:
            s_lat = pd.Series(latent_df[col].values, index=latent_df.index)
            s_spy = pd.Series(spy_aligned.values, index=latent_df.index)
            roll_corr_df[col] = s_lat.rolling(60).corr(s_spy)

        plt.figure(figsize=(12, 4))
        for col in roll_corr_df.columns:
            plt.plot(roll_corr_df.index, roll_corr_df[col], label=col, lw=0.8)
        plt.title(
            f"Rolling correlation (window=60) between latents and {EXCLUDED_TICKER}"
        )
        plt.legend()
        save_plot("rolling_corr_latent_spy.png")
