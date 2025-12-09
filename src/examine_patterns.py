import os
import torch
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import warnings

from src.models.AE import AE
from src.data.returns_dataset import ReturnsDataset

warnings.filterwarnings("ignore")

# config
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
EXCLUDED_TICKER = "SPY"
CSV_FILE = "dataset/daily_returns_stacked.csv"
CHECKPOINT_PATH = "checkpoints/ae_model_cluster.pt"
ROLLING_WINDOW = 60
TRAIN_END_DATE = "2023-12-31"
VAL_END_DATE = "2024-06-30"
RESULTS_DIR = "graphs"
os.makedirs(RESULTS_DIR, exist_ok=True)

# load data and model
df_full = pd.read_csv(CSV_FILE, parse_dates=["Date"])
train_end = pd.to_datetime(TRAIN_END_DATE)
val_end = pd.to_datetime(VAL_END_DATE)

df_train = df_full[df_full["Date"] <= train_end].copy()
df_test = df_full[df_full["Date"] > val_end].copy()
df_val = df_full[(df_full["Date"] > train_end) & (df_full["Date"] <= val_end)].copy()

spy_train = df_train[EXCLUDED_TICKER].values
spy_val = df_val[EXCLUDED_TICKER].values
spy_test = df_test[EXCLUDED_TICKER].values

df_features_train = df_train.drop(columns=["Date", EXCLUDED_TICKER], errors="ignore")
df_features_val = df_val.drop(columns=["Date", EXCLUDED_TICKER], errors="ignore")
df_features_test = df_test.drop(columns=["Date", EXCLUDED_TICKER], errors="ignore")
feature_names = df_features_train.columns.tolist()

train_dataset = ReturnsDataset(
    df_features_train, rolling_window=ROLLING_WINDOW, is_train=True
)
val_dataset = ReturnsDataset(
    df_features_val,
    rolling_window=ROLLING_WINDOW,
    train_stats=train_dataset.train_stats,
    is_train=False,
)
test_dataset = ReturnsDataset(
    df_features_test,
    rolling_window=ROLLING_WINDOW,
    train_stats=train_dataset.train_stats,
    is_train=False,
)

input_dim = train_dataset.X.shape[1]
model = AE(
    input_dim=input_dim, num_clusters=3, latent_dim=3, hidden_dims=[64, 32], dropout=0.1
).to(DEVICE)

try:
    model.load_state_dict(torch.load(CHECKPOINT_PATH, map_location=DEVICE))
    model.eval()
except Exception as e:
    print(f"\n[WARNING] Could not load model checkpoint: {e}")


# helper function
def analyze_period(dataset, spy_returns, dates, period_name):
    features = dataset.X.to(DEVICE)
    with torch.no_grad():
        recon_tensor, latent_tensor = model(features)
        latent_vectors = latent_tensor.cpu().numpy()
        features_np = features.cpu().numpy()
        centroids = model.cluster_centroids.cpu().numpy()

    alpha = 1.0
    distances = np.sum(
        (latent_vectors[:, np.newaxis, :] - centroids[np.newaxis, :, :]) ** 2, axis=2
    )
    Q_num = np.power((1.0 + distances / alpha), -(alpha + 1.0) / 2.0)
    Q_den = np.sum(Q_num, axis=1, keepdims=True)
    clusters = np.argmax(Q_num / Q_den, axis=1)

    rolling_offset = ROLLING_WINDOW - 1
    max_samples = min(len(spy_returns) - rolling_offset - 1, len(latent_vectors))
    clusters = clusters[:max_samples]
    features_np = features_np[:max_samples]
    spy_next = spy_returns[rolling_offset + 1 : rolling_offset + max_samples + 1]

    cluster_stats = []
    for cluster_id in range(3):
        mask = clusters == cluster_id
        if mask.sum() < 5:
            continue

        cluster_features = features_np[mask]
        stock_means = cluster_features.mean(axis=0)
        sorted_indices = np.argsort(stock_means)[::-1]
        top_5_names = [feature_names[i] for i in sorted_indices[:5]]

        cluster_spy_next = spy_next[mask]
        cluster_vol = cluster_features.std(axis=1).mean()
        cross_corr = np.corrcoef(cluster_features.T)
        avg_cross_corr = (cross_corr.sum() - np.trace(cross_corr)) / (
            cross_corr.size - len(cross_corr)
        )

        cluster_stats.append(
            {
                "period": period_name,
                "cluster": cluster_id,
                "pct_samples": mask.sum() / len(clusters) * 100,
                "spy_sharpe": cluster_spy_next.mean()
                / (cluster_spy_next.std() + 1e-8)
                * np.sqrt(252),
                "spy_win_rate": (cluster_spy_next > 0).mean() * 100,
                "avg_volatility": cluster_vol,
                "avg_cross_corr": avg_cross_corr,
                "top_5_stocks": ", ".join(top_5_names),
            }
        )
    return pd.DataFrame(cluster_stats)


# data analysis
train_stats = analyze_period(train_dataset, spy_train, df_train["Date"], "Train")
val_stats = analyze_period(val_dataset, spy_val, df_val["Date"], "Val")
test_stats = analyze_period(test_dataset, spy_test, df_test["Date"], "Test")
all_stats = pd.concat([train_stats, val_stats, test_stats], ignore_index=True)

features_test_full = test_dataset.X.to(DEVICE)
dates_test_full = df_test["Date"].iloc[ROLLING_WINDOW - 1 : -1]
spy_test_next = spy_test[ROLLING_WINDOW:]

with torch.no_grad():
    latent_tensor_test = model(features_test_full)[1]
    features_np_test = features_test_full.cpu().numpy()
    centroids = model.cluster_centroids.cpu().numpy()

alpha = 1.0
distances_test = np.sum(
    (latent_tensor_test.cpu().numpy()[:, np.newaxis, :] - centroids[np.newaxis, :, :])
    ** 2,
    axis=2,
)
Q_num_test = np.power((1.0 + distances_test / alpha), -(alpha + 1.0) / 2.0)
Q_den_test = np.sum(Q_num_test, axis=1, keepdims=True)
clusters_test = np.argmax(Q_num_test / Q_den_test, axis=1)

# align the data
max_samples_test = min(len(spy_test_next), len(clusters_test))
clusters_test = clusters_test[:max_samples_test]
spy_test_next = spy_test_next[:max_samples_test]
features_np_test = features_np_test[:max_samples_test]

# visualizations
periods = ["Train", "Val", "Test"]
colors = ["#2ecc71", "#e74c3c", "#3498db"]

fig, axes = plt.subplots(2, 2, figsize=(14, 10))
fig.suptitle("Cluster Stability Across Time Periods", fontsize=16, fontweight="bold")
metrics = ["spy_sharpe", "spy_win_rate", "avg_volatility", "avg_cross_corr"]
titles = [
    "SPY Sharpe Ratio by Cluster",
    "Win Rate by Cluster",
    "Volatility by Cluster",
    "Cross-Correlation by Cluster",
]
y_labels = [
    "Sharpe Ratio",
    "Win Rate (%)",
    "Average Volatility",
    "Average Cross-Correlation",
]
refs = [0, 50, None, None]

for i, ax in enumerate(axes.flatten()):
    metric = metrics[i]
    for cluster_id in range(3):
        values = [
            (
                all_stats[
                    (all_stats["cluster"] == cluster_id)
                    & (all_stats["period"] == period)
                ].iloc[0][metric]
                if len(
                    all_stats[
                        (all_stats["cluster"] == cluster_id)
                        & (all_stats["period"] == period)
                    ]
                )
                > 0
                else np.nan
            )
            for period in periods
        ]
        ax.plot(
            periods,
            values,
            marker="o",
            label=f"Cluster {cluster_id}",
            color=colors[cluster_id],
            linewidth=2,
            markersize=8,
        )
    ax.set_ylabel(y_labels[i])
    ax.set_title(titles[i])
    ax.legend()
    ax.grid(True, alpha=0.3)
    if refs[i] is not None:
        ax.axhline(y=refs[i], color="black", linestyle="--", linewidth=0.5)

plt.tight_layout()
plt.savefig(f"{RESULTS_DIR}/cluster_stability.png", dpi=300, bbox_inches="tight")
plt.close()
print("Saved: cluster_stability.png")


fig, ax = plt.subplots(figsize=(10, 6))
x = np.arange(len(periods))
width = 0.25
for cluster_id in range(3):
    freqs = [
        all_stats[
            (all_stats["cluster"] == cluster_id) & (all_stats["period"] == period)
        ].iloc[0]["pct_samples"]
        for period in periods
    ]
    ax.bar(
        x + cluster_id * width,
        freqs,
        width,
        label=f"Cluster {cluster_id}",
        color=colors[cluster_id],
    )

ax.set_xlabel("Period")
ax.set_ylabel("Frequency (%)")
ax.set_title("Cluster Frequency Across Time Periods")
ax.set_xticks(x + width)
ax.set_xticklabels(periods)
ax.legend()
ax.grid(True, alpha=0.3, axis="y")
plt.tight_layout()
plt.savefig(f"{RESULTS_DIR}/cluster_frequency.png", dpi=300, bbox_inches="tight")
plt.close()
print("Saved: cluster_frequency.png")


fig, ax = plt.subplots(figsize=(12, 7))
ax.set_title(
    f"Test Set SPY Cumulative Return by Active Regime ({periods[-1]})", fontsize=14
)
cluster_returns = {}
cluster_labels = []

for cluster_id in range(3):
    mask = clusters_test == cluster_id
    if mask.sum() > 0:
        daily_returns = spy_test_next.copy()

        # Only keep returns on days where this cluster was active
        strategy_returns = daily_returns * mask
        cumulative_returns = np.cumprod(1 + strategy_returns) - 1

        cluster_labels.append(f"Cluster {cluster_id}")
        ax.plot(
            cumulative_returns,
            label=f"Cluster {cluster_id}",
            color=colors[cluster_id],
            linewidth=2,
        )

# Benchmark: Overall SPY performance
spy_cumulative = np.cumprod(1 + spy_test_next) - 1
ax.plot(
    spy_cumulative,
    label="SPY Benchmark (All Days)",
    color="k",
    linestyle="--",
    linewidth=2,
)

ax.set_xlabel("Trading Days in Test Set")
ax.set_ylabel("Cumulative Return")
ax.legend(title="Regime")
ax.grid(True, alpha=0.5)

# Setting X-ticks to show dates (simplified)
step = max(1, len(dates_test_full) // 8)
ax.set_xticks(np.arange(0, len(dates_test_full), step))
ax.set_xticklabels(
    [d.strftime("%Y-%m-%d") for d in dates_test_full[::step]], rotation=45, ha="right"
)
ax.set_xlim(0, len(dates_test_full))
plt.tight_layout()
plt.savefig(
    f"{RESULTS_DIR}/cumulative_return_by_cluster_test.png", dpi=300, bbox_inches="tight"
)
plt.close()
print("Saved: cumulative_return_by_cluster_test.png")

heatmap_data = pd.DataFrame(index=feature_names)

for cluster_id in range(3):
    mask = clusters_test == cluster_id
    if mask.sum() > 0:
        cluster_features = features_np_test[mask]
        mean_returns = cluster_features.mean(axis=0)
        heatmap_data[f"Cluster {cluster_id}"] = mean_returns

# use the top 10 stocks across all clusters for the heatmap
all_top_stocks = set()
for _, row in test_stats.iterrows():
    all_top_stocks.update(row["top_5_stocks"].split(", "))

heatmap_data = heatmap_data[heatmap_data.index.isin(all_top_stocks)]
heatmap_data = heatmap_data.sort_values(
    by=f"Cluster 0", ascending=False
)  # sort by Cluster 0 performance

fig, ax = plt.subplots(figsize=(10, len(heatmap_data) * 0.4 + 2))
sns.heatmap(
    heatmap_data * 10000,  # multiply for better visualization (in basis points)
    annot=True,
    fmt=".1f",
    cmap="coolwarm",
    center=0,
    cbar_kws={"label": "Mean Daily Return (Basis Points)"},
    linewidths=0.5,
    linecolor="lightgray",
    ax=ax,
)
ax.set_title(f"Top Asset Mean Daily Returns by Regime (Test Period)", fontsize=14)
ax.set_ylabel("Stock/ETF")
plt.tight_layout()
plt.savefig(
    f"{RESULTS_DIR}/stock_mean_return_heatmap_test.png", dpi=300, bbox_inches="tight"
)
plt.close()
print("Saved: stock_mean_return_heatmap_test.png")

verdicts = []
for cluster_id in range(3):
    train_row = all_stats[
        (all_stats["cluster"] == cluster_id) & (all_stats["period"] == "Train")
    ]
    test_row = all_stats[
        (all_stats["cluster"] == cluster_id) & (all_stats["period"] == "Test")
    ]

    if len(train_row) > 0 and len(test_row) > 0:
        train_row = train_row.iloc[0]
        test_row = test_row.iloc[0]

        train_tops = set(train_row["top_5_stocks"].split(", "))
        test_tops = set(test_row["top_5_stocks"].split(", "))
        overlap = train_tops.intersection(test_tops)
        stock_overlap = len(overlap)

        verdicts.append(
            {
                "Cluster": cluster_id,
                "Stability (Stock Overlap)": f"{stock_overlap}/5 matches ({', '.join(overlap)})",
                "Test Set Frequency": f"{test_row['pct_samples']:.1f}%",
                "Test Set SPY Sharpe": f"{test_row['spy_sharpe']:.2f}",
                "Sharpe Change (Test - Train)": f"{test_row['spy_sharpe'] - train_row['spy_sharpe']:.2f}",
                "Top 5 Defining Stocks": test_row["top_5_stocks"],
            }
        )

df_verdicts = pd.DataFrame(verdicts)

print("\nMarket Regime Stability and Performance in Test Set")
print(f"Period: {df_test['Date'].min().date()} to {df_test['Date'].max().date()}")
print("-" * 55)

for idx, row in df_verdicts.iterrows():
    print(f"Cluster {row['Cluster']}:")
    print(f"  Stability (Stock Overlap): {row['Stability (Stock Overlap)']}")
    print(f"  Top 5 Defining Stocks: {row['Top 5 Defining Stocks']}")
    print(f"  Test Set Frequency: {row['Test Set Frequency']}")
    print(f"  Test Set SPY Sharpe: {row['Test Set SPY Sharpe']}")
    print(f"  Sharpe Change (Test - Train): {row['Sharpe Change (Test - Train)']}\n")

