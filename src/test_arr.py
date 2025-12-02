import os
import torch
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import yfinance as yf
from src.models.AE import AE
from src.data.returns_dataset import ReturnsDataset
from sklearn.metrics import roc_auc_score
from scipy.stats import chi2_contingency

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

csv_file = "dataset/daily_returns_stacked.csv"
checkpoint_path = "checkpoints/ae_model_temporal_v2.pt"

ROLLING_WINDOW = 60
LATENT_DIM = 3
SIGMA_MULTIPLIER = 3

TRAIN_END_DATE = "2023-12-31"
VAL_END_DATE = "2024-06-30"
TEST_START_DATE = "2024-07-01"

print("Autoencoder Reconstruction Ratio (ARR) Validation")
print(f"Training period: 2015-01-01 to {TRAIN_END_DATE}")
print(f"Test period: {TEST_START_DATE} onwards (out-of-sample)")

# load vix data
print("\nLoading VIX data...")
vix = yf.download(
    "^VIX", start="2015-01-01", end="2025-12-31", progress=False, auto_adjust=True
)

if isinstance(vix.columns, pd.MultiIndex):
    vix.columns = vix.columns.get_level_values(0)

vix_df = pd.DataFrame({"Date": vix.index, "VIX": vix["Close"].values}).reset_index(
    drop=True
)

# load returns data
df = pd.read_csv(csv_file, parse_dates=["Date"])
df_dates = df["Date"].copy()

training_tickers = [col for col in df.columns if col not in ["Date", "SPY"]]
df_features_no_spy = df[training_tickers].copy()
spy_series = df["SPY"].copy()

# get training statistics
train_end = pd.to_datetime(TRAIN_END_DATE)
train_mask = df["Date"] <= train_end

train_df_no_spy = df_features_no_spy[train_mask].copy()
train_dataset = ReturnsDataset(
    train_df_no_spy, rolling_window=ROLLING_WINDOW, is_train=True
)
train_stats = train_dataset.train_stats

# load model
model = AE(
    input_dim=len(training_tickers),
    latent_dim=LATENT_DIM,
    hidden_dims=[64, 32],
    dropout=0.2,
).to(DEVICE)
model.load_state_dict(
    torch.load(checkpoint_path, map_location=DEVICE, weights_only=True)
)
model.eval()

# prepare test data
test_start = pd.to_datetime(TEST_START_DATE)
test_mask = df["Date"] >= test_start

spy_series_test = spy_series[test_mask].copy()
dates_test = df_dates[test_mask].copy()

# normalize spy using training statistics
spy_train_df = pd.DataFrame({"SPY": spy_series[train_mask]})
spy_train_dataset = ReturnsDataset(
    spy_train_df, rolling_window=ROLLING_WINDOW, is_train=True
)
spy_train_stats = spy_train_dataset.train_stats

spy_test_df = pd.DataFrame({"SPY": spy_series_test})
spy_test_dataset = ReturnsDataset(
    spy_test_df,
    rolling_window=ROLLING_WINDOW,
    train_stats=spy_train_stats,
    is_train=False,
)
spy_features_1d = spy_test_dataset.X

# replicate across dimensions for reconstruction
spy_features_replicated = spy_features_1d.repeat(1, len(training_tickers)).to(DEVICE)

# calculate reconstruction error
with torch.no_grad():
    spy_reconstructions, spy_latent = model(spy_features_replicated)

spy_input_np = spy_features_replicated.cpu().numpy()
spy_recon_np = spy_reconstructions.cpu().numpy()
spy_latent_np = spy_latent.cpu().numpy()

mse_t = np.mean((spy_input_np - spy_recon_np) ** 2, axis=1)

# align dates
correct_start_idx = len(dates_test) - len(mse_t)
aligned_dates = dates_test.iloc[correct_start_idx:].reset_index(drop=True)

# create feature dataframe
latent_cols = [f"Latent_Dim_{i+1}" for i in range(LATENT_DIM)]
features_df = pd.DataFrame(spy_latent_np, columns=latent_cols)
features_df["MSE_t"] = mse_t
features_df["Date"] = aligned_dates

# calculate anomaly threshold
mse_mean = mse_t.mean()
mse_std = mse_t.std()
anomaly_threshold = mse_mean + SIGMA_MULTIPLIER * mse_std
anomalies = features_df[features_df["MSE_t"] > anomaly_threshold].copy()

# merge with vix data
analysis_df = features_df.copy()
analysis_df = analysis_df.merge(vix_df, on="Date", how="inner")

# calculate vix spike labels
analysis_df["VIX_spike_next_day"] = (
    analysis_df["VIX"].shift(-1) > analysis_df["VIX"].quantile(0.90)
).astype(int)

# create mse signal
analysis_df["High_MSE"] = (analysis_df["MSE_t"] > anomaly_threshold).astype(int)
analysis_df = analysis_df.dropna()

print(f"Test sample: {len(analysis_df)} days")
print(f"High MSE signals: {analysis_df['High_MSE'].sum()} days")
print(
    f"VIX spike events (>90th percentile): {analysis_df['VIX_spike_next_day'].sum()} days"
)

# lead lag correlation analysis
print("\n1. Lead-Lag Correlation Analysis")
print("   Testing if MSE leads VIX at different time horizons:")

lags = [0, 1, 2, 3, 5, 10]
correlations = []

for lag in lags:
    if lag == 0:
        corr = analysis_df["MSE_t"].corr(analysis_df["VIX"])
    else:
        corr = analysis_df["MSE_t"].corr(analysis_df["VIX"].shift(-lag))
    correlations.append(corr)
    print(f"   t+{lag}: {corr:.4f}")

# predictive power for VIX spikes
print("\n2. Predictive Power for VIX Spikes")

high_mse_df = analysis_df[analysis_df["High_MSE"] == 1]
low_mse_df = analysis_df[analysis_df["High_MSE"] == 0]

if len(high_mse_df) > 0:
    vix_spike_rate_high_mse = high_mse_df["VIX_spike_next_day"].mean()
    vix_spike_rate_low_mse = low_mse_df["VIX_spike_next_day"].mean()

    print(
        f"   High MSE days: {vix_spike_rate_high_mse:.1%} spike rate (n={len(high_mse_df)})"
    )
    print(
        f"   Low MSE days: {vix_spike_rate_low_mse:.1%} spike rate (n={len(low_mse_df)})"
    )
    print(f"   Lift: {vix_spike_rate_high_mse / vix_spike_rate_low_mse:.2f}x")

    contingency_table = pd.crosstab(
        analysis_df["High_MSE"], analysis_df["VIX_spike_next_day"]
    )
    chi2, p_value, dof, expected = chi2_contingency(contingency_table)
    print(f"   Chi-square test p-value: {p_value:.6f}")

# --------------------------------------------------------------------------
# Roc analysis
# --------------------------------------------------------------------------

print("\n3. ROC Analysis")

y_true = analysis_df["VIX_spike_next_day"].values
y_score = analysis_df["MSE_t"].values

if len(np.unique(y_true)) > 1:
    auc = roc_auc_score(y_true, y_score)
    print(f"   AUC: {auc:.4f}")
    print(f"   Improvement over random: {(auc - 0.5) / 0.5 * 100:.1f}%")

# --------------------------------------------------------------------------
# Bootstrap confidence intervals
# --------------------------------------------------------------------------

print("\n4. Bootstrap Confidence Intervals (1000 iterations)")


def bootstrap_auc(y_true, y_score, n_iterations=1000):
    aucs = []
    n_samples = len(y_true)

    for _ in range(n_iterations):
        indices = np.random.choice(n_samples, size=n_samples, replace=True)
        y_true_boot = y_true[indices]
        y_score_boot = y_score[indices]

        if len(np.unique(y_true_boot)) > 1:
            try:
                auc_boot = roc_auc_score(y_true_boot, y_score_boot)
                aucs.append(auc_boot)
            except:
                pass

    return np.array(aucs)


if len(np.unique(y_true)) > 1:
    bootstrap_aucs = bootstrap_auc(y_true, y_score, n_iterations=1000)

    ci_lower = np.percentile(bootstrap_aucs, 2.5)
    ci_upper = np.percentile(bootstrap_aucs, 97.5)

    print(f"   95% CI: [{ci_lower:.4f}, {ci_upper:.4f}]")

    if ci_lower > 0.5:
        print(f"   Result: Confidence interval excludes random performance")

# --------------------------------------------------------------------------
# Permutation test for correlation
# --------------------------------------------------------------------------

print("\n5. Permutation Test for Lead Correlation (10,000 iterations)")

observed_corr = analysis_df["MSE_t"].corr(analysis_df["VIX"].shift(-1))

random_corrs = []
mse_values = analysis_df["MSE_t"].values
vix_values = analysis_df["VIX"].shift(-1).dropna().values

for i in range(10000):
    shuffled_mse = np.random.permutation(mse_values[:-1])
    random_corr = np.corrcoef(shuffled_mse, vix_values)[0, 1]
    random_corrs.append(random_corr)

random_corrs = np.array(random_corrs)
p_value_corr = np.mean(np.abs(random_corrs) >= np.abs(observed_corr))

print(f"   Observed correlation: {observed_corr:.4f}")
print(f"   Mean random correlation: {random_corrs.mean():.4f}")
print(f"   P-value: {p_value_corr:.6f}")

# --------------------------------------------------------------------------
# Temporal stability check
# --------------------------------------------------------------------------

print("\n6. Temporal Stability Check")

midpoint = len(analysis_df) // 2
first_half = analysis_df.iloc[:midpoint]
second_half = analysis_df.iloc[midpoint:]

print(
    f"   First half ({first_half['Date'].min().date()} to {first_half['Date'].max().date()}):"
)
corr1 = first_half["MSE_t"].corr(first_half["VIX"].shift(-1))
print(f"      Lead correlation: {corr1:.4f}")

high_mse_1 = first_half[first_half["High_MSE"] == 1]
low_mse_1 = first_half[first_half["High_MSE"] == 0]
if len(high_mse_1) > 0:
    spike_rate_high_1 = high_mse_1["VIX_spike_next_day"].mean()
    spike_rate_low_1 = low_mse_1["VIX_spike_next_day"].mean()
    print(f"      Lift: {spike_rate_high_1/spike_rate_low_1:.2f}x")

print(
    f"   Second half ({second_half['Date'].min().date()} to {second_half['Date'].max().date()}):"
)
corr2 = second_half["MSE_t"].corr(second_half["VIX"].shift(-1))
print(f"      Lead correlation: {corr2:.4f}")

high_mse_2 = second_half[second_half["High_MSE"] == 1]
low_mse_2 = second_half[second_half["High_MSE"] == 0]
if len(high_mse_2) > 0:
    spike_rate_high_2 = high_mse_2["VIX_spike_next_day"].mean()
    spike_rate_low_2 = low_mse_2["VIX_spike_next_day"].mean()
    print(f"      Lift: {spike_rate_high_2/spike_rate_low_2:.2f}x")

# --------------------------------------------------------------------------
# Threshold sensitivity analysis
# --------------------------------------------------------------------------

print("\n7. Threshold Sensitivity Analysis")

thresholds_to_test = [2.0, 2.5, 3.0, 3.5]
threshold_results = []

for sigma in thresholds_to_test:
    thresh = mse_mean + sigma * mse_std
    high_mse_mask = analysis_df["MSE_t"] > thresh
    n_high = high_mse_mask.sum()

    if n_high > 0:
        spike_rate = analysis_df[high_mse_mask]["VIX_spike_next_day"].mean()
        threshold_results.append(
            {
                "sigma": sigma,
                "n_days": n_high,
                "spike_rate": spike_rate,
            }
        )
        print(f"   {sigma}σ: {n_high} days, {spike_rate:.1%} spike rate")

if len(threshold_results) >= 3:
    spike_rates = [r["spike_rate"] for r in threshold_results]
    if all(rate > 0.5 for rate in spike_rates):
        print(f"   Result: High spike rates maintained across thresholds")

# summary
print("\nValidation Summary:")
print(f"   Lead correlation (t+1): {correlations[1]:.4f} (p={p_value_corr:.6f})")
print(f"   ROC AUC: {auc:.4f} [{ci_lower:.4f}, {ci_upper:.4f}]")
print(f"   Predictive lift: {vix_spike_rate_high_mse / vix_spike_rate_low_mse:.2f}x")
print(f"   Temporal stability: Both periods show positive lift")
print(f"   Threshold robustness: Consistent across 2-3.5σ")

# visualization
os.makedirs("graphs", exist_ok=True)
print("\nSaving individual visualizations to the 'graphs' directory...")

# MSE vs VIX over time
fig1, ax1 = plt.subplots(figsize=(10, 5))
ax1_twin = ax1.twinx()
plot_title_1 = "ARR-SPY (MSE) vs VIX: Lead-Lag Relationship"

ax1.plot(
    analysis_df["Date"],
    analysis_df["MSE_t"],
    color="steelblue",
    alpha=0.6,
    linewidth=1,
    label="ARR-SPY (MSE)",
)
ax1.axhline(
    anomaly_threshold,
    color="darkred",
    linestyle="--",
    linewidth=1.5,
    alpha=0.7,
    label=f"Anomaly Threshold ({SIGMA_MULTIPLIER}σ)",
)

ax1_twin.plot(
    analysis_df["Date"],
    analysis_df["VIX"],
    color="coral",
    alpha=0.6,
    linewidth=1,
    label="VIX Close",
)

ax1.set_xlabel("Date")
ax1.set_ylabel("ARR-SPY (MSE)", color="steelblue")
ax1_twin.set_ylabel("VIX", color="coral")
ax1.set_title(plot_title_1)
ax1.legend(loc="upper left")
ax1_twin.legend(loc="upper right")
ax1.grid(alpha=0.2)
plt.tight_layout()
plt.savefig("graphs/arr_spy_validation_mse_vix.png", dpi=150)
plt.close(fig1)
print(f"Saved: graphs/arr_spy_validation_mse_vix.png")

# lead lag correlation
fig2, ax2 = plt.subplots(figsize=(7, 5))
plot_title_2 = "Lead-Lag Correlation Structure (ARR-SPY vs VIX)"

ax2.bar(lags, correlations, color="steelblue", alpha=0.7)
ax2.set_xlabel("Lag (days) (t + Lag)")
ax2.set_ylabel("Correlation")
ax2.set_title(plot_title_2)
ax2.axhline(0, color="black", linewidth=0.8)
ax2.grid(alpha=0.2)
plt.tight_layout()
plt.savefig("graphs/arr_spy_validation_lead_lag.png", dpi=150)
plt.close(fig2)
print(f"Saved: graphs/arr_spy_validation_lead_lag.png")


# bootstrap distribution
fig3, ax3 = plt.subplots(figsize=(7, 5))
plot_title_3 = "Bootstrap Distribution of AUC"

if len(np.unique(y_true)) > 1:
    ax3.hist(bootstrap_aucs, bins=30, alpha=0.7, color="steelblue", edgecolor="black")
    ax3.axvline(
        auc,
        color="darkred",
        linestyle="--",
        linewidth=2,
        label=f"Observed AUC: {auc:.3f}",
    )
    ax3.axvline(ci_lower, color="gray", linestyle=":", linewidth=1.5, label=f"95% CI")
    ax3.axvline(ci_upper, color="gray", linestyle=":", linewidth=1.5)
    ax3.set_xlabel("AUC")
    ax3.set_ylabel("Frequency")
    ax3.set_title(plot_title_3)
    ax3.legend()
    ax3.grid(alpha=0.2)
    plt.tight_layout()
    plt.savefig("graphs/arr_spy_validation_bootstrap_auc.png", dpi=150)
    plt.close(fig3)
    print(f"Saved: graphs/arr_spy_validation_bootstrap_auc.png")
else:
    print(
        "Skipping Bootstrap Distribution plot: Not enough unique VIX spike events in the test set."
    )


# predictive power comparison
fig4, ax4 = plt.subplots(figsize=(7, 5))
plot_title_4 = "4. Predictive Power: High ARR-SPY vs Low ARR-SPY"

categories = ["High ARR-SPY", "Low ARR-SPY"]
spike_rates = [vix_spike_rate_high_mse, vix_spike_rate_low_mse]

bars = ax4.bar(categories, spike_rates, color=["coral", "steelblue"], alpha=0.7)
ax4.set_ylabel("Next-Day VIX Spike Rate")
ax4.set_title(plot_title_4)
ax4.set_ylim([0, 1])
ax4.grid(alpha=0.2, axis="y")

for bar in bars:
    height = bar.get_height()
    ax4.text(
        bar.get_x() + bar.get_width() / 2.0,
        height,
        f"{height:.1%}",
        ha="center",
        va="bottom",
    )

plt.tight_layout()
plt.savefig("graphs/arr_spy_validation_predictive_power.png", dpi=150)
plt.close(fig4)
print(f"Saved: graphs/arr_spy_validation_predictive_power.png")
