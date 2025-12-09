# Analyzing Market Behavior and Divergence using an IDEC Autoencoder

> I have made a detailed write-up about this project and my findings which you can access here: [Investigating the Invisible: Analyzing Market Behavior and Divergence using an IDEC Autoencoder](https://medium.com/p/fb010093a8ce/edit). Do check it out if you are interested.

<div style="text-align: center;">
    <img src="graphs/latent_space_3d.png" alt="Latent Space Graph" width="400">
</div>

## Project Overview

This project applies a customized **Improved Deep Embedded Clustering (IDEC) Autoencoder** to analyze the cross-sectional returns of a basket of equities. The goal is to move beyond simple technical analysis and extract **latent market states**, unseen, high-dimensional patterns that define distinct market behavior.

By training the autoencoder to learn a compressed representation of cross-sectional returns of the market, I was able to:

- **Identify Stable Market Regimes:** Uncover three distinct, persistent market structures (e.g., **Dollar Strength**, **Tech Euphoria**, **Commodity Rotation**) that hold up across out-of-sample data.
- **Flag Anomalies:** Utilize the **Autoencoder Reconstruction Ratio (ARR)** as a powerful indicator for days when current market behavior drastically diverges from all previously learned structures (e.g., major market crashes/disruptions).

## Key Findings and Market Analysis

1.  **Stable Regime Fingerprints:** The model identified three structurally stable clusters with distinct cross-sectional return patterns, confirming the persistence of these regimes (e.g., Cluster 2, a "risk-off" regime, perfectly matched its defining assets out-of-sample).
    - The regimes are great for describing the present market structure, but lack strong _forecasting_ ability due to the latent variables being near-memoryless.
2.  **Anomaly Detection with ARR:** The Autoencoder Reconstruction Ratio (ARR) on an unseen ticker (SPY) spiked precisely during major, erratic market events (e.g., April 2025 "Liberation Day" crash).
    - High ARR serves as a potent warning signal that the current market behavior is diverging, and shows short-term correlation with VIX spikes.

## Usage

The project uses `uv` for environment management

```bash
# sync requirements to be able to run the scripts
uv sync

# data preprocessing
uv run -m src.download_dataset # download yfinance OHLCV for 20 tickers
uv run -m src.clean_dataset # clean nans/duplicates from dataset
uv run -m src.stack_returns # stack all ticker returns into one csv

# training
uv run -m src.train_ae # train the autoencoder to obtain latent state info

# analysis
uv run -m src.latent_space_analysis # examine latent space dims
uv run -m src.examine_SPY_mse # explore if unusually high AE recon loss coincides disruptions to regular market structure
uv run -m src.test_arr # tests statistical validity of the ARR indicator
uv run -m src.examine_patterns # examine consistency of each latent cluster
```
