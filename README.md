# Regime Detection using AE Latent States and TCN

## Usage

```bash
# preprocessing
uv run -m src/download_dataset.py # download yfinance OHLCV for 20 tickers
uv run -m src/clean_dataset.py # clean nans/duplicates from dataset
uv run -m src/stack_returns.py # stack all ticker returns into one csv

# training
uv run -m src/train_vae.py # train the autoencoder to obtain latent state info
```
