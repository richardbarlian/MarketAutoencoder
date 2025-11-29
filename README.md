# Regime Detection using AE Latent States and TCN

## Usage

```bash
# preprocessing
uv run src/download_dataset.py # download yfinance OHLCV for 20 tickers
uv run src/clean_dataset.py # clean nans/duplicates from dataset
uv run src/stack_returns.py # stack all ticker returns into one csv

# training
uv run src/train_ae.py # train the autoencoder to obtain latent state info
```
