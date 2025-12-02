# Regime Detection using AE Latent States and TCN

## Usage

```bash
# preprocessing
uv run -m src.download_dataset # download yfinance OHLCV for 20 tickers
uv run -m src.clean_dataset # clean nans/duplicates from dataset
uv run -m src.stack_returns # stack all ticker returns into one csv

# training
uv run -m src.train_ae # train the autoencoder to obtain latent state info
uv run -m src.latent_space_analysis # examine latent space dims
uv run -m src.examine_SPY_mse # explore if unusually high AE recon loss coincides disruptions to regular market structure
uv run -m src.test_arr # tests statistical validity of the ARR indicator
```
