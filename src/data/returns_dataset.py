import pandas as pd
import torch
from torch.utils.data import Dataset


class ReturnsDataset(Dataset):
    def __init__(self, df, rolling_window=60, train_stats=None, is_train=True):
        self.df = df.copy()
        self.rolling_window = rolling_window
        self.is_train = is_train

        if train_stats is None:
            # compute rolling stats from this data (training mode)
            self.rolling_means = {}
            self.rolling_stds = {}
            for col in df.columns:
                self.rolling_means[col] = (
                    df[col]
                    .shift(1)
                    .rolling(window=rolling_window, min_periods=1)
                    .mean()
                )
                self.rolling_stds[col] = (
                    df[col].shift(1).rolling(window=rolling_window, min_periods=1).std()
                )
            self.train_stats = {
                "means": pd.DataFrame(self.rolling_means),
                "stds": pd.DataFrame(self.rolling_stds),
            }
        else:
            # use provided training stats (validation mode)
            self.train_stats = train_stats
            self.rolling_means = {col: train_stats["means"][col] for col in df.columns}
            self.rolling_stds = {col: train_stats["stds"][col] for col in df.columns}

        self.X, self.normalized_df = self._normalize(df)

    def _normalize(self, df):
        X_norm = df.copy()

        for col in df.columns:
            if self.is_train:
                # training: compute rolling stats ending at t-1 (shift(1) prevents look-ahead)
                rolling_mean = (
                    df[col]
                    .shift(1)
                    .rolling(window=self.rolling_window, min_periods=1)
                    .mean()
                )
                rolling_std = (
                    df[col]
                    .shift(1)
                    .rolling(window=self.rolling_window, min_periods=1)
                    .std()
                )
            else:
                # validation/test: calculate rolling stats but seed with training stats
                rolling_mean = (
                    df[col]
                    .shift(1)
                    .rolling(window=self.rolling_window, min_periods=1)
                    .mean()
                )
                rolling_std = (
                    df[col]
                    .shift(1)
                    .rolling(window=self.rolling_window, min_periods=1)
                    .std()
                )

                # use the last training stats to fill the nan values at the start
                last_train_mean = self.rolling_means[col].iloc[-1]
                last_train_std = self.rolling_stds[col].iloc[-1]

                rolling_mean = rolling_mean.fillna(last_train_mean)
                rolling_std = rolling_std.fillna(last_train_std)

            # normalize: (x_t - mean_{t-1}) / std_{t-1}
            X_norm[col] = (df[col] - rolling_mean) / (rolling_std + 1e-6)

        # clip extreme values (handles distribution shift without overfitting)
        X_norm = X_norm.clip(-10, 10)
        X_norm = X_norm.dropna().reset_index(drop=True)

        return torch.tensor(X_norm.values, dtype=torch.float32), X_norm

    def __len__(self):
        return self.X.shape[0]

    def __getitem__(self, idx):
        return self.X[idx]
