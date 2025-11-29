# TODO: clean up output, tweak hyperparams

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
import pandas as pd
import os
import math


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

                # use the last training stats to fill the nan values at the start of the validation set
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


class VAE(nn.Module):
    def __init__(self, input_dim, latent_dim=3, hidden_dims=[64, 32], dropout=0.2):
        super().__init__()
        # encoder
        layers = []
        prev_dim = input_dim
        for h in hidden_dims:
            layers.append(nn.Linear(prev_dim, h))
            layers.append(nn.ReLU())
            layers.append(nn.Dropout(dropout))
            prev_dim = h
        self.encoder = nn.Sequential(*layers)
        self.mu_layer = nn.Linear(prev_dim, latent_dim)
        self.logvar_layer = nn.Linear(prev_dim, latent_dim)

        # decoder
        layers = []
        prev_dim = latent_dim
        for h in reversed(hidden_dims):
            layers.append(nn.Linear(prev_dim, h))
            layers.append(nn.ReLU())
            layers.append(nn.Dropout(dropout))
            prev_dim = h
        layers.append(nn.Linear(prev_dim, input_dim))
        self.decoder = nn.Sequential(*layers)

    def reparameterize(self, mu, logvar):
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        return mu + eps * std

    def forward(self, x):
        h = self.encoder(x)
        mu = self.mu_layer(h)
        logvar = self.logvar_layer(h)
        z = self.reparameterize(mu, logvar)
        x_recon = self.decoder(z)
        return x_recon, mu, logvar, z


# loss function
def vae_loss(recon_x, x, mu, logvar, beta=1.0):
    # MSE per sample
    recon_loss = nn.MSELoss(reduction="mean")(recon_x, x)
    # KL divergence per sample
    kl_loss = -0.5 * torch.mean(1 + logvar - mu.pow(2) - logvar.exp())
    return recon_loss + beta * kl_loss, recon_loss.item(), kl_loss.item()


def train(
    csv_file,
    tickers=None,
    latent_dim=3,
    hidden_dims=[64, 32],
    dropout=0.2,
    batch_size=32,
    lr=1e-4,
    epochs=1000,
    save_path="vae_model.pt",
    beta_max=1.0,
    kl_warmup_epochs=20,
    val_start_epoch=100,
    early_stop_patience=5,
    lr_reduce_factor=0.5,
    lr_reduce_patience=3,
):

    # load data
    df = pd.read_csv(
        csv_file,
        parse_dates=(
            ["Date"] if "Date" in pd.read_csv(csv_file, nrows=1).columns else None
        ),
    )
    if tickers:
        df = df[tickers]
    else:
        df = df.drop(columns=["Date"], errors="ignore")

    # split train/val before normalization
    n_val = int(len(df) * 0.2)
    train_df = df.iloc[:-n_val].copy()
    val_df = df.iloc[-n_val:].copy()

    # create training dataset and get its normalization stats
    train_dataset = ReturnsDataset(train_df, rolling_window=60, is_train=True)

    # create validation dataset using training stats
    val_dataset = ReturnsDataset(
        val_df, rolling_window=60, train_stats=train_dataset.train_stats, is_train=False
    )

    # print diagnostics
    print(f"Train data shape: {train_dataset.X.shape}")
    print(f"Val data shape: {val_dataset.X.shape}")
    print(
        f"Train data range: [{train_dataset.X.min():.3f}, {train_dataset.X.max():.3f}]"
    )
    print(f"Val data range: [{val_dataset.X.min():.3f}, {val_dataset.X.max():.3f}]")
    print(
        f"Train data mean/std: {train_dataset.X.mean():.3f} / {train_dataset.X.std():.3f}"
    )
    print(f"Val data mean/std: {val_dataset.X.mean():.3f} / {val_dataset.X.std():.3f}")

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)

    input_dim = train_dataset.X.shape[1]
    model = VAE(
        input_dim=input_dim,
        latent_dim=latent_dim,
        hidden_dims=hidden_dims,
        dropout=dropout,
    ).to(DEVICE)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=lr_reduce_factor, patience=lr_reduce_patience
    )

    best_val_loss = float("inf")
    epochs_no_improve = 0

    for epoch in range(1, epochs + 1):
        beta = beta_max * (1 - math.exp(-epoch / kl_warmup_epochs))
        model.train()
        train_loss, train_recon, train_kl = 0.0, 0.0, 0.0

        for batch in train_loader:
            batch = batch.to(DEVICE)
            optimizer.zero_grad()
            recon, mu, logvar, _ = model(batch)
            loss, recon_l, kl_l = vae_loss(recon, batch, mu, logvar, beta)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimizer.step()

            train_loss += loss.item() * batch.size(0)
            train_recon += recon_l * batch.size(0)
            train_kl += kl_l * batch.size(0)

        # average per sample
        train_loss /= len(train_dataset)
        train_recon /= len(train_dataset)
        train_kl /= len(train_dataset)

        # validation
        val_loss_epoch = None
        if epoch >= val_start_epoch and epoch % 100 == 0:
            model.eval()
            val_loss, val_recon, val_kl = 0.0, 0.0, 0.0
            with torch.no_grad():
                for batch in val_loader:
                    batch = batch.to(DEVICE)
                    recon, mu, logvar, _ = model(batch)
                    loss, recon_l, kl_l = vae_loss(recon, batch, mu, logvar, beta)
                    val_loss += loss.item() * batch.size(0)
                    val_recon += recon_l * batch.size(0)
                    val_kl += kl_l * batch.size(0)

            val_loss_epoch = val_loss / len(val_dataset)
            val_recon /= len(val_dataset)
            val_kl /= len(val_dataset)
            scheduler.step(val_loss_epoch)

            # early stopping
            if val_loss_epoch < best_val_loss:
                best_val_loss = val_loss_epoch
                epochs_no_improve = 0
                torch.save(model.state_dict(), save_path)
            else:
                epochs_no_improve += 1
                if epochs_no_improve >= early_stop_patience:
                    print(
                        f"Early stopping at epoch {epoch} | Best val loss: {best_val_loss:.6f}"
                    )
                    break

        # logging
        if epoch % 5 == 0 or epoch == 1:
            if val_loss_epoch is not None:
                print(
                    f"Epoch {epoch}/{epochs} | Beta: {beta:.3f} | Train: {train_loss:.6f} (R:{train_recon:.4f}, KL:{train_kl:.4f}) | Val: {val_loss_epoch:.6f} (R:{val_recon:.4f}, KL:{val_kl:.4f}) | Patience:{epochs_no_improve}/5"
                )
            else:
                print(
                    f"Epoch {epoch}/{epochs} | Beta: {beta:.3f} | Train: {train_loss:.6f} | Recon: {train_recon:.6f} | KL: {train_kl:.6f}"
                )

    model.load_state_dict(torch.load(save_path))
    print(f"Training finished. Best model saved to {save_path}")

    # return train_stats for use in inference
    return model, train_dataset.train_stats


if __name__ == "__main__":
    DEVICE = torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")
    print(f"Using device: {DEVICE}")

    csv_file = "dataset/daily_returns_stacked.csv"
    os.makedirs("checkpoints", exist_ok=True)

    vae_model, train_df_stats = train(
        csv_file,
        latent_dim=3,
        hidden_dims=[64, 32],
        dropout=0.5,  # increased dropout to reduce overfitting
        batch_size=32,
        lr=1e-4,
        epochs=1000,
        save_path="checkpoints/vae_model.pt",
        beta_max=1.0,
        kl_warmup_epochs=20,
    )

    df = pd.read_csv(csv_file, parse_dates=["Date"])
    if "Date" in df.columns:
        df_features = df.drop(columns=["Date"])
    else:
        df_features = df.copy()

    # use the ReturnsDataset with train_df stats for consistent normalization
    full_dataset = ReturnsDataset(
        df_features, rolling_window=60, train_stats=train_df_stats, is_train=False
    )
    features = full_dataset.X.to(DEVICE)

    vae_model.eval()
    with torch.no_grad():
        _, mu, logvar, latent_vectors = vae_model(features)
    latent_vectors = latent_vectors.cpu().numpy()
    print("Latent vectors shape:", latent_vectors.shape)
