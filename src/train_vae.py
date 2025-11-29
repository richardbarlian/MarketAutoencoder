# TODO: clean up output, tweak hyperparams

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
import pandas as pd
import os
import math

from src.models.VAE import VAE
from src.data.returns_dataset import ReturnsDataset


# loss function
def vae_loss(recon_x, x, mu, logvar, beta=1.0, free_bits=1.0):
    recon_loss = nn.MSELoss(reduction="mean")(recon_x, x)
    kl_per_dim = (
        -0.5 * torch.sum(1 + logvar - mu.pow(2) - logvar.exp(), dim=0) / x.size(0)
    )
    kl_per_dim = torch.clamp(kl_per_dim, min=free_bits)
    kl_loss = torch.sum(kl_per_dim)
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

    # After creating train_dataset, add this:
    print("\n=== DATA DIAGNOSTICS ===")
    print(f"Input dimension: {train_dataset.X.shape[1]}")
    print(f"Normalized data stats:")
    print(f"  Mean: {train_dataset.X.mean():.6f}")
    print(f"  Std: {train_dataset.X.std():.6f}")
    print(f"  Min: {train_dataset.X.min():.6f}")
    print(f"  Max: {train_dataset.X.max():.6f}")

    # Check correlation structure
    import numpy as np

    corr_matrix = np.corrcoef(train_dataset.X.numpy().T)
    print(f"\nCorrelation structure:")
    print(
        f"  Mean correlation: {np.mean(corr_matrix[np.triu_indices_from(corr_matrix, k=1)]):.4f}"
    )
    print(
        f"  Max correlation: {np.max(corr_matrix[np.triu_indices_from(corr_matrix, k=1)]):.4f}"
    )
    print(
        f"  Min correlation: {np.min(corr_matrix[np.triu_indices_from(corr_matrix, k=1)]):.4f}"
    )

    # Check if data is too simple
    # from sklearn.decomposition import PCA

    # pca = PCA(n_components=10)
    # pca.fit(train_dataset.X.numpy())
    # print(f"\nPCA explained variance (first 10 components):")
    # print(f"  {pca.explained_variance_ratio_}")
    # print(f"  Cumulative: {np.cumsum(pca.explained_variance_ratio_)}")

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
            loss, recon_l, kl_l = vae_loss(
                recon, batch, mu, logvar, beta, free_bits=1.0
            )  # ← ADD free_bits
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
        latent_dim=2,
        hidden_dims=[8],
        dropout=0.0,
        batch_size=32,
        lr=1e-4,
        epochs=1000,
        save_path="checkpoints/vae_model.pt",
        beta_max=3.0,
        kl_warmup_epochs=30,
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
