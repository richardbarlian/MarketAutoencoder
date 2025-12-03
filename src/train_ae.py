import os
import torch
import pandas as pd
import torch.nn as nn
from torch.utils.data import DataLoader

from src.models.AE import AE
from src.data.returns_dataset import ReturnsDataset
from src.utils import set_seed


def ae_loss(
    recon,
    x,
    z,
    centroids,
    lambda_decorr=0.5,
    lambda_var=0.5,
    lambda_dead=2.0,
    lambda_cluster=1.0,
):
    """
    Multi-objective loss including Clustering (IDEC):
    1. Reconstruction
    2. Decorrelation, Variance, Dead Penalty (Latent Regularization)
    3. Clustering (KL Divergence Loss)
    """
    # --- 1. Existing AE Losses ---
    recon_loss = nn.MSELoss(reduction="mean")(recon, x)

    # Decorrelation Loss
    z_centered = z - z.mean(dim=0)
    cov_matrix = torch.mm(z_centered.T, z_centered) / z.size(0)
    decorr_loss = torch.sum(torch.abs(cov_matrix)) - torch.sum(
        torch.abs(torch.diag(cov_matrix))
    )

    # Variance and Dead Penalties
    variances = torch.var(z, dim=0)
    var_penalty = torch.sum((variances - 1.0) ** 2)
    stds = torch.sqrt(variances + 1e-8)
    dead_penalty = torch.sum(torch.relu(0.1 - stds))

    # --- 2. New Clustering Loss Component (Based on IDEC) ---

    # Calculate Q (Soft Assignment using Student's t-distribution)
    # alpha is typically set to 1.0 for the T-distribution kernel
    alpha = 1.0

    # Calculate squared Euclidean distance: ||z_i - mu_j||^2
    # Unsqueeze(1) makes z shape [Batch, 1, Latent], unsqueeze(0) makes centroids [1, Num_Clusters, Latent]
    dist_sq = torch.sum(torch.pow(z.unsqueeze(1) - centroids.unsqueeze(0), 2), dim=2)

    # Calculate Q_num: (1 + dist_sq / alpha)**(-(alpha+1)/2)
    Q_num = torch.pow((1.0 + dist_sq / alpha), -(alpha + 1.0) / 2.0)

    # Q_den: Sum of Q_num across all clusters
    Q_den = torch.sum(Q_num, dim=1, keepdim=True)
    Q = Q_num / Q_den  # Shape: [Batch_Size, Num_Clusters]

    # Calculate P (Target Distribution - Puts more emphasis on high-confidence assignments)
    # P_num: Q^2 / sum(Q) over the batch (approximates the total cluster frequency)
    P_num = Q.pow(2) / torch.sum(Q, dim=0, keepdim=True)

    # P_den: Sum of P_num across all clusters
    P_den = torch.sum(P_num, dim=1, keepdim=True)
    P = P_num / P_den  # Shape: [Batch_Size, Num_Clusters]

    # KL Divergence Loss: D_KL(P || Q)
    # nn.KLDivLoss expects log-probabilities for the first argument, so we use log(Q)
    # Note: reduction='batchmean' divides by batch size.
    cluster_loss = nn.KLDivLoss(reduction="batchmean")(torch.log(Q + 1e-8), P)

    # --- 3. Total Loss ---
    total_loss = (
        recon_loss
        + lambda_decorr * decorr_loss
        + lambda_var * var_penalty
        + lambda_dead * dead_penalty
        + lambda_cluster * cluster_loss  # <--- New Clustering Component
    )

    # Return all loss components for logging
    return (
        total_loss,
        recon_loss.item(),
        decorr_loss.item(),
        var_penalty.item(),
        dead_penalty.item(),
        cluster_loss.item(),
    )


def train(
    csv_file,
    tickers=None,
    train_end_date="2023-12-31",  # NEW: temporal cutoff for training
    val_end_date="2024-06-30",  # NEW: validation period end
    latent_dim=3,
    hidden_dims=[64, 32],
    dropout=0.2,
    batch_size=32,
    lr=1e-4,
    epochs=1000,
    save_path="ae_model.pt",
    val_start_epoch=100,
    early_stop_patience=5,
    lr_reduce_factor=0.5,
    lr_reduce_patience=3,
    lambda_decorr=0.5,
    lambda_var=0.5,
    lambda_dead=2.0,
    lambda_cluster=1.0,
):
    # load data with dates
    df_full = pd.read_csv(csv_file, parse_dates=["Date"])

    CLUSTER_LOSS_START_EPOCH = 20  # Start applying clustering loss after 500 epochs

    # store dates before filtering
    dates = df_full["Date"].copy()

    # filter to selected tickers
    if tickers:
        # keep Date column for temporal split
        df = df_full[["Date"] + tickers].copy()
    else:
        df = df_full.copy()

    # temporal split: split by date instead of random sampling
    train_end = pd.to_datetime(train_end_date)
    val_end = pd.to_datetime(val_end_date)

    train_mask = df["Date"] <= train_end
    val_mask = (df["Date"] > train_end) & (df["Date"] <= val_end)

    train_df_with_dates = df[train_mask].copy()
    val_df_with_dates = df[val_mask].copy()

    # print date ranges for verification
    print("\nTemporal split configuration:")
    print(
        f"  Training period:   {train_df_with_dates['Date'].min()} to {train_df_with_dates['Date'].max()}"
    )
    print(f"    Total days: {len(train_df_with_dates)}")
    print(
        f"  Validation period: {val_df_with_dates['Date'].min()} to {val_df_with_dates['Date'].max()}"
    )
    print(f"    Total days: {len(val_df_with_dates)}")
    print(f"  Test period (held out): {val_end} onwards")

    # remove Date column before creating datasets
    train_df = train_df_with_dates.drop(columns=["Date"])
    val_df = val_df_with_dates.drop(columns=["Date"])

    # create training dataset and get its normalization stats
    train_dataset = ReturnsDataset(train_df, rolling_window=60, is_train=True)

    # create validation dataset using training stats
    val_dataset = ReturnsDataset(
        val_df, rolling_window=60, train_stats=train_dataset.train_stats, is_train=False
    )

    # print diagnostics
    print(f"\nDataset shapes after rolling window:")
    print(f"Train data shape: {train_dataset.X.shape}")
    print(f"Val data shape: {val_dataset.X.shape}")
    print(
        f"Train data range: [{train_dataset.X.min():.3f}, {train_dataset.X.max():.3f}]"
    )
    print(f"Val data range: [{val_dataset.X.min():.3f}, {val_dataset.X.max():.3f}]")
    print(
        f"Train data mean/std: {train_dataset.X.mean():.3f} / {train_dataset.X.std():.3f}"
    )
    print(
        f"Val data mean/std: {val_dataset.X.mean():.3f} / {val_dataset.X.std():.3f}\n"
    )

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)

    input_dim = train_dataset.X.shape[1]
    model = AE(
        input_dim=input_dim,
        latent_dim=latent_dim,
        hidden_dims=hidden_dims,
        dropout=dropout,
    ).to(DEVICE)

    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-5)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=lr_reduce_factor, patience=lr_reduce_patience
    )

    best_val_loss = float("inf")
    epochs_no_improve = 0

    for epoch in range(1, epochs + 1):
        model.train()
        train_loss = 0.0
        train_recon = 0.0
        train_decorr = 0.0
        train_var = 0.0
        train_dead = 0.0
        train_cluster = 0.0

        # Determine if clustering loss should be active
        cluster_active = epoch >= CLUSTER_LOSS_START_EPOCH

        for batch in train_loader:
            batch = batch.to(DEVICE)
            optimizer.zero_grad()
            recon, z = model(batch)

            lambda_c = lambda_cluster if cluster_active else 0.0

            loss, recon_l, decorr_l, var_l, dead_l, cluster_l = ae_loss(
                recon,
                batch,
                z,
                model.cluster_centroids,
                lambda_decorr=lambda_decorr,
                lambda_var=lambda_var,
                lambda_dead=lambda_dead,
                lambda_cluster=lambda_c,
            )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimizer.step()

            train_loss += loss.item() * batch.size(0)
            train_recon += recon_l * batch.size(0)
            train_decorr += decorr_l * batch.size(0)
            train_var += var_l * batch.size(0)
            train_dead += dead_l * batch.size(0)
            train_cluster += cluster_l * batch.size(0)

        # average per sample
        train_loss /= len(train_dataset)
        train_recon /= len(train_dataset)
        train_decorr /= len(train_dataset)
        train_var /= len(train_dataset)
        train_dead /= len(train_dataset)
        train_cluster /= len(train_dataset)

        # validation
        val_loss_epoch = None
        if epoch >= val_start_epoch and epoch % 100 == 0:
            model.eval()
            val_loss = 0.0
            val_recon = 0.0
            val_decorr = 0.0
            val_var = 0.0
            val_dead = 0.0
            val_cluster = 0.0

            with torch.no_grad():
                for batch in val_loader:
                    batch = batch.to(DEVICE)
                    recon, z = model(batch)

                    lambda_c = lambda_cluster if cluster_active else 0.0

                    loss, recon_l, decorr_l, var_l, dead_l, cluster_l = ae_loss(
                        recon,
                        batch,
                        z,
                        model.cluster_centroids,
                        lambda_decorr=lambda_decorr,
                        lambda_var=lambda_var,
                        lambda_dead=lambda_dead,
                        lambda_cluster=lambda_c,
                    )
                    val_loss += loss.item() * batch.size(0)
                    val_recon += recon_l * batch.size(0)
                    val_decorr += decorr_l * batch.size(0)
                    val_var += var_l * batch.size(0)
                    val_dead += dead_l * batch.size(0)
                    val_dead += cluster_l * batch.size(0)

            val_loss_epoch = val_loss / len(val_dataset)
            val_recon /= len(val_dataset)
            val_decorr /= len(val_dataset)
            val_var /= len(val_dataset)
            val_dead /= len(val_dataset)
            val_cluster /= len(val_dataset)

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
                    f"Epoch {epoch}/{epochs} | Train: {train_loss:.4f} (R:{train_recon:.4f}, D:{train_decorr:.4f}, V:{train_var:.4f}, DEAD:{train_dead:.4f}, C:{train_cluster:.4f}) | "
                    f"Val: {val_loss_epoch:.4f} (R:{val_recon:.4f}, D:{val_decorr:.4f}, V:{val_var:.4f}, DEAD:{val_dead:.4f}, C:{val_cluster:.4f}) | Patience: {epochs_no_improve}/5"
                )
            else:
                print(
                    f"Epoch {epoch}/{epochs} | Train: {train_loss:.4f} | R:{train_recon:.4f} | D:{train_decorr:.4f} | V:{train_var:.4f} | DEAD:{train_dead:.4f} | C:{train_cluster:.4f}"
                )

    model.load_state_dict(torch.load(save_path))
    print(f"\nTraining finished. Best model saved to {save_path}")

    # return train_stats for use in inference
    return model, train_dataset.train_stats


if __name__ == "__main__":
    DEVICE = torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")
    print(f"Using device: {DEVICE}\n")

    SEED = 42
    set_seed(SEED)

    csv_file = "dataset/daily_returns_stacked.csv"
    os.makedirs("checkpoints", exist_ok=True)

    df_full = pd.read_csv(csv_file, parse_dates=["Date"])

    # get all tickers except SPY for training
    all_columns = df_full.columns.tolist()
    if "Date" in all_columns:
        all_columns.remove("Date")
    if "SPY" in all_columns:
        all_columns.remove("SPY")
        print(f"Excluding SPY from training: training on {len(all_columns)} tickers")
        # print(f"Tickers: {all_columns}\n")

    ae_model, train_df_stats = train(
        csv_file,
        tickers=all_columns,
        train_end_date="2023-12-31",  # train on data up to end of 2023
        val_end_date="2024-06-30",  # validate on first half of 2024
        # test period: July 2024 onwards (held out completely)
        latent_dim=3,
        hidden_dims=[64, 32],  # increased capacity
        dropout=0.1,
        batch_size=64,
        lr=1e-4,
        epochs=20_000,
        save_path="checkpoints/ae_model_cluster.pt",
        lambda_decorr=2.0,  # push harder for independence
        lambda_var=1.0,
        lambda_dead=0.5,
        lambda_cluster=1.0
    )
