import os
import torch
import torch.nn as nn
import torch.optim as optim
import pandas as pd
from torch.utils.data import DataLoader
from sklearn.cluster import KMeans  # For centroid initialization

# Assuming these are defined in your src/ directories
from src.models.AE import AE
from src.data.returns_dataset import ReturnsDataset
from src.utils import set_seed

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


## loss function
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
    Multi-objective loss for IDEC (Improved Deep Embedded Clustering):
    1. Reconstruction (Autoencoder objective)
    2. Latent Regularization (Decorrelation, Variance, Dead Penalty)
    3. Clustering (KL Divergence Loss)
    """
    # recon loss
    recon_loss = nn.MSELoss(reduction="mean")(recon, x)

    # decorr loss
    z_centered = z - z.mean(dim=0)
    cov_matrix = torch.mm(z_centered.T, z_centered) / z.size(0)
    decorr_loss = torch.sum(torch.abs(cov_matrix)) - torch.sum(
        torch.abs(torch.diag(cov_matrix))
    )

    # variance and dead Penalties
    variances = torch.var(z, dim=0)
    var_penalty = torch.sum((variances - 1.0) ** 2)

    stds = torch.sqrt(variances + 1e-8)
    dead_penalty = torch.sum(torch.relu(0.1 - stds))

    # cluster loss
    # calculate Q (soft assignment using student's t-distribution)
    alpha = 1.0
    dist_sq = torch.sum(torch.pow(z.unsqueeze(1) - centroids.unsqueeze(0), 2), dim=2)
    Q_num = torch.pow((1.0 + dist_sq / alpha), -(alpha + 1.0) / 2.0)
    Q_den = torch.sum(Q_num, dim=1, keepdim=True)
    Q = Q_num / (Q_den + 1e-10)  # [Batch_Size, Num_Clusters]

    # cluster_assignments = torch.argmax(Q, dim=1)
    # unique_clusters = torch.unique(cluster_assignments)
    # print(f"Active clusters: {len(unique_clusters)}/4")

    # calculate P (target distribution - sharpens Q to enforce separation)
    # add epsilon before squaring and division to prevent numerical issues
    f_cluster = torch.sum(Q, dim=0, keepdim=True) + 1e-10  # cluster frequencies
    P_num = (Q**2) / f_cluster
    P_den = torch.sum(P_num, dim=1, keepdim=True) + 1e-10
    P = P_num / P_den  # [batch_size, num_clusters]

    # detach P to use it as a fixed target (standard IDEC approach)
    P = P.detach()

    cluster_loss = nn.KLDivLoss(reduction="batchmean")(torch.log(Q + 1e-10), P)

    # total loss function
    total_loss = (
        recon_loss
        + lambda_decorr * decorr_loss
        + lambda_var * var_penalty
        + lambda_dead * dead_penalty
        + lambda_cluster * cluster_loss
    )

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
    train_end_date="2023-12-31",
    val_end_date="2024-06-30",
    latent_dim=3,
    num_clusters=4,
    hidden_dims=[64, 32],
    dropout=0.2,
    batch_size=32,
    lr=1e-4,
    epochs=20000,
    save_path="ae_model.pt",
    pretrain_epochs=500,
    val_check_freq=100,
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

    # filter tickers and split data temporally
    if tickers:
        df = df_full[["Date"] + tickers].copy()
    else:
        df = df_full.copy()

    train_end = pd.to_datetime(train_end_date)
    val_end = pd.to_datetime(val_end_date)
    train_df = df[df["Date"] <= train_end].drop(columns=["Date"])
    val_df = df[(df["Date"] > train_end) & (df["Date"] <= val_end)].drop(
        columns=["Date"]
    )

    train_dataset = ReturnsDataset(train_df, rolling_window=60, is_train=True)
    val_dataset = ReturnsDataset(
        val_df, rolling_window=60, train_stats=train_dataset.train_stats, is_train=False
    )
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)

    input_dim = train_dataset.X.shape[1]

    model = AE(
        input_dim=input_dim,
        latent_dim=latent_dim,
        hidden_dims=hidden_dims,
        dropout=dropout,
        num_clusters=num_clusters,
    ).to(DEVICE)

    optimizer = optim.Adam(model.parameters(), lr=lr, weight_decay=1e-5)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=lr_reduce_factor, patience=lr_reduce_patience
    )

    best_val_loss = float("inf")
    epochs_no_improve = 0

    ## pre-training
    print(f"\nPhase 1: Pre-training AE for {pretrain_epochs} epochs...")
    for pre_epoch in range(1, pretrain_epochs + 1):
        model.train()
        pre_loss = 0.0
        for batch in train_loader:
            batch = batch.to(DEVICE)
            optimizer.zero_grad()
            recon, z = model(batch)

            # use loss with lambda_cluster=0.0
            loss, _, _, _, _, _ = ae_loss(
                recon,
                batch,
                z,
                model.cluster_centroids,
                lambda_decorr=lambda_decorr,
                lambda_var=lambda_var,
                lambda_dead=lambda_dead,
                lambda_cluster=0.0,
            )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimizer.step()
            pre_loss += loss.item() * batch.size(0)

        pre_loss /= len(train_dataset)
        if pre_epoch % 100 == 0:
            print(
                f"  Pre-train Epoch {pre_epoch}/{pretrain_epochs} | Loss: {pre_loss:.6f}"
            )

    ## centroid init
    print("\nPhase 2: Initializing Centroids via K-Means...")

    model.eval()
    Z_init = []
    with torch.no_grad():
        for batch in train_loader:
            batch = batch.to(DEVICE)
            _, z_batch = model(batch)
            Z_init.append(z_batch.cpu())
    Z_init = torch.cat(Z_init).numpy()

    kmeans = KMeans(n_clusters=num_clusters, random_state=42, n_init="auto").fit(Z_init)

    # load K-Means centers into the trainable nn.Parameter
    model.cluster_centroids.data.copy_(
        torch.tensor(kmeans.cluster_centers_, device=DEVICE).float()
    )
    print(f"  Centroids initialized. Starting joint optimization.")

    ## joint-optimization
    for epoch in range(pretrain_epochs + 1, epochs + 1):
        model.train()
        train_loss = 0.0
        train_recon = 0.0
        train_decorr = 0.0
        train_var = 0.0
        train_dead = 0.0
        train_cluster = 0.0

        lambda_c = lambda_cluster  # clustering loss is now fully active

        for batch in train_loader:
            batch = batch.to(DEVICE)
            optimizer.zero_grad()
            recon, z = model(batch)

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

            # accum metrics
            train_loss += loss.item() * batch.size(0)
            train_recon += recon_l * batch.size(0)
            train_decorr += decorr_l * batch.size(0)
            train_var += var_l * batch.size(0)
            train_dead += dead_l * batch.size(0)
            train_cluster += cluster_l * batch.size(0)

        # avg per sample
        train_loss /= len(train_dataset)
        train_recon /= len(train_dataset)
        train_decorr /= len(train_dataset)
        train_var /= len(train_dataset)
        train_dead /= len(train_dataset)
        train_cluster /= len(train_dataset)

        # val Check
        val_loss_epoch = None
        if (epoch - pretrain_epochs) % val_check_freq == 0:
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
                    val_cluster += cluster_l * batch.size(0)

            val_loss_epoch = val_loss / len(val_dataset)
            val_recon /= len(val_dataset)
            val_decorr /= len(val_dataset)
            val_var /= len(val_dataset)
            val_dead /= len(val_dataset)
            val_cluster /= len(val_dataset)

            scheduler.step(val_loss_epoch)

            # early stopping check only on the joint loss (val_loss_epoch)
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
        if epoch % 5 == 0 or epoch == pretrain_epochs + 1:
            if val_loss_epoch is not None:
                print(
                    f"Epoch {epoch}/{epochs} | Train: {train_loss:.4f} (R:{train_recon:.4f}, D:{train_decorr:.4f}, V:{train_var:.4f}, DEAD:{train_dead:.4f}, C:{train_cluster:.4f}) | "
                    f"Val: {val_loss_epoch:.4f} (R:{val_recon:.4f}, D:{val_decorr:.4f}, V:{val_var:.4f}, DEAD:{val_dead:.4f}, C:{val_cluster:.4f}) | Patience: {epochs_no_improve}/{early_stop_patience}"
                )
            else:
                print(
                    f"Epoch {epoch}/{epochs} | Train: {train_loss:.4f} | R:{train_recon:.4f} | D:{train_decorr:.4f} | V:{train_var:.4f} | DEAD:{train_dead:.4f} | C:{train_cluster:.4f}"
                )

    model.load_state_dict(torch.load(save_path))
    print(f"\nTraining finished. Best model saved to {save_path}")

    return model, train_dataset.train_stats


if __name__ == "__main__":
    print(f"Using device: {DEVICE}\n")

    SEED = 42
    set_seed(SEED)

    csv_file = "dataset/daily_returns_stacked.csv"
    os.makedirs("checkpoints", exist_ok=True)

    df_full = pd.read_csv(csv_file, parse_dates=["Date"])

    all_columns = df_full.columns.tolist()
    if "Date" in all_columns:
        all_columns.remove("Date")
    if "SPY" in all_columns:
        all_columns.remove("SPY")
        print(f"Excluding SPY from training: training on {len(all_columns)} tickers")

    ae_model, train_df_stats = train(
        csv_file,
        tickers=all_columns,
        train_end_date="2023-12-31",
        val_end_date="2024-06-30",
        latent_dim=3,
        num_clusters=3,
        hidden_dims=[64, 32],
        dropout=0.1,
        batch_size=64,
        lr=1e-4,
        epochs=10000,
        pretrain_epochs=500,
        save_path="checkpoints/ae_model_cluster.pt",
        lambda_decorr=0.01,  # very low, just enough to prevent total collapse
        lambda_var=0.5,  # keep dimensions at similar scales
        lambda_dead=0.5,  # prevents dimension death
        lambda_cluster=10.0,
    )
