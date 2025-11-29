import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
import pandas as pd
import os


class ReturnsDataset(Dataset):
    def __init__(self, csv_file, tickers=None):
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

        self.X = torch.tensor(df.values, dtype=torch.float32)
        print(f"Dataset loaded: {self.X.shape[0]} samples, {self.X.shape[1]} features")

    def __len__(self):
        return self.X.shape[0]

    def __getitem__(self, idx):
        return self.X[idx]


class Autoencoder(nn.Module):
    def __init__(self, input_dim, latent_dim=5, hidden_dims=[64, 32]):
        super().__init__()
        # encoder
        encoder_layers = []
        prev_dim = input_dim
        for h in hidden_dims:
            encoder_layers.append(nn.Linear(prev_dim, h))
            encoder_layers.append(nn.ReLU())
            prev_dim = h
        encoder_layers.append(nn.Linear(prev_dim, latent_dim))  # bottleneck
        self.encoder = nn.Sequential(*encoder_layers)

        # decoder
        decoder_layers = []
        prev_dim = latent_dim
        for h in reversed(hidden_dims):
            decoder_layers.append(nn.Linear(prev_dim, h))
            decoder_layers.append(nn.ReLU())
            prev_dim = h
        decoder_layers.append(nn.Linear(prev_dim, input_dim))  # output layer
        self.decoder = nn.Sequential(*decoder_layers)

    def forward(self, x):
        z = self.encoder(x)
        x_recon = self.decoder(z)
        return x_recon, z


def train(
    csv_file,
    tickers=None,
    latent_dim=5,
    hidden_dims=[64, 32],
    batch_size=32,
    lr=1e-3,
    epochs=50,
    save_path="ae_model.pt",
):
    dataset = ReturnsDataset(csv_file, tickers)
    dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=True)

    input_dim = dataset.X.shape[1]
    ae = Autoencoder(
        input_dim=input_dim, latent_dim=latent_dim, hidden_dims=hidden_dims
    )
    ae = ae.to(DEVICE)

    optimizer = torch.optim.Adam(ae.parameters(), lr=lr)
    criterion = nn.MSELoss()

    print(f"Training on device: {DEVICE}")

    for epoch in range(1, epochs + 1):
        ae.train()
        epoch_loss = 0
        for batch in dataloader:
            batch = batch.to(DEVICE)
            optimizer.zero_grad()
            recon, _ = ae(batch)
            loss = criterion(recon, batch)
            loss.backward()
            optimizer.step()
            epoch_loss += loss.item() * batch.size(0)
        epoch_loss /= len(dataset)
        if epoch % 5 == 0 or epoch == 1:
            print(f"Epoch {epoch}/{epochs} | MSE: {epoch_loss:.6f}")

    torch.save(ae.state_dict(), save_path)
    print(f"Model saved to {save_path}")
    return ae


if __name__ == "__main__":
    if torch.cuda.is_available():
        DEVICE = torch.device("cuda")
    elif torch.backends.mps.is_available():
        DEVICE = torch.device("mps")
    else:
        DEVICE = torch.device("cpu")

    print(f"Using device: {DEVICE}")

    csv_file = "dataset/daily_returns_stacked.csv"
    tickers = None
    os.makedirs("checkpoints", exist_ok=True)

    ae_model = train(
        csv_file,
        tickers,
        latent_dim=5,
        hidden_dims=[64, 32],
        batch_size=32,
        lr=1e-3,
        epochs=50,
        save_path="checkpoints/ae_model.pt",
    )

    # extract latent vectors
    df = pd.read_csv(csv_file, parse_dates=["Date"])
    features = torch.tensor(
        df.drop(columns=["Date"], errors="ignore").values, dtype=torch.float32
    ).to(DEVICE)
    ae_model.eval()
    with torch.no_grad():
        _, latent_vectors = ae_model(features)
    latent_vectors = latent_vectors.cpu().numpy()
    print("Latent vectors shape:", latent_vectors.shape)
