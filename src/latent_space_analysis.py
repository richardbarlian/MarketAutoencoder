import os
import torch
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.manifold import TSNE

from src.models.AE import AE
from src.data.returns_dataset import ReturnsDataset


# set device
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {DEVICE}")

os.makedirs("graphs", exist_ok=True)

# get train_stats
csv_file = "dataset/daily_returns_stacked.csv"
df = pd.read_csv(csv_file, parse_dates=["Date"])

if "Date" in df.columns:
    df_features = df.drop(columns=["Date"])
else:
    df_features = df.copy()

n_val = int(len(df_features) * 0.2)
train_df = df_features.iloc[:-n_val].copy()

train_dataset = ReturnsDataset(train_df, rolling_window=60, is_train=True)
train_stats = train_dataset.train_stats

# create full dataset with training stats
full_dataset = ReturnsDataset(
    df_features, rolling_window=60, train_stats=train_stats, is_train=False
)
features = full_dataset.X.to(DEVICE)

# init model architecture
input_dim = features.shape[1]
model = AE(input_dim=input_dim, latent_dim=3, hidden_dims=[10, 6], dropout=0.0).to(
    DEVICE
)

checkpoint_path = "checkpoints/ae_model_RDV.pt"
model.load_state_dict(torch.load(checkpoint_path, map_location=DEVICE))
model.eval()

print(f"Model loaded from {checkpoint_path}")

# extract latent vectors
with torch.no_grad():
    _, latent_vectors = model(features)
    latent_vectors = latent_vectors.cpu().numpy()

print("\nLatent Space Analysis:")
print(f"  Latent shape: {latent_vectors.shape}")
print(f"  Latent mean: {latent_vectors.mean(axis=0)}")
print(f"  Latent std: {latent_vectors.std(axis=0)}")

# check correlation between latent dimensions
latent_corr = np.corrcoef(latent_vectors.T)
print(f"\nLatent dimension correlations:")
print(latent_corr)

# visualize latent space (2D projection)
tsne = TSNE(n_components=2, random_state=42, perplexity=30)
latent_2d = tsne.fit_transform(latent_vectors)

plt.figure(figsize=(10, 6))
scatter = plt.scatter(
    latent_2d[:, 0],
    latent_2d[:, 1],
    c=range(len(latent_2d)),
    cmap="viridis",
    alpha=0.6,
    s=10,
)
plt.colorbar(scatter, label="Time (days)")
plt.title("Latent Space Trajectory Over Time")
plt.xlabel("t-SNE Dimension 1")
plt.ylabel("t-SNE Dimension 2")
plt.tight_layout()
plt.savefig("graphs/latent_space_trajectory.png", dpi=150)
print("\nSaved: graphs/latent_space_trajectory.png")

# plot the 3D latent space directly
fig = plt.figure(figsize=(12, 8))
ax = fig.add_subplot(111, projection="3d")
scatter = ax.scatter(
    latent_vectors[:, 0],
    latent_vectors[:, 1],
    latent_vectors[:, 2],
    c=range(len(latent_vectors)),
    cmap="viridis",
    alpha=0.6,
    s=10,
)
ax.set_xlabel("Latent Dim 1")
ax.set_ylabel("Latent Dim 2")
ax.set_zlabel("Latent Dim 3")
ax.set_title("3D Latent Space Over Time")
plt.colorbar(scatter, label="Time (days)", shrink=0.5)
plt.tight_layout()
plt.savefig("graphs/latent_space_3d.png", dpi=150)
print("Saved: graphs/latent_space_3d.png")

plt.show()
