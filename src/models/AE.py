import torch
import torch.nn as nn


class AE(nn.Module):
    def __init__(
        self, input_dim, latent_dim=3, hidden_dims=[64, 32], dropout=0.2, num_clusters=4
    ):
        super().__init__()

        # encoder
        encoder_layers = []
        prev_dim = input_dim
        for h in hidden_dims:
            encoder_layers.append(nn.Linear(prev_dim, h))
            encoder_layers.append(nn.ReLU())
            # dropout is explicitly included here
            encoder_layers.append(nn.Dropout(dropout))
            prev_dim = h
        encoder_layers.append(nn.Linear(prev_dim, latent_dim))
        self.encoder = nn.Sequential(*encoder_layers)

        # clustering
        self.num_clusters = num_clusters
        self.cluster_centroids = nn.Parameter(torch.Tensor(num_clusters, latent_dim))
        torch.nn.init.xavier_uniform_(self.cluster_centroids)

        # decoder
        decoder_layers = []
        prev_dim = latent_dim
        for h in reversed(hidden_dims):
            decoder_layers.append(nn.Linear(prev_dim, h))
            decoder_layers.append(nn.ReLU())
            # dropout is explicitly included here
            decoder_layers.append(nn.Dropout(dropout))
            prev_dim = h
        decoder_layers.append(nn.Linear(prev_dim, input_dim))
        self.decoder = nn.Sequential(*decoder_layers)

    def encode(self, x):
        return self.encoder(x)

    def decode(self, z):
        return self.decoder(z)

    def forward(self, x):
        z = self.encode(x)
        x_recon = self.decode(z)
        return x_recon, z
