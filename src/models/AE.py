import torch.nn as nn


class AE(nn.Module):
    def __init__(self, input_dim, latent_dim=3, hidden_dims=[64, 32], dropout=0.2):
        super().__init__()

        # encoder
        encoder_layers = []
        prev_dim = input_dim
        for h in hidden_dims:
            encoder_layers.append(nn.Linear(prev_dim, h))
            encoder_layers.append(nn.ReLU())
            encoder_layers.append(nn.Dropout(dropout))
            prev_dim = h
        encoder_layers.append(nn.Linear(prev_dim, latent_dim))  # bottleneck
        self.encoder = nn.Sequential(*encoder_layers)

        # decoder
        decoder_layers = []
        prev_dim = latent_dim
        for h in reversed(hidden_dims):
            decoder_layers.append(nn.Linear(prev_dim, h))
            decoder_layers.append(nn.ReLU())
            decoder_layers.append(nn.Dropout(dropout))
            prev_dim = h
        decoder_layers.append(nn.Linear(prev_dim, input_dim))  # output layer
        self.decoder = nn.Sequential(*decoder_layers)

    def forward(self, x):
        z = self.encoder(x)
        x_recon = self.decoder(z)
        return x_recon, z
