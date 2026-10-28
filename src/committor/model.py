"""The CNN committor model, checkpoint loading and batched prediction.

The network maps a (1, L, L) grid of +-1 spins to p_B in (0, 1). All
convolutions use circular padding, so the prediction respects the periodic
boundaries; global average pooling makes it translation invariant.

Checkpoints are dicts with model_state_dict, channels, num_cnn_layers and
num_fc_layers (plus epoch and val_loss); the attribute names of the modules
below must not change or old checkpoints stop loading.
"""

import numpy as np
import torch
from torch import nn


def default_device():
    return "cuda" if torch.cuda.is_available() else "cpu"


class ResidualCNNLayer(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.block1 = nn.Sequential(
            nn.SiLU(),
            nn.Conv2d(channels, channels, kernel_size=3, padding=1, padding_mode="circular"),
        )
        self.block2 = nn.Sequential(
            nn.SiLU(),
            nn.Conv2d(channels, channels, kernel_size=3, padding=1, padding_mode="circular"),
        )

    def forward(self, x):
        return x + self.block2(self.block1(x))


class ResidualLinearLayer(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.block = nn.Sequential(nn.Linear(channels, channels), nn.SiLU(), nn.Dropout(0.2))

    def forward(self, x):
        return x + self.block(x)


class CNN(nn.Module):
    def __init__(self, channels=64, num_cnn_layers=3, num_fc_layers=2):
        super().__init__()
        self.init_conv = nn.Sequential(
            nn.Conv2d(1, channels, kernel_size=3, padding=1, padding_mode="circular"),
            nn.BatchNorm2d(channels),
            nn.SiLU(),
        )
        self.cnn_blocks = nn.ModuleList([ResidualCNNLayer(channels) for _ in range(num_cnn_layers)])
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.fc_blocks = nn.ModuleList([ResidualLinearLayer(channels) for _ in range(num_fc_layers)])
        self.out = nn.Linear(channels, 1)

    def forward(self, x):
        x = self.init_conv(x)
        for layer in self.cnn_blocks:
            x = layer(x)
        x = self.pool(x).flatten(1)
        for fc in self.fc_blocks:
            x = fc(x)
        return torch.sigmoid(self.out(x))


def load_model(path, device=None):
    """Load a checkpoint into a CNN in eval mode.

    Parameters
    ----------
    path : str or Path
    device : str, optional
        Default cuda if available, else cpu.

    Returns
    -------
    CNN
    """
    device = device or default_device()
    checkpoint = torch.load(path, map_location=device, weights_only=False)
    model = CNN(
        channels=checkpoint["channels"],
        num_cnn_layers=checkpoint["num_cnn_layers"],
        num_fc_layers=checkpoint["num_fc_layers"],
    ).to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    return model


@torch.no_grad()
def predict(model, grids, batch_size=1024):
    """Predicted committor of each grid.

    Parameters
    ----------
    model : CNN
    grids : numpy.ndarray, shape (n, L, L)
    batch_size : int

    Returns
    -------
    numpy.ndarray of float64, shape (n,)
    """
    device = next(model.parameters()).device
    out = np.empty(grids.shape[0])
    for start in range(0, grids.shape[0], batch_size):
        batch = torch.as_tensor(grids[start:start + batch_size], dtype=torch.float32)
        out[start:start + batch_size] = model(batch.unsqueeze(1).to(device)).squeeze(1).cpu().numpy()
    return out
