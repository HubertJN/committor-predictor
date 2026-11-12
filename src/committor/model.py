"""The CNN committor model, checkpoint loading and batched prediction.

The network maps a (1, L, L) grid of +-1 spins to the log-odds z of the
committor; p_B = sigmoid(z) (predict). All convolutions use circular padding, so
the prediction respects the periodic boundaries; global average pooling makes it
translation invariant.

Checkpoints are dicts with model_state_dict, channels, num_cnn_layers and
num_fc_layers (plus epoch and val_loss), holding only tensors and plain Python
numbers, so they load with torch.load(weights_only=True).
"""

import numpy as np
import torch
from torch import nn


def default_device():
    return "cuda" if torch.cuda.is_available() else "cpu"


class ResidualCNNLayer(nn.Module):
    """x + conv(SiLU(conv(SiLU(x)))) with 3x3 circular convolutions; (n, C, L, L) in and out."""

    def __init__(self, channels):
        super().__init__()
        self.block = nn.Sequential(
            nn.SiLU(),
            nn.Conv2d(channels, channels, kernel_size=3, padding=1, padding_mode="circular"),
            nn.SiLU(),
            nn.Conv2d(channels, channels, kernel_size=3, padding=1, padding_mode="circular"),
        )

    def forward(self, x):
        return x + self.block(x)


class ResidualLinearLayer(nn.Module):
    """x + dropout(SiLU(linear(x))); (n, C) in and out."""

    def __init__(self, channels):
        super().__init__()
        self.block = nn.Sequential(nn.Linear(channels, channels), nn.SiLU(), nn.Dropout(0.2))

    def forward(self, x):
        return x + self.block(x)


class CNN(nn.Module):
    """Log-odds of the committor of a grid: (n, 1, L, L) spins in, (n, 1) log-odds out.

    A 3x3 convolution with batch norm, num_cnn_layers residual convolution
    layers, a mean over all sites, num_fc_layers residual linear layers and a
    linear output. The sigmoid of the output is the committor (predict).
    """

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
        return self.out(x)


def from_checkpoint(checkpoint, device=None):
    """Build the CNN of a checkpoint dict, with its weights, in eval mode.

    Parameters
    ----------
    checkpoint : dict
        As written by committor.training.checkpoint.
    device : str, optional
        Default cuda if available, else cpu.

    Returns
    -------
    CNN
    """
    device = device or default_device()
    model = CNN(
        channels=checkpoint["channels"],
        num_cnn_layers=checkpoint["num_cnn_layers"],
        num_fc_layers=checkpoint["num_fc_layers"],
    ).to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    return model


def load_model(path, device=None):
    """Load a checkpoint file into a CNN in eval mode (see from_checkpoint)."""
    device = device or default_device()
    return from_checkpoint(torch.load(path, map_location=device, weights_only=True), device)


@torch.no_grad()
def predict_logits(model, grids, batch_size=1024):
    """The network's log-odds z of the committor for each grid.

    On a GPU the network runs in half precision (torch.autocast), which is 1.6
    times faster and changes the predicted committor by at most 4e-4, well below
    the model's error (about 0.01).

    Parameters
    ----------
    model : CNN
    grids : numpy.ndarray, shape (n, L, L)
    batch_size : int

    Returns
    -------
    numpy.ndarray of float64, shape (n,)
    """
    model.eval()
    device = next(model.parameters()).device
    out = np.empty(grids.shape[0])
    for start in range(0, grids.shape[0], batch_size):
        batch = torch.as_tensor(grids[start:start + batch_size], dtype=torch.float32)
        with torch.autocast(device.type, enabled=device.type == "cuda"):
            z = model(batch.unsqueeze(1).to(device))
        out[start:start + batch_size] = z.float().squeeze(1).cpu().numpy()
    return out


def predict(model, grids, batch_size=1024):
    """Predicted committor of each grid: the sigmoid of predict_logits, in float64.

    Returns
    -------
    numpy.ndarray of float64, shape (n,)
    """
    return 1.0 / (1.0 + np.exp(-predict_logits(model, grids, batch_size)))
