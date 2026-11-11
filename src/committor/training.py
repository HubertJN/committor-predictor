"""Training the CNN committor on labelled GASP configurations.

Conventions
-----------
- The data is the uniform-in-p_B subset of the labelled set, split 60/20/20
  into train, validation and test (training_data.split_labels). The test set
  is never used here.
- The training set is augmented by the 8 symmetries of the square lattice,
  under which the Hamiltonian and the basins are invariant. Validation is not
  augmented.
- Each epoch shuffles the training set and splits it into round(n / batch_size)
  nearly equal batches. The loss is SmoothL1 between predicted and labelled
  p_B; the optimiser is AdamW, with weight decay on every parameter whose name
  contains neither "bn" nor "bias" (so the BatchNorm weight is decayed, as in
  the original code).
- The checkpoint kept is the one with the lowest validation loss, in the format
  model.load_model reads.
"""

import logging
import time

import numpy as np
import pandas as pd
import torch
from torch import nn

from committor import database, training_data
from committor import model as modellib

logger = logging.getLogger(__name__)

EPOCHS = 128
BATCH_SIZE = 128
LR = 1e-3
WEIGHT_DECAY = 1e-4


def load_labelled(tag, per_bin=None):
    """Grids, labels and the train/validation/test positions of the labelled set of `tag`.

    per_bin is passed to training_data.split_labels (default: the most rows per
    p_B bin that keep the subset uniform).

    Returns
    -------
    dict with grids (n, L, L) int8, pb (n,) float32 and train, valid, test
    (positions into grids).
    """
    pb = database.read_labelled(tag)["pb"].to_numpy()
    labels = training_data.split_labels(pb, per_bin).to_numpy()
    rows = np.flatnonzero(labels != "")
    parts = {name: np.flatnonzero(labels[rows] == name) for name in ("train", "valid", "test")}
    return {
        "grids": database.read_labelled_grids(tag, rows),
        "pb": pb[rows].astype(np.float32),
        **parts,
    }


def augment(grids, labels):
    """The 8 images of each grid under the symmetries of the square lattice, with their labels.

    Parameters
    ----------
    grids : torch.Tensor, shape (n, 1, L, L)
    labels : torch.Tensor, shape (n, 1)

    Returns
    -------
    grids : torch.Tensor, shape (8 n, 1, L, L): the rotations by 0, 90, 180 and
        270 degrees of every grid, then the rotations of its transpose.
    labels : torch.Tensor, shape (8 n, 1): the labels repeated in the same order.
    """
    images = [torch.rot90(grids, k, dims=(2, 3)) for k in range(4)]
    flipped = grids.transpose(2, 3)
    images += [torch.rot90(flipped, k, dims=(2, 3)) for k in range(4)]
    return torch.cat(images), labels.repeat(8, 1)


def batches(n, batch_size, rng):
    """Shuffled positions 0..n-1 split into round(n / batch_size) nearly equal batches."""
    return np.array_split(rng.permutation(n), max(1, round(n / batch_size)))


def optimizer(net, lr=LR, weight_decay=WEIGHT_DECAY):
    """AdamW with weight decay on every parameter except those named bn or bias."""
    decay, no_decay = [], []
    for name, param in net.named_parameters():
        (no_decay if "bn" in name or "bias" in name else decay).append(param)
    return torch.optim.AdamW(
        [{"params": decay, "weight_decay": weight_decay},
         {"params": no_decay, "weight_decay": 0.0}],
        lr=lr,
    )


def checkpoint(net, epoch, val_loss):
    """Checkpoint dict in the format of model.load_model, on the CPU."""
    return {
        "model_state_dict": {k: v.detach().cpu().clone() for k, v in net.state_dict().items()},
        "channels": net.init_conv[0].out_channels,
        "num_cnn_layers": len(net.cnn_blocks),
        "num_fc_layers": len(net.fc_blocks),
        "epoch": int(epoch),
        "val_loss": float(val_loss),
    }


def _mean_loss(net, loss_fn, x, y, batch_size):
    total = 0.0
    with torch.no_grad():
        for start in range(0, len(x), batch_size):
            xb, yb = x[start:start + batch_size], y[start:start + batch_size]
            total += loss_fn(net(xb), yb).item() * len(xb)
    return total / len(x)


def train(data, channels=64, num_cnn_layers=3, num_fc_layers=2, epochs=EPOCHS,
          batch_size=BATCH_SIZE, lr=LR, weight_decay=WEIGHT_DECAY, device=None, seed=0,
          on_epoch=None):
    """Train a CNN on the train positions of `data`, validating on its valid positions.

    Parameters
    ----------
    data : dict
        From load_labelled.
    channels, num_cnn_layers, num_fc_layers : int
        Architecture of model.CNN.
    epochs, batch_size : int
    lr, weight_decay : float
    device : str, optional
        Default model.default_device().
    seed : int
        Seeds the weight initialisation and the batch order.
    on_epoch : callable, optional
        Called as on_epoch(epoch, net, val_loss, best) after every epoch, with
        best the best checkpoint so far; use it for periodic saving.

    Returns
    -------
    best : dict
        Checkpoint with the lowest validation loss.
    history : pandas.DataFrame
        One row per epoch, with columns epoch, train_loss and val_loss.

    Each epoch is logged at INFO level to the logger of this module.
    """
    device = device or modellib.default_device()
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)

    def tensors(pos):
        x = torch.as_tensor(data["grids"][pos], dtype=torch.float32).unsqueeze(1)
        y = torch.as_tensor(data["pb"][pos]).unsqueeze(1)
        return x.to(device), y.to(device)

    x_train, y_train = augment(*tensors(data["train"]))
    x_valid, y_valid = tensors(data["valid"])

    net = modellib.CNN(channels, num_cnn_layers, num_fc_layers).to(device)
    opt = optimizer(net, lr, weight_decay)
    loss_fn = nn.SmoothL1Loss()
    best, history = None, []

    for epoch in range(1, epochs + 1):
        start = time.perf_counter()
        net.train()
        total = 0.0
        for batch in batches(len(x_train), batch_size, rng):
            xb, yb = x_train[batch], y_train[batch]
            loss = loss_fn(net(xb), yb)
            opt.zero_grad()
            loss.backward()
            opt.step()
            total += loss.item() * len(batch)
        net.eval()
        train_loss = total / len(x_train)
        val_loss = _mean_loss(net, loss_fn, x_valid, y_valid, batch_size)
        if best is None or val_loss < best["val_loss"]:
            best = checkpoint(net, epoch, val_loss)
        history.append({"epoch": epoch, "train_loss": train_loss, "val_loss": val_loss})
        logger.info("epoch %4d/%d  train %.5f  valid %.5f  (%.1f s)",
                    epoch, epochs, train_loss, val_loss, time.perf_counter() - start)
        if on_epoch is not None:
            on_epoch(epoch, net, val_loss, best)
    return best, pd.DataFrame(history)
