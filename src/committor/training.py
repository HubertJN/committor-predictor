"""Training the CNN committor on labelled GASP configurations.

Conventions
-----------
- The data is the uniform-in-p_B subset of the labelled set, split 60/20/20
  into train, validation and test (training_data.split_labels). The test set
  is never used here.
- The training set is augmented by the 8 symmetries of the square lattice,
  under which the Hamiltonian and the basins are invariant. Validation is not
  augmented.
- Grids stay int8 on the device (the augmented set is 8x larger) and each batch
  is converted to float32 as it is used.
- Training batches come from a DataLoader that reshuffles every epoch, seeded
  by a torch.Generator, and drops the last incomplete batch, so every batch has
  batch_size grids. Validation uses a second, unshuffled loader.
- The network outputs the log-odds z of the committor. The loss is the binary
  cross-entropy between sigmoid(z) and the smoothed target (smoothed_targets),
  computed from z (BCEWithLogitsLoss), summed over a batch; its batch mean is
  what is back-propagated, and the epoch losses are the sums over all grids
  divided by their number. It cannot fall below the mean entropy of the
  targets, about 0.48.
- Targets: a label p_B = k / N_SHOTS (k of N_SHOTS runs reached B) becomes
  (k + 1/2) / (N_SHOTS + 1). Labels of exactly 0 or 1 would put the loss's
  optimum at z = -inf or +inf, so the log-odds of those configurations would
  keep growing however long training runs; smoothed, every target has a finite
  optimum, at most |z| = 9.1.
- The optimiser is AdamW with a single weight decay on every parameter; the
  learning rate falls from lr to LR_MIN along a cosine over the epochs.
- With mixed_precision (on a GPU), the forward pass and loss run under bf16
  autocast; BCEWithLogitsLoss itself is computed in float32 by autocast.
- The model kept is the final one, after the last epoch. The validation loss is
  logged every epoch as a diagnostic only: on small subsets the validation set
  is too small for the lowest-loss epoch to mean anything.
- The checkpoint is in the format model.load_model reads.
"""

import logging
import time

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from committor import database, training_data
from committor import model as modellib

logger = logging.getLogger(__name__)

EPOCHS = 128
BATCH_SIZE = 128
LR = 1e-3
LR_MIN = 1e-5
N_SHOTS = 4480  # brute-force runs per labelled configuration (the smallest non-zero p_B is 1/4480)
WEIGHT_DECAY = 1e-4


def train_per_bin_available(pb):
    """The most training rows per p_B bin the full split offers: its smallest training bin."""
    labels = training_data.split_labels(pb).to_numpy()
    bins = training_data.pb_bins(pb)
    return int(np.bincount(bins[labels == "train"], minlength=training_data.SPLIT_BINS).min())


def load_labelled(tag, per_bin=None, train_per_bin=None):
    """Grids, labels and the train/validation/test positions of the labelled set of `tag`.

    per_bin is passed to training_data.split_labels (default: the most rows per
    p_B bin that keep the subset uniform). train_per_bin keeps only that many
    training rows in each p_B bin (drawn at random with SPLIT_SEED; all of them
    where a bin has fewer); the validation and test rows are unchanged, so models
    trained on less data are scored on the same configurations, and the test set
    never overlaps any model's training rows.

    Returns
    -------
    dict with grids (n, L, L) int8, pb (n,) float32 and train, valid, test
    (positions into grids).
    """
    pb = database.read_labelled(tag)["pb"].to_numpy()
    labels = training_data.split_labels(pb, per_bin).to_numpy()
    if train_per_bin is not None:
        rng = np.random.default_rng(training_data.SPLIT_SEED)
        bins = training_data.pb_bins(pb)
        for b in range(training_data.SPLIT_BINS):
            rows_b = np.flatnonzero((labels == "train") & (bins == b))
            if rows_b.size > train_per_bin:
                labels[rng.choice(rows_b, rows_b.size - train_per_bin, replace=False)] = ""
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


def smoothed_targets(pb, n_shots=N_SHOTS):
    """(k + 1/2) / (n_shots + 1) for labels p_B = k / n_shots; see the module docstring."""
    return (np.asarray(pb, dtype=np.float64) * n_shots + 0.5) / (n_shots + 1)


def target_entropy(targets):
    """Mean binary entropy of the targets: the lowest value the cross-entropy can take."""
    t = np.asarray(targets, dtype=np.float64)
    return float(np.mean(-(t * np.log(t) + (1 - t) * np.log(1 - t))))


def _validation_loss(net, loss_fn, loader):
    """Mean loss over every grid of the loader, with the network in eval mode, in float32."""
    net.eval()
    total, n = 0.0, 0
    with torch.no_grad():
        for xb, yb in loader:
            total += loss_fn(net(xb.float()), yb).item()
            n += len(xb)
    return total / n


def train(data, channels=16, num_cnn_layers=2, num_fc_layers=2, epochs=EPOCHS,
          batch_size=BATCH_SIZE, lr=LR, weight_decay=WEIGHT_DECAY, device=None, seed=0,
          mixed_precision=True, steps=None, on_epoch=None):
    """Train a CNN on the train positions of `data`, validating on its valid positions.

    Parameters
    ----------
    data : dict
        From load_labelled.
    channels, num_cnn_layers, num_fc_layers : int
        Architecture of model.CNN.
    epochs, batch_size : int
    steps : int, optional
        Number of optimizer steps (batches) to train for; overrides epochs with
        ceil(steps / batches per epoch), so runs on different amounts of data get
        the same amount of training. The validation loss is then computed every
        ceil(epochs / 100) epochs (about every 1% of the run) and after the last.
    lr, weight_decay : float
        Initial learning rate (cosine-annealed to LR_MIN) and AdamW weight decay.
    device : str, optional
        Default model.default_device().
    seed : int
        Seeds the weight initialisation (torch.manual_seed) and the batch order
        (the training loader's torch.Generator).
    mixed_precision : bool
        bf16 autocast for the forward pass and loss on a GPU.
    on_epoch : callable, optional
        Called as on_epoch(epoch, net, val_loss) after every epoch (val_loss NaN
        where it was not computed); use it for periodic saving.

    Returns
    -------
    final : dict
        Checkpoint after the last epoch.
    history : pandas.DataFrame
        One row per epoch: epoch, steps (cumulative), lr, train_loss, val_loss
        (NaN between validation passes) and val_floor, the lowest value val_loss
        can take (target_entropy of the validation targets).

    Each epoch is logged at INFO level to the logger of this module.
    """
    device = device or modellib.default_device()
    torch.manual_seed(seed)
    targets = smoothed_targets(data["pb"])
    amp = mixed_precision and torch.device(device).type == "cuda"

    def tensors(pos):
        x = torch.as_tensor(data["grids"][pos], dtype=torch.int8).unsqueeze(1)
        y = torch.as_tensor(targets[pos], dtype=torch.float32).unsqueeze(1)
        return x.to(device), y.to(device)

    train_loader = DataLoader(
        TensorDataset(*augment(*tensors(data["train"]))), batch_size=batch_size,
        shuffle=True, drop_last=True, generator=torch.Generator().manual_seed(seed),
    )
    valid_loader = DataLoader(TensorDataset(*tensors(data["valid"])), batch_size=batch_size)
    val_floor = target_entropy(targets[data["valid"]])
    val_every = 1
    if steps is not None:
        epochs = max(1, -(-steps // len(train_loader)))
        val_every = max(1, -(-epochs // 100))

    net = modellib.CNN(channels, num_cnn_layers, num_fc_layers).to(device)
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=weight_decay)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=LR_MIN)
    loss_fn = nn.BCEWithLogitsLoss(reduction="sum")
    history, done = [], 0

    for epoch in range(1, epochs + 1):
        start = time.perf_counter()
        rate = opt.param_groups[0]["lr"]
        net.train()
        total, n = 0.0, 0
        for xb, yb in train_loader:
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=amp):
                loss = loss_fn(net(xb.float()), yb)
            if not torch.isfinite(loss):
                raise FloatingPointError(f"non-finite training loss at epoch {epoch}")
            opt.zero_grad()
            (loss / len(xb)).backward()
            opt.step()
            total += loss.item()
            n += len(xb)
            done += 1
        schedule.step()
        train_loss = total / n
        validate = epoch % val_every == 0 or epoch == epochs
        val_loss = _validation_loss(net, loss_fn, valid_loader) if validate else float("nan")
        history.append({"epoch": epoch, "steps": done, "lr": rate, "train_loss": train_loss,
                        "val_loss": val_loss, "val_floor": val_floor})
        if validate:
            logger.info("epoch %4d/%d  lr %.2e  train %.5f  valid %.5f (floor %.5f)  (%.1f s)",
                        epoch, epochs, rate, train_loss, val_loss, val_floor,
                        time.perf_counter() - start)
        if on_epoch is not None:
            on_epoch(epoch, net, val_loss)
    return checkpoint(net, epochs, val_loss), pd.DataFrame(history)
