"""Supplementary figure parameter_search: test RMSE over the CNN architecture grid.

One heatmap per channel count (8, 16, 32, 64) of RMSE against the number of
residual CNN blocks and FC blocks, on a shared colour scale. The input is the
table written by the hyperparameter search (one row per architecture:
channels, cnn_layers, fc_layers, param_count, rmse, train_time_s), stored
next to the models as parameter_search.csv. This script only plots it; the
search itself is not rerun. --mark-best outlines the lowest RMSE of each
panel and writes its value in it, as in the working plots (not in the paper).

Example:
    python scripts/figures/parameter_search.py
"""

import argparse
import csv
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Rectangle

from committor import paths

SEARCH_CSV = paths.MODELS / "parameter_search.csv"


def read_search(path):
    """RMSE of every architecture in the search table.

    Returns
    -------
    channels, cnn_layers, fc_layers : list of int, sorted
    rmse : numpy.ndarray, shape (n_channels, n_cnn, n_fc), NaN where missing
    """
    with open(path) as f:
        rows = [(int(r["channels"]), int(r["cnn_layers"]), int(r["fc_layers"]), float(r["rmse"]))
                for r in csv.DictReader(f)]
    channels, cnn, fc = (sorted({r[i] for r in rows}) for i in range(3))
    rmse = np.full((len(channels), len(cnn), len(fc)), np.nan)
    for ch, c, f, value in rows:
        rmse[channels.index(ch), cnn.index(c), fc.index(f)] = value
    return channels, cnn, fc, rmse


def plot(channels, cnn, fc, rmse, mark_best=False):
    vmin, vmax = np.nanmin(rmse), np.nanmax(rmse)
    fig, axes = plt.subplots(1, len(channels), figsize=(4 * len(channels), 3), squeeze=False)
    for ax, ch, grid in zip(axes[0], channels, rmse):
        im = ax.imshow(grid, cmap="viridis_r", vmin=vmin, vmax=vmax, origin="lower",
                       aspect="auto")
        if mark_best:
            i, j = np.unravel_index(np.nanargmin(grid), grid.shape)
            ax.add_patch(Rectangle((j - 0.5, i - 0.5), 1, 1, linewidth=1.5, edgecolor="black",
                                   facecolor="none"))
            ax.text(j, i, f"{grid[i, j]:.3f}", color="firebrick", ha="center", va="center",
                    fontsize=7, fontweight="bold")
        ax.set_title(f"Channels={ch}")
        ax.set_xlabel("FC Blocks")
        ax.set_ylabel("CNN Blocks")
        ax.set_xticks(range(len(fc)), fc)
        ax.set_yticks(range(len(cnn)), cnn)
    fig.tight_layout(rect=[0, 0, 0.9, 1])
    cax = fig.add_axes([0.92, 0.15, 0.02, 0.7])
    fig.colorbar(im, cax=cax, label="RMSE")
    return fig


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--csv", type=Path, default=SEARCH_CSV)
    p.add_argument("--mark-best", action="store_true")
    p.add_argument("--out-dir", type=Path, default=paths.figure_dir())
    args = p.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    channels, cnn, fc, rmse = read_search(args.csv)
    print(f"{np.count_nonzero(~np.isnan(rmse))} architectures, RMSE {np.nanmin(rmse):.5f} "
          f"to {np.nanmax(rmse):.5f}")
    for ch, grid in zip(channels, rmse):
        i, j = np.unravel_index(np.nanargmin(grid), grid.shape)
        print(f"channels={ch}: best RMSE {grid[i, j]:.5f} at {cnn[i]} CNN, {fc[j]} FC blocks")
    fig = plot(channels, cnn, fc, rmse, args.mark_best)
    out = args.out_dir / "parameter_search.svg"
    fig.savefig(out)
    plt.close(fig)
    print(out)


if __name__ == "__main__":
    main()
