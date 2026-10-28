"""Supplementary figure cluster_check: smallest-LGCS configurations with p_B = 1 at (0.511, 0.028).

Of the GASP training configurations labelled p_B = 1 (to 1e-6), the 25 with
the smallest largest geometric cluster are ranked by LGCS; the paper shows
five of them (ranks 0, 12, 11, 3, 8) in a row, written as
cluster_check.svg. Up spins are drawn as crosses. --ranks picks others,
--all draws the full 5 x 5 set as cluster_check_all.svg.

Example:
    python scripts/figures/cluster_check.py
"""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from committor import conditions, paths, training_data

BETA, H = 0.511, 0.028
N_SMALLEST = 25
PUBLISHED_RANKS = (0, 12, 11, 3, 8)


def smallest_at_one(path, n=N_SMALLEST, tol=1e-6):
    """Rows labelled p_B = 1 with the n smallest LGCS, smallest first.

    Returns
    -------
    rows : numpy.ndarray of int
    lgcs : numpy.ndarray of float
    """
    attrs = training_data.read_attrs(path)
    rows = np.flatnonzero(np.abs(attrs["pb"] - 1.0) < tol)
    rows = rows[np.argsort(attrs["lgcs"][rows])[:n]]
    return rows, attrs["lgcs"][rows]


def draw_grid(ax, grid, size=5):
    up = np.argwhere(grid > 0)
    ax.scatter(up[:, 1], up[:, 0], marker="x", color="black", s=size, linewidth=0.5)
    ax.set_xlim(-0.5, grid.shape[1] - 0.5)
    ax.set_ylim(-0.5, grid.shape[0] - 0.5)  # row 0 at the bottom, as published
    ax.set_aspect("equal")
    ax.set_xticks([])
    ax.set_yticks([])


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--ranks", type=int, nargs="+", default=list(PUBLISHED_RANKS))
    p.add_argument("--all", action="store_true", help="also draw all 25 as a 5 x 5 grid")
    p.add_argument("--out-dir", type=Path, default=paths.figure_dir())
    args = p.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    path = paths.training_file(conditions.tag(BETA, H))
    rows, lgcs = smallest_at_one(path)
    print("rank row lgcs")
    for rank, (row, size) in enumerate(zip(rows, lgcs)):
        print(f"{rank:4d} {row:5d} {size:5.0f}")
    grids = training_data.read_grids(path, rows)

    fig, axes = plt.subplots(1, len(args.ranks), figsize=(2 * len(args.ranks), 2))
    for ax, rank in zip(np.atleast_1d(axes), args.ranks):
        draw_grid(ax, grids[rank])
    fig.tight_layout()
    out = args.out_dir / "cluster_check.svg"
    fig.savefig(out)
    plt.close(fig)
    print(out)

    if args.all:
        fig, axes = plt.subplots(5, 5, figsize=(10, 10))
        for ax, grid in zip(axes.flat, grids):
            draw_grid(ax, grid)
        fig.tight_layout()
        out = args.out_dir / "cluster_check_all.svg"
        fig.savefig(out)
        plt.close(fig)
        print(out)


if __name__ == "__main__":
    main()
