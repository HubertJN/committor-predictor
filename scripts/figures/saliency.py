"""Figure saliency: input-gradient saliency of p_B-NN for two test configurations.

The two configurations are the pair in the held-out test set of one condition
whose largest clusters are nearly the same size (within --tolerance of each
other) but whose brute-force committors differ the most: what the largest
cluster size alone cannot tell apart. No fitted mapping from cluster size to
committor is involved.

Each grid is rolled to put the centre of mass of its largest up cluster
(periodic boundaries) at the centre. Up spins are drawn as crosses; the red
overlay is |d p_B / d spin| normalised to sum 1, transparent below 1.25 times
the uniform value and rising linearly in opacity from 0.1 to 1 above it. The
LGCS, the brute-force committor with its standard error and the p_B-NN
prediction of both configurations are printed and written in the panel titles.

Example:
    python scripts/figures/saliency.py
    python scripts/figures/saliency.py --letters-only   # paper
"""

import argparse

import matplotlib.pyplot as plt
import numpy as np
import torch
from scipy.ndimage import label

from committor import conditions, database, model, paths, plotting


def same_size_pair(lgcs, pb, tolerance):
    """The two configurations with LGCS within `tolerance` (relative) whose p_B differ most.

    Returns
    -------
    i, j : int
        Positions, with pb[i] <= pb[j].
    """
    close = np.abs(lgcs[:, None] - lgcs[None, :]) <= tolerance * np.maximum(lgcs[:, None],
                                                                            lgcs[None, :])
    gap = np.where(close, np.abs(pb[:, None] - pb[None, :]), -1.0)
    i, j = np.unravel_index(np.argmax(gap), gap.shape)
    return (i, j) if pb[i] <= pb[j] else (j, i)


def centre_largest_cluster(grid):
    """Roll grid so the largest up cluster (periodic boundaries) is at the centre."""
    up = grid > 0
    labelled, n = label(up)
    if n == 0:
        return grid
    # join clusters that touch across the periodic edges
    parent = np.arange(n + 1)

    def find(x):
        while parent[x] != x:
            x = parent[x]
        return x

    for a, b in ((labelled[0], labelled[-1]), (labelled[:, 0], labelled[:, -1])):
        for i, j in zip(a, b):
            if i and j:
                parent[find(i)] = find(j)
    merged = np.array([find(x) for x in range(n + 1)])[labelled]
    largest = np.argmax(np.bincount(merged[up]))
    L = grid.shape[0]
    # centre of mass on the torus: circular mean of each coordinate
    centre = [L / (2 * np.pi) * np.angle(np.mean(np.exp(2j * np.pi * c / L))) % L
              for c in np.nonzero(merged == largest)]
    return np.roll(grid, (int(L // 2 - centre[0]), int(L // 2 - centre[1])), axis=(0, 1))


def saliency(net, grid):
    """Normalised |d p_B / d spin| of one grid, shape (L, L), summing to 1."""
    device = next(net.parameters()).device
    x = torch.tensor(grid, dtype=torch.float32, device=device)[None, None].requires_grad_(True)
    net(x).backward()
    g = x.grad[0, 0].abs().cpu().numpy()
    return g / g.sum()


def overlay_alpha(s):
    """Opacity of the red overlay: 0 up to 1.25 / L^2, then 0.1 rising linearly to 1."""
    floor = 1.25 / s.size
    alpha = np.zeros_like(s)
    above = s > floor
    if above.any():
        span = s[above].max() - floor
        alpha[above] = 0.1 + 0.9 * (s[above] - floor) / span if span > 0 else 1.0
    return alpha


def plot_panel(ax, grid, s):
    rgba = np.zeros((*s.shape, 4))
    rgba[..., 0] = 1.0
    rgba[..., 3] = overlay_alpha(s)
    up = np.argwhere(grid > 0)
    ax.scatter(up[:, 1], up[:, 0], marker="x", color="black", s=14, linewidth=0.8, zorder=2)
    ax.imshow(rgba, interpolation="bicubic", zorder=1)
    ax.set_xticks([])
    ax.set_yticks([])


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--condition", default="0.511,0.058", help="beta,h")
    p.add_argument("--tolerance", type=float, default=0.02,
                   help="largest relative difference in LGCS within the pair")
    p.add_argument("--letters-only", action="store_true",
                   help="panel titles (a) and (b) only; the values go in the caption")
    args = p.parse_args()
    plotting.set_style()
    tag = conditions.tag(*(float(v) for v in args.condition.split(",")))

    grids, table = database.test_set(tag)
    net = model.load_model(paths.model_file(tag))
    pair = same_size_pair(table["lgcs"].to_numpy(), table["pb"].to_numpy(), args.tolerance)

    fig, axes = plt.subplots(1, 2, figsize=(11, 5.8))
    for ax, letter, i in zip(axes, "ab", pair):
        row = table.iloc[i]
        print(f"({letter}) row {int(row['row'])}: LGCS {row['lgcs']:.0f}, p_B true "
              f"{row['pb']:.3f} +- {row['pb_err']:.3f}, p_B-NN {row['cnn']:.3f}")
        grid = centre_largest_cluster(grids[i])
        plot_panel(ax, grid, saliency(net, grid))
        if args.letters_only:
            ax.set_title(f"({letter})")
            continue
        ax.set_title(rf"({letter}) LGCS $={row['lgcs']:.0f}$, $p_B={row['pb']:.2f}$, "
                     rf"$p_B$-NN $={row['cnn']:.2f}$")
    fig.tight_layout()
    plotting.save(fig, "saliency")


if __name__ == "__main__":
    main()
