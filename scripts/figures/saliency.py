"""Main-text figure saliency: input-gradient saliency of p_B-NN for two test configurations.

Both configurations come from the LGCS-worst condition (0.511, 0.058) of
committor_scatter: (a) the best LGCS prediction with target in [0.2, 0.8] and
(b) the worst LGCS prediction. Each grid is rolled to put the centre of mass
of its largest up cluster (periodic boundaries) at the centre. Up spins are drawn
as crosses; the red overlay is |d p_B / d spin| normalised to sum 1, transparent
below 1.25 times the uniform value and rising linearly in opacity from 0.1 to 1
above it.

The target, LGCS and NN committors of the two configurations, quoted in the
caption, are printed. Their +- values are the target's standard error and,
for LGCS and NN, the 95% quantile of |error| among test points in the same
prediction bin (25 bins with equal counts).

Writes saliency_a.svg and saliency_b.svg.

Example:
    python scripts/figures/saliency.py
"""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
from scipy.ndimage import label

from committor import conditions, model, paths
from committor_scatter import best_worst, predictions

BETA, H = 0.511, 0.058


def binned_q95(y_true, y_pred, n_bins=25):
    """95% quantile of |y_pred - y_true| in each of n_bins equal-count prediction bins.

    Returns
    -------
    edges : numpy.ndarray, shape (n_bins + 1,), first 0 and last 1
    q95 : numpy.ndarray, shape (n_bins,)
    """
    abs_err = np.abs(y_true - y_pred)
    edges = np.quantile(y_pred, np.linspace(0.0, 1.0, n_bins + 1))
    edges[0], edges[-1] = 0.0, 1.0
    for i in range(1, edges.size):
        edges[i] = max(edges[i], edges[i - 1] + 1e-12)
    q95 = np.full(n_bins, np.quantile(abs_err, 0.95))
    for i in range(n_bins):
        upper = y_pred <= edges[i + 1] if i == n_bins - 1 else y_pred < edges[i + 1]
        in_bin = (y_pred >= edges[i]) & upper
        if in_bin.any():
            q95[i] = np.quantile(abs_err[in_bin], 0.95)
    return edges, q95


def interval(y_true, y_pred, i):
    """The binned_q95 half-width of prediction i."""
    edges, q95 = binned_q95(y_true, y_pred)
    return float(q95[np.clip(np.digitize(y_pred[i], edges[1:-1]), 0, q95.size - 1)])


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
    x = torch.tensor(grid, dtype=torch.float32)[None, None].requires_grad_(True)
    net(x).backward()
    g = x.grad[0, 0].abs().numpy()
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


def plot_panel(grid, s):
    rgba = np.zeros((*s.shape, 4))
    rgba[..., 0] = 1.0
    rgba[..., 3] = overlay_alpha(s)
    fig, ax = plt.subplots(figsize=(6, 6))
    up = np.argwhere(grid > 0)
    ax.scatter(up[:, 1], up[:, 0], marker="x", color="black", s=25, linewidth=1, zorder=2)
    ax.imshow(rgba, interpolation="bicubic", zorder=1)
    ax.set_xticks([])
    ax.set_yticks([])
    fig.tight_layout()
    return fig


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out-dir", type=Path, default=paths.figure_dir())
    args = p.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(3)

    net = model.load_model(paths.model_file(conditions.tag(BETA, H)), device="cpu")
    d = predictions(BETA, H, net=net)
    best, worst = best_worst(d["pb"], d["pred_lgcs"])
    for letter, i in zip("ab", (best, worst)):
        print(f"({letter}) p_B true {d['pb'][i]:.3f} +- {d['pb_err'][i]:.3f}, "
              f"LGCS {d['pred_lgcs'][i]:.3f} +- {interval(d['pb'], d['pred_lgcs'], i):.3f}, "
              f"NN {d['pred_cnn'][i]:.3f} +- {interval(d['pb'], d['pred_cnn'], i):.3f}")
        grid = centre_largest_cluster(d["grids"][i])
        fig = plot_panel(grid, saliency(net, grid))
        out = args.out_dir / f"saliency_{letter}.svg"
        fig.savefig(out)
        plt.close(fig)
        print(out)


if __name__ == "__main__":
    main()
