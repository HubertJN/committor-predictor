"""Figure diff_fraction: fraction of test-set committor predictions outside a +-2.5% band.

For each condition the held-out test set of the CNN training split is rebuilt
(test_split), and three predictions of p_B are compared with the brute-force
label: the CNN, a sigmoid fitted to the LGCS and a sigmoid fitted to the mean
largest FK cluster (32 bond draws). The sigmoids are fitted on the test set
itself. Conditions are grouped by the rank of h at each beta: A the highest h
(fast nucleation), C the lowest (slow). The circled points a, b, c mark the
largest fraction for the CNN, LGCS and FK.

(0.511, 0.028) is left out, as in the paper (see the supplementary material).

The predictions take a few CPU-minutes per condition, mostly FK; they are
cached in {out_dir}/diff_fraction_predictions.npz and reused unless
--recompute is given.

Example:
    python scripts/figures/diff_fraction.py
"""

import argparse
import math
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib.lines import Line2D
from scipy.optimize import curve_fit

from committor import clusters, conditions, model, paths, training_data

BAND = 0.025
EXCLUDED = ("0.511_0.028",)
# test split of the CNN training (utils/dataset.prepare_subset of the original code)
SPLIT_SEED = 42
SPLIT_BINS = 10
SPLIT_TOTAL = 10000
TEST_SIZE = 0.2
METHODS = ("cnn", "lgcs", "fk")
MARKERS = {"cnn": ("o", 60), "lgcs": ("s", 60), "fk": ("^", 70)}
LABELS = {"cnn": r"$p_B$-NN", "lgcs": "LGCS", "fk": "FK"}
# (dark, light, line style) of series A, B, C
SERIES = {
    "A": ("#D62728", "#FF9896", ":"),
    "B": ("#2CA02C", "#98DF8A", "--"),
    "C": ("#1F77B4", "#AEC7E8", "-"),
}


def uniform_subset(pb, n_bins=SPLIT_BINS, total=SPLIT_TOTAL, seed=SPLIT_SEED):
    """Indices of a subset with equal counts in each p_B bin, as used to train the CNN.

    The count per bin is the smallest interior bin, capped at total // n_bins;
    the first and last bins contribute at most that many. Drawn with the legacy
    numpy RandomState so that the original subsets are reproduced.
    """
    edges = np.linspace(0, 1, n_bins + 1)
    bins = []
    for i in range(n_bins):
        upper = pb <= edges[i + 1] if i == n_bins - 1 else pb < edges[i + 1]
        bins.append(np.flatnonzero((pb >= edges[i]) & upper))
    k = min(min(len(b) for b in bins[1:-1]), total // n_bins)
    rng = np.random.RandomState(seed)
    chosen = [rng.choice(b, size=min(k, len(b)), replace=False) for b in bins if min(k, len(b))]
    return np.sort(np.concatenate(chosen))


def test_split(n, test_size=TEST_SIZE, seed=SPLIT_SEED):
    """Test positions within a subset of size n (sklearn train_test_split, shuffled)."""
    return np.random.RandomState(seed).permutation(n)[: math.ceil(test_size * n)]


def sigmoid(x, k, x0):
    """Logistic in x, shifted and rescaled so that sigmoid(0) = 0."""
    base = 1.0 / (1.0 + np.exp(-k * (x - x0)))
    base0 = 1.0 / (1.0 + np.exp(k * x0))
    return (base - base0) / (1.0 - base0 + 1e-10)


def fit_sigmoid(x, y):
    """Least-squares (k, x0) of sigmoid; (0.1, median x) if the fit fails."""
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        try:
            popt, _ = curve_fit(sigmoid, x, y, p0=[0.1, float(np.median(x))], maxfev=10000)
            return float(popt[0]), float(popt[1])
        except RuntimeError:
            return 0.1, float(np.median(x))


def fraction_outside(y_true, y_pred, band=BAND):
    return float(np.mean(np.abs(y_pred - y_true) > band))


def predictions(condition, workers=3):
    """Test-set labels and the CNN, LGCS-sigmoid and FK-sigmoid predictions.

    Returns
    -------
    dict of str -> numpy.ndarray, keys pb, cnn, lgcs, fk
    """
    path = paths.training_file(condition.tag)
    attrs = training_data.read_attrs(path)
    subset = uniform_subset(attrs["pb"])
    test = test_split(subset.size)
    rows = subset[test]
    # labels went through float32 in training; keep that so the band test matches
    pb = attrs["pb"][rows].astype(np.float32).astype(np.float64)
    grids = training_data.read_grids(path, rows)

    net = model.load_model(paths.model_file(condition.tag), device="cpu")
    out = {"pb": pb, "cnn": model.predict(net, grids)}
    lgcs = attrs["lgcs"][rows]
    out["lgcs"] = sigmoid(lgcs, *fit_sigmoid(lgcs, pb))
    # FK draws are seeded by the position in the subset, as originally
    fk = clusters.fk_parallel(grids, condition.beta, condition.h, indices=test, workers=workers)
    out["fk"] = sigmoid(fk, *fit_sigmoid(fk, pb))
    return out


def load_predictions(cache, tags, recompute=False, workers=3):
    """Predictions for every tag, computing and caching those not in `cache`."""
    stored = {}
    if cache.exists() and not recompute:
        with np.load(cache) as d:
            stored = {k: d[k] for k in d.files}
    by_tag = {c.tag: c for c in conditions.load_conditions()}
    for tag in tags:
        if f"{tag}/pb" in stored:
            continue
        print(f"computing {tag}", flush=True)
        for key, value in predictions(by_tag[tag], workers).items():
            stored[f"{tag}/{key}"] = value
        np.savez(cache, **stored)
    return {tag: {m: stored[f"{tag}/{m}"] for m in ("pb",) + METHODS} for tag in tags}


def series(conds, n_series=3):
    """{'A': [...], 'B': [...], 'C': [...]} of conditions ranked by h at each beta, A highest."""
    out = {name: [] for name in "ABC"[:n_series]}
    for beta in sorted({c.beta for c in conds}):
        at_beta = sorted((c for c in conds if c.beta == beta), key=lambda c: -c.h)
        for name, c in zip(out, at_beta):
            out[name].append(c)
    return out


def plot(groups, fractions):
    fig, ax = plt.subplots(figsize=(10, 5))
    for name, conds in groups.items():
        dark, light, ls = SERIES[name]
        betas = [c.beta for c in conds]
        for m in METHODS:
            y = [fractions[c.tag][m] for c in conds]
            marker, size = MARKERS[m]
            ax.plot(betas, y, color=light, lw=2, alpha=0.8, ls=ls, zorder=1)
            ax.scatter(betas, y, s=size, marker=marker, color=dark, alpha=0.9, zorder=2)

    beta_of = {c.tag: c.beta for conds in groups.values() for c in conds}
    for letter, m in zip("abc", METHODS):
        tag = max(fractions, key=lambda t: fractions[t][m])
        x, y = beta_of[tag], fractions[tag][m]
        ax.scatter([x], [y], s=400, facecolors="none", edgecolors="0.3", linewidths=1.8, zorder=3)
        ax.annotate(letter, (x, y), xytext=(10, -24 if m != "cnn" else 8),
                    textcoords="offset points", fontweight="bold", color="0.3",
                    fontsize="large")

    marker_handles = [
        Line2D([0], [0], marker=MARKERS[m][0], color="w", markerfacecolor="black", markersize=10,
               label=LABELS[m])
        for m in ("lgcs", "cnn", "fk")
    ]
    legend = ax.legend(handles=marker_handles, loc="upper center", bbox_to_anchor=(0.2, -0.18),
                       ncol=3)
    ax.add_artist(legend)
    color_handles = [Line2D([0], [0], color=SERIES[n][0], lw=3, label=n) for n in groups]
    legend = ax.legend(handles=color_handles, loc="upper center", bbox_to_anchor=(0.78, -0.18),
                       ncol=len(color_handles))
    for text, n in zip(legend.get_texts(), groups):
        text.set_color(SERIES[n][0])

    ax.set_xlabel(r"$\beta$")
    ax.set_ylabel(rf"Fraction outside $\pm {100 * BAND:g}\%$ band")
    ax.grid(True, alpha=0.2)
    fig.tight_layout()
    return fig


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out-dir", type=Path, default=paths.figure_dir())
    p.add_argument("--recompute", action="store_true", help="ignore cached predictions")
    p.add_argument("--workers", type=int, default=3, help="CPU processes/threads")
    args = p.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(args.workers)
    plt.rcParams["font.size"] = 14.4

    conds = [c for c in conditions.load_conditions() if c.tag not in EXCLUDED]
    groups = series(conds)
    preds = load_predictions(args.out_dir / "diff_fraction_predictions.npz",
                             [c.tag for c in conds], args.recompute, args.workers)
    fractions = {
        tag: {m: fraction_outside(p["pb"], p[m]) for m in METHODS} for tag, p in preds.items()
    }
    for tag, f in fractions.items():
        print(tag, "  ".join(f"{m}={f[m]:.4f}" for m in METHODS))

    fig = plot(groups, fractions)
    out = args.out_dir / "diff_fraction.svg"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    print(out)


if __name__ == "__main__":
    main()
