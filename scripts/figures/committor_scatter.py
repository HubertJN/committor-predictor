"""Main-text figure committor_scatter: predicted against target committor on the test set.

Three panels, each at the condition where that coordinate has the largest
fraction of test configurations outside a +-2.5% band about y = x:
(a) p_B-NN at (0.511, 0.040), (b) LGCS at (0.511, 0.058), (c) FK at
(0.511, 0.028). LGCS and FK are mapped to a committor by a sigmoid fitted on
the test set itself. Panel (b) circles the worst prediction and the best one
with target in [0.2, 0.8]; these are the configurations of the saliency figure.
Each panel shows at most 10 points per target bin (50 bins), evenly spaced in
the prediction, plus the best and worst points; the band fraction uses all
test points.

The test set is the one the models were evaluated on: a subset of the GASP
training file that is uniform in p_B (10 bins, seed 42, at most 10000), of
which a random 20% (seed 42) is the test set.

Writes committor_scatter_{a,b,c}.svg. With --scan, the band fractions at every
condition are printed first and the panels use the worst conditions found.

Example:
    python scripts/figures/committor_scatter.py
"""

import argparse
import math
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib.colors import to_rgb
from scipy.optimize import curve_fit

from committor import clusters, conditions, model, paths, training_data

BAND = 0.025
SUBSET_BINS = 10
SUBSET_MAX = 10000
TEST_FRACTION = 0.2
SPLIT_SEED = 42
COORDINATES = ("cnn", "lgcs", "fk")
MARKERS = {"cnn": "o", "lgcs": "s", "fk": "^"}
# worst condition of each coordinate, from --scan
PANELS = {"cnn": (0.511, 0.040), "lgcs": (0.511, 0.058), "fk": (0.511, 0.028)}
BLUE, RED, GREEN = "#1F77B4", "#D62728", "#2CA02C"


def uniform_subset(pb, n_bins=SUBSET_BINS, max_total=SUBSET_MAX, seed=SPLIT_SEED):
    """Rows of the training file in the subset that is uniform in p_B.

    Every bin of p_B in [0, 1] gives the same number of rows, the size of the
    smallest interior bin (capped at max_total / n_bins), drawn without
    replacement; bins smaller than that give all their rows.

    Returns
    -------
    numpy.ndarray of int, sorted
    """
    rng = np.random.RandomState(seed)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    rows = []
    for i in range(n_bins):
        upper = pb <= edges[i + 1] if i == n_bins - 1 else pb < edges[i + 1]
        rows.append(np.flatnonzero((pb >= edges[i]) & upper))
    k = min(min(len(r) for r in rows[1:-1]), max_total // n_bins)
    picked = [rng.choice(r, size=min(k, len(r)), replace=False) for r in rows if min(k, len(r))]
    return np.sort(np.concatenate(picked))


def test_positions(n, test_fraction=TEST_FRACTION, seed=SPLIT_SEED):
    """Positions in the subset of the test set (same as sklearn train_test_split)."""
    return np.random.RandomState(seed).permutation(n)[: math.ceil(test_fraction * n)]


def load_test_set(beta, h):
    """Test grids and labels of a condition.

    Returns
    -------
    dict with grids (n, L, L), pb (labels rounded to float32, as the models
    were scored), pb_exact, pb_err, lgcs (from the GASP attrs) and pos (the
    position of each grid in the uniform subset, which seeds its FK draws).
    """
    path = paths.training_file(conditions.tag(beta, h))
    attrs = training_data.read_attrs(path)
    subset = uniform_subset(attrs["pb"])
    pos = test_positions(subset.size)
    rows = subset[pos]
    return {
        "grids": training_data.read_grids(path, rows),
        "pb": attrs["pb"][rows].astype(np.float32).astype(float),
        "pb_exact": attrs["pb"][rows],
        "pb_err": attrs["pb_err"][rows],
        "lgcs": attrs["lgcs"][rows],
        "pos": pos,
    }


def sigmoid(x, k, x0):
    """Logistic in x shifted and rescaled to be 0 at x = 0 and 1 as x -> inf."""
    base = 1.0 / (1.0 + np.exp(-k * (x - x0)))
    base0 = 1.0 / (1.0 + np.exp(k * x0))
    return (base - base0) / (1.0 - base0 + 1e-10)


def fit_sigmoid(x, y):
    """Least-squares (k, x0) of sigmoid(x) to y; (0.1, median x) if the fit fails."""
    p0 = [0.1, float(np.median(x))]
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        try:
            return tuple(curve_fit(sigmoid, x, y, p0=p0, maxfev=10000)[0])
        except RuntimeError:
            return tuple(p0)


def predictions(beta, h, net=None, workers=3):
    """Test labels and the committor predicted by each coordinate.

    Returns
    -------
    dict with the test set of load_test_set plus pred_cnn, pred_lgcs, pred_fk.
    """
    data = load_test_set(beta, h)
    tag = conditions.tag(beta, h)
    if net is None:
        net = model.load_model(paths.model_file(tag), device="cpu")
    data["pred_cnn"] = model.predict(net, data["grids"])
    data["pred_lgcs"] = sigmoid(data["lgcs"], *fit_sigmoid(data["lgcs"], data["pb"]))
    data["fk"] = clusters.fk_parallel(data["grids"], beta, h, indices=data["pos"],
                                      workers=workers)
    data["pred_fk"] = sigmoid(data["fk"], *fit_sigmoid(data["fk"], data["pb"]))
    return data


def outside_band(y_true, y_pred, band=BAND):
    """Fraction of predictions further than band from the target."""
    return float(np.mean(np.abs(y_pred - y_true) > band))


def best_worst(y_true, y_pred):
    """Index of the worst prediction and of the best one with target in [0.2, 0.8]."""
    err = np.abs(y_pred - y_true)
    central = np.flatnonzero((y_true >= 0.2) & (y_true <= 0.8))
    best = central[np.argmin(err[central])] if central.size else np.argmin(err)
    return int(best), int(np.argmax(err))


def thin(y_true, y_pred, n_bins=50, per_bin=10):
    """Indices of at most per_bin points per target bin, evenly spaced in prediction."""
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    keep = []
    for i in range(n_bins):
        upper = y_true <= edges[i + 1] if i == n_bins - 1 else y_true < edges[i + 1]
        idx = np.flatnonzero((y_true >= edges[i]) & upper)
        idx = idx[np.argsort(y_pred[idx])]
        if idx.size > per_bin:
            idx = idx[np.round(np.linspace(0, idx.size - 1, per_bin)).astype(int)]
        keep.extend(idx.tolist())
    return np.asarray(keep, dtype=int)


def lighten(color, amount):
    rgb = np.asarray(to_rgb(color))
    return tuple(rgb + (1.0 - rgb) * amount)


def plot_panel(y_true, y_pred, marker, highlight=False, ylabel=True):
    best, worst = best_worst(y_true, y_pred)
    shown = np.union1d(thin(y_true, y_pred), [best, worst])

    fig, ax = plt.subplots(figsize=(5, 5))
    ax.scatter(y_true[shown], y_pred[shown], s=30, marker=marker, color=BLUE, alpha=0.5,
               zorder=2)
    ax.plot([0, 1], [0, 1], "-", color=RED, linewidth=2, alpha=0.7, zorder=4)
    x = np.linspace(0, 1, 100)
    lower, upper = np.clip(x - BAND, 0, 1), np.clip(x + BAND, 0, 1)
    ax.plot(x, upper, "--", color=RED, linewidth=2, alpha=0.7, zorder=4,
            label=rf"$\pm${100 * BAND:g}% band")
    ax.plot(x, lower, "--", color=RED, linewidth=2, alpha=0.7, zorder=4)
    ax.fill_between(x, lower, upper, color=RED, alpha=0.1, zorder=3)
    if highlight:
        for i, color, amount, label in ((worst, RED, 0.25, "Worst"), (best, GREEN, 0.5, "Best")):
            ax.scatter([y_true[i]], [y_pred[i]], s=200, marker="o", facecolors="none",
                       edgecolors=lighten(color, amount), linewidths=2.5, label=label, zorder=10)
    ax.set_xlabel("Target Committor")
    if ylabel:
        ax.set_ylabel("Predicted Committor")
    ax.grid(True, alpha=0.2, zorder=0)
    ax.legend(loc="upper left")
    ax.set_aspect("equal")
    fig.tight_layout()
    return fig


def scan():
    """Band fraction of every coordinate at every condition.

    Returns
    -------
    dict of coordinate -> (beta, h, predictions) at its worst condition
    """
    worst = {}
    for c in conditions.load_conditions():
        d = predictions(c.beta, c.h)
        fracs = {cv: outside_band(d["pb"], d[f"pred_{cv}"]) for cv in COORDINATES}
        print(f"{c.tag}: " + "  ".join(f"{cv}={f:.4f}" for cv, f in fracs.items()), flush=True)
        for cv, f in fracs.items():
            if f > worst.get(cv, (-1.0,))[0]:
                worst[cv] = (f, c.beta, c.h, d)
    return {cv: (b, h, d) for cv, (_, b, h, d) in worst.items()}


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--scan", action="store_true", help="find the worst conditions first")
    p.add_argument("--out-dir", type=Path, default=paths.figure_dir())
    args = p.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(3)
    plt.rcParams.update({"font.size": 16, "xtick.labelsize": 14.4, "ytick.labelsize": 14.4,
                         "legend.fontsize": 14.4, "svg.fonttype": "none"})

    if args.scan:
        panels = scan()
    else:
        panels = {cv: (b, h, predictions(b, h)) for cv, (b, h) in PANELS.items()}
    for letter, cv in zip("abc", COORDINATES):
        beta, h, d = panels[cv]
        frac = outside_band(d["pb"], d[f"pred_{cv}"])
        print(f"({letter}) {cv} at beta={beta:.3f}, h={h:.3f}: {d['pb'].size} test points, "
              f"fraction outside band {frac:.4f}")
        fig = plot_panel(d["pb"], d[f"pred_{cv}"], MARKERS[cv], highlight=cv == "lgcs",
                         ylabel=letter == "a")
        out = args.out_dir / f"committor_scatter_{letter}.svg"
        fig.savefig(out)
        plt.close(fig)
        print(out)


if __name__ == "__main__":
    main()
