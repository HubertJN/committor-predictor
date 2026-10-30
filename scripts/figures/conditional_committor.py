"""Revision figures on committor fidelity: E[p_B|q], Var[p_B|q], omega^2 and a histogram test.

The tolerance-band metric of diff_fraction depends on a fitted sigmoid, so it
mixes genuine scatter with misfit of that functional form. Here the
brute-force committor is instead averaged in 20 equal-occupancy bins of each
coordinate (committor.fidelity), on the held-out test set of the CNN training
split (committor.training_data.load_test_set). The coordinates are the CNN
prediction, the LGCS from the GASP attrs and the mean largest FK cluster
(32 bond draws, seeded with --fk-seed by the position in the uniform subset;
the original script used 20240513, not the package default).

Writes into --out-dir:
    conditional_curves.svg  E[p_B|q] +- SD[p_B|q] against the quantile rank of
                            each coordinate, at the --example condition
    fidelity_vs_beta.svg    omega^2 with its 95% bootstrap interval (200
                            resamples) at every condition but (0.511, 0.028)
    histogram_test.svg      p_B of configurations within +-10% of a ladder of
                            LGCS values (default the 30, 50, 70 and 90th
                            percentiles of the nonzero LGCS), at the --example
                            condition, over the whole uniform subset (train,
                            validation and test)
    fidelity_summary.csv    eta2, omega2, rms_resid, omega2_lo, omega2_hi of
                            each coordinate at all 21 conditions (columns as
                            the original revision_fidelity_summary.csv)
and prints the medians over the 20 included conditions.

The coordinates take about 20 s per condition on 4 cores (about 6 minutes in all); they
are cached in {out_dir}/conditional_committor_coordinates.npz and reused
unless --recompute is given.

Example:
    python scripts/figures/conditional_committor.py
"""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch

from committor import clusters, conditions, fidelity, model, paths, training_data

EXCLUDED = ("0.511_0.028",)
COORDINATES = ("cnn", "lgcs", "fk")
# coordinate names in the summary CSV columns, as in the original script
COLUMN_NAMES = {"cnn": "cnn", "lgcs": "lcs", "fk": "fk"}
LABELS = {"cnn": r"$p_B$-NN", "lgcs": "LGCS", "fk": "FK"}
COLORS = {"cnn": "#1F77B4", "lgcs": "#2CA02C", "fk": "#9467BD"}
FK_SEED = 20240513
BOOT_SEED = 12345


def coordinates(condition, fk_seed=FK_SEED, workers=3):
    """Test-set labels and the three coordinates at one condition.

    Returns
    -------
    dict of str -> numpy.ndarray, keys pb (unrounded labels), cnn, lgcs, fk
    """
    data = training_data.load_test_set(paths.training_file(condition.tag))
    net = model.load_model(paths.model_file(condition.tag), device="cpu")
    return {
        "pb": data["pb_exact"],
        "cnn": model.predict(net, data["grids"]),
        "lgcs": data["lgcs"],
        "fk": clusters.fk_parallel(data["grids"], condition.beta, condition.h,
                                   indices=data["pos"], seed=fk_seed, workers=workers),
    }


def load_coordinates(cache, conds, recompute=False, fk_seed=FK_SEED, workers=3):
    """Coordinates for every condition, computing and caching those not in `cache`."""
    stored = {}
    if cache.exists() and not recompute:
        with np.load(cache) as d:
            stored = {k: d[k] for k in d.files}
        if int(stored.get("fk_seed", fk_seed)) != fk_seed:
            stored = {}
    stored["fk_seed"] = np.array(fk_seed)
    for c in conds:
        if f"{c.tag}/pb" in stored:
            continue
        print(f"computing {c.tag}", flush=True)
        for key, value in coordinates(c, fk_seed, workers).items():
            stored[f"{c.tag}/{key}"] = value
        np.savez(cache, **stored)
    keys = ("pb",) + COORDINATES
    return {c.tag: {k: stored[f"{c.tag}/{k}"] for k in keys} for c in conds}


def statistics(coords, conds, n_bins, n_boot, seed=BOOT_SEED):
    """conditional_stats of every coordinate at every condition, plus omega2_lo, omega2_hi.

    One generator is shared by all bootstraps, in the order condition then
    coordinate, as in the original script.
    """
    rng = np.random.default_rng(seed)
    out = {}
    for c in conds:
        d = coords[c.tag]
        for cv in COORDINATES:
            s = fidelity.conditional_stats(d[cv], d["pb"], n_bins)
            s["omega2_lo"], s["omega2_hi"] = fidelity.bootstrap_omega2(
                d[cv], d["pb"], n_bins, n_boot, rng)
            out[c.tag, cv] = s
    return out


def plot_curves(stats, tag):
    """Conditional mean and spread of p_B against the quantile rank of each coordinate."""
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.2))
    for ax, cv in zip(axes, COORDINATES):
        s = stats[tag, cv]
        sd = np.sqrt(s["var"])
        # the coordinates live on different scales; the bin rank puts them on one axis
        rank = np.linspace(0.0, 1.0, s["mean"].size)
        ax.fill_between(rank, np.clip(s["mean"] - sd, 0, 1), np.clip(s["mean"] + sd, 0, 1),
                        color=COLORS[cv], alpha=0.25, lw=0)
        ax.plot(rank, s["mean"], "-o", ms=4, color=COLORS[cv])
        ax.set_title(rf"{LABELS[cv]}  ($\omega^2={s['omega2']:.3f}$)")
        ax.set_xlabel("quantile rank of coordinate")
        ax.set_ylim(-0.02, 1.02)
        ax.grid(alpha=0.2)
    axes[0].set_ylabel(r"$E[p_B\,|\,q]\ \pm\ \mathrm{SD}[p_B\,|\,q]$")
    beta, h = tag.split("_")
    fig.suptitle(rf"$\beta={beta}$, $h={h}$")
    fig.tight_layout()
    return fig


def plot_fidelity_vs_beta(stats, conds):
    fig, ax = plt.subplots(figsize=(7.2, 4.4))
    for cv in COORDINATES:
        rows = sorted(conds, key=lambda c: c.beta)
        y = np.array([stats[c.tag, cv]["omega2"] for c in rows])
        lo = np.array([stats[c.tag, cv]["omega2_lo"] for c in rows])
        hi = np.array([stats[c.tag, cv]["omega2_hi"] for c in rows])
        ax.errorbar([c.beta for c in rows], y, yerr=[y - lo, hi - y], marker="o", ms=5, lw=0,
                    elinewidth=1.2, capsize=2, color=COLORS[cv], label=LABELS[cv])
    ax.set_xlabel(r"$\beta$")
    ax.set_ylabel(r"committor fidelity $\omega^2$")
    ax.grid(alpha=0.2)
    ax.legend(frameon=False)
    fig.tight_layout()
    return fig


def subset_labels(tag):
    """LGCS and p_B of the whole uniform subset the CNN was trained on."""
    attrs = training_data.read_attrs(paths.training_file(tag))
    rows = training_data.uniform_subset(attrs["pb"])
    return attrs["lgcs"][rows], attrs["pb"][rows]


def histogram_windows(lgcs, pb, sizes, width):
    """p_B of the configurations with |LGCS - size| <= width * size, for each size."""
    return [pb[np.abs(lgcs - size) <= width * size] for size in sizes]


def plot_histogram_test(samples, sizes, tag):
    fig, axes = plt.subplots(1, len(sizes), figsize=(3.0 * len(sizes), 3.2), sharey=True)
    axes = np.atleast_1d(axes)
    edges = np.linspace(0.0, 1.0, 21)
    for ax, size, sample in zip(axes, sizes, samples):
        mean = float(np.mean(sample)) if sample.size else np.nan
        ax.hist(sample, bins=edges, color=COLORS["lgcs"], edgecolor="black", alpha=0.75)
        ax.axvline(mean, color="#D62728", lw=1.8, ls="--")
        ax.set_title(rf"LGCS $\approx {size:g}$" + "\n"
                     + rf"$n={sample.size}$, $\bar p_B={mean:.2f}$")
        ax.set_xlabel(r"$p_B$")
        ax.grid(alpha=0.2)
    axes[0].set_ylabel("count")
    beta, h = tag.split("_")
    fig.suptitle(rf"Histogram test, $\beta={beta}$, $h={h}$")
    fig.tight_layout()
    return fig


def write_summary(stats, conds, path):
    columns = ["beta", "h", "regime"]
    for cv in COORDINATES:
        name = COLUMN_NAMES[cv]
        columns += [f"eta2_{name}", f"omega2_{name}", f"rms_resid_{name}", f"omega2_lo_{name}",
                    f"omega2_hi_{name}"]
    lines = [",".join(columns)]
    for c in conds:
        row = [f"{c.beta:.3f}", f"{c.h:.3f}", c.regime]
        for cv in COORDINATES:
            s = stats[c.tag, cv]
            row += [f"{s[k]:.6g}" for k in ("eta2", "omega2", "rms_residual", "omega2_lo",
                                             "omega2_hi")]
        lines.append(",".join(row))
    Path(path).write_text("\n".join(lines) + "\n")


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out-dir", type=Path, default=paths.figure_dir())
    p.add_argument("--recompute", action="store_true", help="ignore cached coordinates")
    p.add_argument("--workers", type=int, default=3, help="CPU processes/threads")
    p.add_argument("--n-bins", type=int, default=20)
    p.add_argument("--n-boot", type=int, default=200)
    p.add_argument("--fk-seed", type=int, default=FK_SEED)
    p.add_argument("--example", default="0.550,0.070",
                   help="beta,h of the curves and histogram-test figures")
    p.add_argument("--ladder", type=float, nargs="+", default=None,
                   help="LGCS values of the histogram test (default 30-90th percentiles)")
    p.add_argument("--ladder-width", type=float, default=0.1,
                   help="fractional half-width of each LGCS window")
    args = p.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(args.workers)
    plt.rcParams.update({"font.size": 13, "axes.titlesize": 13, "axes.labelsize": 13,
                         "xtick.labelsize": 13 * 0.85, "ytick.labelsize": 13 * 0.85,
                         "legend.fontsize": 13 * 0.8, "font.family": "serif"})

    conds = conditions.load_conditions()
    coords = load_coordinates(args.out_dir / "conditional_committor_coordinates.npz", conds,
                              args.recompute, args.fk_seed, args.workers)
    stats = statistics(coords, conds, args.n_bins, args.n_boot)
    write_summary(stats, conds, args.out_dir / "fidelity_summary.csv")

    included = [c for c in conds if c.tag not in EXCLUDED]
    print(f"medians over {len(included)} conditions, {args.n_bins} bins:")
    for cv in COORDINATES:
        omega2 = np.array([stats[c.tag, cv]["omega2"] for c in included])
        resid = np.array([stats[c.tag, cv]["rms_residual"] for c in included])
        print(f"  {cv:5s} omega^2 {np.median(omega2):.3f} [{omega2.min():.3f}, "
              f"{omega2.max():.3f}]  residual scatter {np.median(resid):.3f}")

    example = conditions.tag(*(float(v) for v in args.example.split(",")))
    figures = {"conditional_curves.svg": plot_curves(stats, example),
               "fidelity_vs_beta.svg": plot_fidelity_vs_beta(stats, included)}

    lgcs, pb = subset_labels(example)
    sizes = args.ladder
    if sizes is None:
        sizes = list(np.quantile(lgcs[lgcs > 0], [0.3, 0.5, 0.7, 0.9]))
    samples = histogram_windows(lgcs, pb, sizes, args.ladder_width)
    print(f"histogram test at {example}, +-{100 * args.ladder_width:g}% windows:")
    for size, sample in zip(sizes, samples):
        print(f"  LGCS {size:.1f}: n={sample.size} mean p_B {sample.mean():.3f} "
              f"SD {sample.std(ddof=1):.3f}")
    figures["histogram_test.svg"] = plot_histogram_test(samples, sizes, example)

    for name, fig in figures.items():
        fig.savefig(args.out_dir / name, bbox_inches="tight")
        plt.close(fig)
        print(args.out_dir / name)
    print(args.out_dir / "fidelity_summary.csv")


if __name__ == "__main__":
    main()
