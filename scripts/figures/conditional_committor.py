"""Figures on committor fidelity: E[p_B|q], SD[p_B|q] and a histogram test.

The brute-force committor is averaged in equal-occupancy bins of each
coordinate (committor.fidelity) on the held-out test set of the CNN. Writes
into output/figures:
    conditional_curves.svg  E[p_B|q] +- SD[p_B|q] against the quantile rank of
                            each coordinate, at the --example condition, with
                            the residual sigma_res in the corner of each panel
    histogram_test.svg      p_B of the configurations within +-10% of a ladder
                            of LGCS values (default the 30, 50, 70 and 90th
                            percentiles of the nonzero LGCS), at the --example
                            condition, over the uniform subset (train,
                            validation and test)

Example:
    python scripts/figures/conditional_committor.py
    python scripts/figures/conditional_committor.py --example 0.511,0.058 \
        --coordinates cnn lgcs fk --no-residual   # thesis
    python scripts/figures/conditional_committor.py --no-title --font-size 14   # paper
    python scripts/figures/conditional_committor.py --histogram-columns 2 --no-title   # paper histogram test
"""

import argparse

import matplotlib.pyplot as plt
import numpy as np

from committor import conditions, coordinates, database, fidelity, plotting, training_data


def plot_curves(table, names, tag, n_bins, residual=True, title=True, height=3.8, n_markers=20):
    """Conditional mean and spread of p_B against the quantile rank of each coordinate."""
    fig, axes = plt.subplots(1, len(names), figsize=(3.4 * len(names), height), sharey=True)
    for ax, name in zip(axes, names):
        style = plotting.STYLES[name]
        s = fidelity.conditional_stats(table[name], table["pb"], n_bins)
        sd = np.sqrt(s["var"])
        # the coordinates live on different scales; the bin rank puts them on one axis
        rank = np.linspace(0.0, 1.0, s["mean"].size)
        ax.fill_between(rank, np.clip(s["mean"] - sd, 0, 1), np.clip(s["mean"] + sd, 0, 1),
                        color=style["color"], alpha=0.25, lw=0)
        # line and band through every bin; markers on about n_markers of them
        marked = np.unique(np.round(np.linspace(0, rank.size - 1, min(n_markers, rank.size))))
        ax.plot(rank, s["mean"], "-", marker=style["marker"], ms=4, color=style["color"],
                markevery=marked.astype(int).tolist())
        ax.set_title(style["label"])
        if residual:  # bottom right, below the rising curve
            ax.text(0.96, 0.04, rf"$\sigma_\mathrm{{res}}={s['rms_residual']:.3f}$",
                    transform=ax.transAxes, ha="right", va="bottom")
        ax.set_xlabel("quantile rank of coordinate")
        ax.set_ylim(-0.02, 1.02)
        ax.grid(alpha=0.2)
    axes[0].set_ylabel("mean committor")
    if title:
        beta, h = tag.split("_")
        fig.suptitle(rf"$\beta={beta}$, $h={h}$")
    fig.tight_layout()
    return fig


def plot_histogram_test(samples, sizes, tag, columns=None, title=True):
    columns = columns or len(sizes)
    rows = -(-len(sizes) // columns)
    fig, axes = plt.subplots(rows, columns, figsize=(3.0 * columns, 3.2 * rows), sharey=True)
    axes = np.atleast_1d(axes).ravel()
    for ax in axes[len(sizes):]:
        ax.set_visible(False)
    edges = np.linspace(0.0, 1.0, 21)
    for ax, size, sample in zip(axes, sizes, samples):
        mean = float(np.mean(sample)) if sample.size else np.nan
        ax.hist(sample, bins=edges, color=plotting.STYLES["lgcs"]["color"], edgecolor="black",
                alpha=0.75)
        ax.axvline(mean, color="#D62728", lw=1.8, ls="--")
        ax.set_title(rf"LGCS $\approx {size:g}$" + "\n"
                     + rf"$n={sample.size}$, $\langle p_B\rangle={mean:.2f}$")
        ax.set_xlabel(r"$p_B$")
        ax.grid(alpha=0.2)
    for ax in axes[::columns]:
        ax.set_ylabel("count")
    if title:
        beta, h = tag.split("_")
        fig.suptitle(rf"Histogram test, $\beta={beta}$, $h={h}$")
    fig.tight_layout()
    return fig


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--n-bins", type=int, default=fidelity.N_BINS)
    p.add_argument("--markers", type=int, default=20,
                   help="markers on each curve, spread evenly over the bins")
    p.add_argument("--example", default="0.550,0.070",
                   help="beta,h of the curves and histogram-test figures")
    p.add_argument("--ladder", type=float, nargs="+", default=None,
                   help="LGCS values of the histogram test (default 30-90th percentiles)")
    p.add_argument("--ladder-width", type=float, default=0.1,
                   help="fractional half-width of each LGCS window")
    p.add_argument("--coordinates", nargs="+", default=list(coordinates.NAMES),
                   choices=list(coordinates.NAMES), help="panels of the curves figure")
    p.add_argument("--no-residual", action="store_true",
                   help="leave the residual out of the panels")
    p.add_argument("--no-title", action="store_true", help="no beta, h title on the figures")
    p.add_argument("--font-size", type=float, default=plotting.FONT_SIZE)
    p.add_argument("--height", type=float, default=3.8, help="height of the curves figure")
    p.add_argument("--histogram-columns", type=int, default=None,
                   help="panels per row of the histogram test (default one row)")
    args = p.parse_args()
    plotting.FONT_SIZE = args.font_size
    plotting.set_style()
    tag = conditions.tag(*(float(v) for v in args.example.split(",")))

    plotting.save(plot_curves(database.test_set(tag)[1], args.coordinates, tag, args.n_bins,
                              residual=not args.no_residual, title=not args.no_title,
                              height=args.height, n_markers=args.markers),
                  "conditional_curves")

    labelled = database.read_labelled(tag)
    labelled = labelled[training_data.split_labels(labelled["pb"]) != ""]
    lgcs, pb = labelled["lgcs"].to_numpy(), labelled["pb"].to_numpy()
    sizes = args.ladder or list(np.quantile(lgcs[lgcs > 0], [0.3, 0.5, 0.7, 0.9]))
    samples = [pb[np.abs(lgcs - size) <= args.ladder_width * size] for size in sizes]
    print(f"histogram test at {tag}, +-{100 * args.ladder_width:g}% windows:")
    for size, sample in zip(sizes, samples):
        print(f"  LGCS {size:.1f}: n={sample.size} mean p_B {sample.mean():.3f} "
              f"SD {sample.std(ddof=1):.3f}")
    plotting.save(plot_histogram_test(samples, sizes, tag, args.histogram_columns,
                                      title=not args.no_title),
                  "histogram_test")


if __name__ == "__main__":
    main()
