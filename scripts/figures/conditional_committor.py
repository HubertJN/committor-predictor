"""Figures on committor fidelity: E[p_B|q], SD[p_B|q], omega^2 and a histogram test.

The brute-force committor is averaged in equal-occupancy bins of each
coordinate (committor.fidelity) on the held-out test set of the CNN. Writes
into output/figures:
    conditional_curves.svg  E[p_B|q] +- SD[p_B|q] against the quantile rank of
                            each coordinate, at the --example condition
    fidelity_vs_beta.svg    omega^2 of each coordinate with its 95% bootstrap
                            interval at every condition, from
                            output/tables/fidelity.csv (scripts/tables/fidelity.py)
    histogram_test.svg      p_B of the configurations within +-10% of a ladder
                            of LGCS values (default the 30, 50, 70 and 90th
                            percentiles of the nonzero LGCS), at the --example
                            condition, over the uniform subset (train,
                            validation and test)

Example:
    python scripts/figures/conditional_committor.py
"""

import argparse

import matplotlib.pyplot as plt
import numpy as np

from committor import conditions, database, fidelity, plotting, training_data


def plot_curves(table, names, tag, n_bins):
    """Conditional mean and spread of p_B against the quantile rank of each coordinate."""
    fig, axes = plt.subplots(1, len(names), figsize=(3.4 * len(names), 3.8), sharey=True)
    for ax, name in zip(axes, names):
        style = plotting.STYLES[name]
        s = fidelity.conditional_stats(table[name], table["pb"], n_bins)
        sd = np.sqrt(s["var"])
        # the coordinates live on different scales; the bin rank puts them on one axis
        rank = np.linspace(0.0, 1.0, s["mean"].size)
        ax.fill_between(rank, np.clip(s["mean"] - sd, 0, 1), np.clip(s["mean"] + sd, 0, 1),
                        color=style["color"], alpha=0.25, lw=0)
        ax.plot(rank, s["mean"], "-", marker=style["marker"], ms=4, color=style["color"])
        ax.set_title(rf"{style['label']}  ($\omega^2={s['omega2']:.3f}$)")
        ax.set_xlabel("quantile rank of coordinate")
        ax.set_ylim(-0.02, 1.02)
        ax.grid(alpha=0.2)
    axes[0].set_ylabel(r"$E[p_B\,|\,q]\ \pm\ \mathrm{SD}[p_B\,|\,q]$")
    beta, h = tag.split("_")
    fig.suptitle(rf"$\beta={beta}$, $h={h}$")
    fig.tight_layout()
    return fig


def plot_fidelity_vs_beta(summary, names):
    fig, ax = plt.subplots(figsize=(7.2, 4.4))
    for name in names:
        rows = summary[summary["coordinate"] == name].sort_values(["beta", "h"])
        style = plotting.STYLES[name]
        ax.errorbar(rows["beta"], rows["omega2"],
                    yerr=[rows["omega2"] - rows["omega2_low"], rows["omega2_high"] - rows["omega2"]],
                    marker=style["marker"], ms=5, lw=0, elinewidth=1.2, capsize=2,
                    color=style["color"], label=style["label"])
    ax.set_xlabel(r"$\beta$")
    ax.set_ylabel(r"committor fidelity $\omega^2$")
    ax.set_ylim(-0.05, 1.05)
    ax.grid(alpha=0.2)
    ax.legend(frameon=False, ncol=2, loc="center")
    fig.tight_layout()
    return fig


def plot_histogram_test(samples, sizes, tag):
    fig, axes = plt.subplots(1, len(sizes), figsize=(3.0 * len(sizes), 3.2), sharey=True)
    axes = np.atleast_1d(axes)
    edges = np.linspace(0.0, 1.0, 21)
    for ax, size, sample in zip(axes, sizes, samples):
        mean = float(np.mean(sample)) if sample.size else np.nan
        ax.hist(sample, bins=edges, color=plotting.STYLES["lgcs"]["color"], edgecolor="black",
                alpha=0.75)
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


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--n-bins", type=int, default=fidelity.N_BINS)
    p.add_argument("--example", default="0.550,0.070",
                   help="beta,h of the curves and histogram-test figures")
    p.add_argument("--ladder", type=float, nargs="+", default=None,
                   help="LGCS values of the histogram test (default 30-90th percentiles)")
    p.add_argument("--ladder-width", type=float, default=0.1,
                   help="fractional half-width of each LGCS window")
    args = p.parse_args()
    plotting.set_style()
    tag = conditions.tag(*(float(v) for v in args.example.split(",")))

    summary = plotting.load_fidelity()
    names = plotting.coordinates_in(summary)
    plotting.save(plot_curves(database.test_set(tag)[1], names, tag, args.n_bins),
                  "conditional_curves")
    plotting.save(plot_fidelity_vs_beta(summary, names), "fidelity_vs_beta")

    labelled = database.read_labelled(tag)
    labelled = labelled[training_data.split_labels(labelled["pb"]) != ""]
    lgcs, pb = labelled["lgcs"].to_numpy(), labelled["pb"].to_numpy()
    sizes = args.ladder or list(np.quantile(lgcs[lgcs > 0], [0.3, 0.5, 0.7, 0.9]))
    samples = [pb[np.abs(lgcs - size) <= args.ladder_width * size] for size in sizes]
    print(f"histogram test at {tag}, +-{100 * args.ladder_width:g}% windows:")
    for size, sample in zip(sizes, samples):
        print(f"  LGCS {size:.1f}: n={sample.size} mean p_B {sample.mean():.3f} "
              f"SD {sample.std(ddof=1):.3f}")
    plotting.save(plot_histogram_test(samples, sizes, tag), "histogram_test")


if __name__ == "__main__":
    main()
