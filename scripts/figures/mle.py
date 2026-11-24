"""Figure mle: brute-force nucleated fraction against time, with the fitted model.

One panel per condition: the fraction of the GASP swarm that has nucleated
(data/nucleation/nucleation_{tag}.npz), measured from the induction time, and
the 95% band of 1 - exp(-lambda t) from the maximum-likelihood lambda
(committor.brute_force).

Example:
    python scripts/figures/mle.py
    python scripts/figures/mle.py --conditions 0.511,0.058 0.588,0.080
    python scripts/figures/mle.py --no-title --font-size 15   # paper
"""

import argparse

import matplotlib.pyplot as plt
import numpy as np

from committor import brute_force, conditions, paths, plotting

CONDITIONS = ("0.550,0.093", "0.550,0.070", "0.550,0.058")


def plot_panel(ax, tag, title=True):
    d = brute_force.read(paths.nucleation_file(tag))
    fit = brute_force.rate_from_fraction(d["frac"], d["n"], d["L"], d["sample_interval"])
    t = np.arange(d["frac"].size) * d["sample_interval"] - fit["t_ind"]
    lam, se = fit["lambda"], fit["lambda_se"]
    ax.plot(t, d["frac"], color="tab:blue", label="Data")
    ax.fill_between(t, 1 - np.exp(-(lam - 1.96 * se) * t), 1 - np.exp(-(lam + 1.96 * se) * t),
                    color="tab:blue", alpha=0.2, label="95% Confidence")
    if title:
        beta, h = tag.split("_")
        ax.set_title(rf"$\beta={beta}$, $h={h}$")
    ax.set_xlabel("MC sweeps")
    ax.set_xlim(0, min(t[-1], 6.0 / lam))
    ax.set_ylim(bottom=0.0)
    ax.ticklabel_format(axis="x", style="sci", scilimits=(0, 0), useMathText=True)
    print(f"{tag}: lambda {lam:.4g} +- {se:.2g} per sweep, rate {fit['rate']:.4g} per site per sweep")


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--conditions", nargs="+", default=CONDITIONS, help="beta,h of each panel")
    p.add_argument("--no-title", action="store_true", help="no beta, h panel titles")
    p.add_argument("--font-size", type=float, default=plotting.FONT_SIZE)
    args = p.parse_args()
    plotting.FONT_SIZE = args.font_size
    plotting.set_style()
    tags = [conditions.tag(*(float(v) for v in c.split(","))) for c in args.conditions]

    fig, axes = plt.subplots(1, len(tags), figsize=(4.6 * len(tags), 3.8), sharey=True)
    axes = np.atleast_1d(axes)
    for ax, tag in zip(axes, tags):
        plot_panel(ax, tag, title=not args.no_title)
    axes[0].set_ylabel("Fraction of samples nucleated")
    axes[-1].legend(loc="lower right")
    fig.tight_layout()
    plotting.save(fig, "mle")


if __name__ == "__main__":
    main()
