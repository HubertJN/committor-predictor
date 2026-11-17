"""Figures size_perimeter_map and size_perimeter_weights: the size and perimeter coordinate.

size_perimeter is a n + b P + c, with n the size and P the perimeter of the
largest geometric cluster and (a, b, c) a logistic model of p_B fitted per
condition on its training rows (committor.database.size_perimeter_coefficients).

size_perimeter_map: the labelled configurations of one condition in the
(n, P) plane, coloured by p_B, with the fitted isocommittor lines
p_B = 0.1, 0.5, 0.9 and the smallest perimeter a cluster of n spins can have,
2 ceil(2 sqrt(n)).
size_perimeter_weights: the fitted weight of the perimeter relative to the size,
b / a, for every condition. The classical nucleation energy of a cluster,
2 P - 2 h n, would weigh them as b / a = -1 / h, between -36 and -8 here.

Example:
    python scripts/figures/size_perimeter.py --example 0.550,0.070
"""

import argparse

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from committor import conditions, coordinates, database, plotting

LEVELS = (0.1, 0.5, 0.9)


def with_condition(table):
    """Add tag and regime columns from beta and h."""
    regime = {(round(c.beta, 6), round(c.h, 6)): c.regime for c in conditions.load_conditions()}
    keys = list(zip(table["beta"].round(6), table["h"].round(6)))
    return table.assign(tag=[conditions.tag(b, h) for b, h in keys],
                        regime=[regime[k] for k in keys])


def plot_map(tag, fit):
    labelled = database.read_labelled(tag)
    n, P = coordinates.size_and_perimeter(database.read_labelled_grids(tag)).T
    fig, ax = plt.subplots(figsize=(6.4, 4.8))
    points = ax.scatter(n, P, c=labelled["pb"], cmap="viridis", vmin=0, vmax=1, s=6,
                        alpha=0.7, linewidth=0, rasterized=True)
    fig.colorbar(points, ax=ax, label=r"$p_B$")
    grid = np.linspace(0, n.max(), 200)
    ax.plot(grid, 2 * np.ceil(2 * np.sqrt(grid)), color="0.3", ls=":", lw=1.3,
            label="most compact")
    for level, ls in zip(LEVELS, ("--", "-", "-.")):
        logit = np.log(level / (1 - level))
        ax.plot(grid, (logit - fit["c"] - fit["a"] * grid) / fit["b"], color="black", ls=ls,
                lw=1.4, label=rf"fit, $p_B = {level}$")
    ax.set_xlim(0, n.max() * 1.02)
    ax.set_ylim(0, P.max() * 1.05)
    ax.set_xlabel(r"size $n$ of the largest cluster")
    ax.set_ylabel(r"perimeter $P$")
    ax.set_title(rf"$\beta = {fit['beta']:.3f}$, $h = {fit['h']:.3f}$", fontsize=plotting.FONT_SIZE)
    ax.legend(frameon=False, loc="upper left", fontsize=plotting.FONT_SIZE * 0.75)
    fig.tight_layout()
    return fig


def plot_weights(fits):
    fig, ax = plt.subplots(figsize=(6.4, 4.4))
    for regime, color in plotting.REGIME_COLORS.items():
        subset = fits[fits["regime"] == regime]
        ax.scatter(subset["h"], subset["b"] / subset["a"], s=52, color=color,
                   marker=plotting.STYLES["size_perimeter"]["marker"], edgecolor="black",
                   linewidth=0.4, label=regime)
    ax.axhline(0.0, color="0.3", lw=1.0)
    ax.set_xlabel(r"field $h$")
    ax.set_ylabel(r"perimeter weight relative to size, $b/a$")
    ax.text(0.98, 0.04, r"nucleation energy $2P - 2hn$: $b/a = -1/h$ (from $-36$ to $-8$)",
            transform=ax.transAxes, ha="right", fontsize=plotting.FONT_SIZE * 0.75)
    ax.grid(alpha=0.2)
    ax.legend(frameon=False, title="regime", fontsize=plotting.FONT_SIZE * 0.8,
              title_fontsize=plotting.FONT_SIZE * 0.8)
    fig.tight_layout()
    return fig


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--example", default="0.550,0.070", help="beta,h of the map")
    args = p.parse_args()
    plotting.set_style()

    fits = with_condition(pd.DataFrame([
        {"beta": c.beta, "h": c.h, **database.size_perimeter_coefficients(c.tag)}
        for c in conditions.load_conditions()]))
    print(fits.assign(b_over_a=fits["b"] / fits["a"])[
        ["tag", "regime", "a", "b", "c", "b_over_a"]].round(4).to_string(index=False))
    tag = conditions.tag(*(float(v) for v in args.example.split(",")))
    plotting.save(plot_map(tag, fits[fits["tag"] == tag].iloc[0]), "size_perimeter_map")
    plotting.save(plot_weights(fits), "size_perimeter_weights")


if __name__ == "__main__":
    main()
