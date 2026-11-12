"""Figures size_perimeter_map, size_perimeter_weights and size_perimeter_scan.

Two coordinates combine the size n and perimeter P of the largest geometric cluster:
    size_perimeter      a n + b P + c, (a, b, c) of a logistic model of p_B fitted
                        per condition (output/tables/size_perimeter_fit.csv)
    size_perimeter_its  n + lambda P, lambda chosen without p_B as the value that
                        maximises the MSM's slowest implied timescale
                        (output/tables/size_perimeter_its_scan.csv)

size_perimeter_map: the labelled configurations of one condition in the (n, P)
plane, coloured by p_B, with the fitted isocommittor lines p_B = 0.1, 0.5, 0.9,
the direction of the ITS-chosen coordinate through the p_B = 0.5 point, and the
smallest perimeter n spins can have, 2 ceil(2 sqrt(n)).
size_perimeter_weights: the weight of the perimeter relative to the size from
both coordinates, b / a and lambda, for every condition. The classical
nucleation energy of a cluster, 2 P - 2 h n, would weigh them as -1 / h,
between -36 and -8 here.
size_perimeter_scan: the slowest implied timescale against lambda, relative to
lambda = 0 (the LGCS), for every condition.

Example:
    python scripts/figures/size_perimeter.py --example 0.550,0.070
"""

import argparse

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from committor import conditions, coordinates, database, paths, plotting

LEVELS = (0.1, 0.5, 0.9)


def with_condition(table):
    """Add tag and regime columns from beta and h."""
    regime = {(round(c.beta, 6), round(c.h, 6)): c.regime for c in conditions.load_conditions()}
    keys = list(zip(table["beta"].round(6), table["h"].round(6)))
    return table.assign(tag=[conditions.tag(b, h) for b, h in keys],
                        regime=[regime[k] for k in keys])


def plot_map(tag, fit, lam):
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
                lw=1.4, label=rf"$p_B$ fit, $p_B = {level}$")
    if lam is not None and lam != 0:
        # the ITS coordinate's level line through the fitted p_B = 0.5 point at the median P
        P0 = np.median(P)
        n0 = (-fit["c"] - fit["b"] * P0) / fit["a"]
        ax.plot(grid, P0 - (grid - n0) / lam, color=plotting.STYLES["size_perimeter_its"]["color"],
                lw=1.6, label=rf"ITS, $\lambda = {lam:+.1f}$")
    elif lam == 0:
        ax.axvline((-fit["c"] - fit["b"] * np.median(P)) / fit["a"],
                   color=plotting.STYLES["size_perimeter_its"]["color"], lw=1.6,
                   label=r"ITS, $\lambda = 0$")
    ax.set_xlim(0, n.max() * 1.02)
    ax.set_ylim(0, P.max() * 1.05)
    ax.set_xlabel(r"size $n$ of the largest cluster")
    ax.set_ylabel(r"perimeter $P$")
    ax.set_title(rf"$\beta = {fit['beta']:.3f}$, $h = {fit['h']:.3f}$", fontsize=plotting.FONT_SIZE)
    ax.legend(frameon=False, loc="upper left", fontsize=plotting.FONT_SIZE * 0.7)
    fig.tight_layout()
    return fig


def plot_weights(fits, chosen):
    fig, ax = plt.subplots(figsize=(6.4, 4.4))
    for name, x, y in (("size_perimeter", fits["h"], fits["b"] / fits["a"]),
                       ("size_perimeter_its", chosen["h"], chosen["lambda"])):
        style = plotting.STYLES[name]
        ax.scatter(x, y, s=52, color=style["color"], marker=style["marker"], edgecolor="black",
                   linewidth=0.4, label=style["label"])
    ax.axhline(0.0, color="0.3", lw=1.0)
    ax.set_xlabel(r"field $h$")
    ax.set_ylabel(r"perimeter weight relative to size")
    ax.text(0.98, 0.04, r"nucleation energy $2P - 2hn$: $-1/h$ (from $-36$ to $-8$)",
            transform=ax.transAxes, ha="right", fontsize=plotting.FONT_SIZE * 0.75)
    ax.grid(alpha=0.2)
    ax.legend(frameon=False, fontsize=plotting.FONT_SIZE * 0.8)
    fig.tight_layout()
    return fig


def plot_scan(scans):
    fig, ax = plt.subplots(figsize=(6.4, 4.4))
    for tag, scan in scans.groupby("tag"):
        zero = scan.loc[np.isclose(scan["lambda"], 0.0), "its"].iloc[0]
        color = plotting.REGIME_COLORS[scan["regime"].iloc[0]]
        ax.plot(scan["lambda"], scan["its"] / zero, color=color, alpha=0.6, lw=1.2)
        best = scan[scan["chosen"]]
        ax.plot(best["lambda"], best["its"] / zero, "o", color=color, ms=5)
    for regime, color in plotting.REGIME_COLORS.items():
        ax.plot([], [], color=color, label=regime)
    ax.axvline(0.0, color="0.3", lw=1.0)
    ax.axhline(1.0, color="0.3", lw=1.0, ls="--")
    ax.set_xlabel(r"$\lambda$ in $n + \lambda P$")
    ax.set_ylabel(r"slowest implied timescale / its value at $\lambda = 0$")
    ax.grid(alpha=0.2)
    ax.legend(frameon=False, title="regime (dot: chosen)", fontsize=plotting.FONT_SIZE * 0.8,
              title_fontsize=plotting.FONT_SIZE * 0.8)
    fig.tight_layout()
    return fig


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--example", default="0.550,0.070", help="beta,h of the map")
    args = p.parse_args()
    plotting.set_style()

    fits = with_condition(database.size_perimeter_fits())
    scans = with_condition(pd.read_csv(paths.size_perimeter_scan_file()))
    scans["chosen"] = scans["chosen"].astype(bool)
    chosen = scans[scans["chosen"]]
    report = fits.merge(chosen[["tag", "lambda", "ref_lag"]], on="tag")
    print(report.assign(b_over_a=report["b"] / report["a"])[
        ["tag", "regime", "a", "b", "c", "b_over_a", "lambda", "ref_lag"]].round(4).to_string(index=False))

    tag = conditions.tag(*(float(v) for v in args.example.split(",")))
    lam = chosen.loc[chosen["tag"] == tag, "lambda"]
    plotting.save(plot_map(tag, fits[fits["tag"] == tag].iloc[0],
                           float(lam.iloc[0]) if len(lam) else None), "size_perimeter_map")
    plotting.save(plot_weights(fits, chosen), "size_perimeter_weights")
    plotting.save(plot_scan(scans), "size_perimeter_scan")


if __name__ == "__main__":
    main()
