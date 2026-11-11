"""Figure its_diagnostic: implied timescales against lag at one condition.

One panel per coordinate with the three slowest implied timescales of its
lumped MSM at every stored lag (output/msm/msm_{tag}_{name}.npz, from
scripts/run_msm.py). The circled point is the selected lag.

Example:
    python scripts/figures/its_diagnostic.py
    python scripts/figures/its_diagnostic.py --condition 0.511,0.058 --coordinates cnn lgcs
"""

import argparse

import matplotlib.pyplot as plt
import numpy as np

from committor import conditions, plotting


def plot_panel(ax, result, title):
    lags, its = result["lags"], result["timescales"]
    for i in range(its.shape[1]):
        ax.plot(lags, its[:, i], marker="o", ms=4, lw=1.4, label=rf"$t_{i + 1}$")
    lag = int(result["selected_lag"])
    ax.axvline(lag, color="0.55", lw=1.0, ls="--", zorder=1)
    ax.scatter([lag], [its[list(lags).index(lag), 0]], s=150, facecolors="none",
               edgecolors="black", linewidths=1.6, zorder=5)
    ax.set_title(title)
    ax.set_xscale("log", base=2)
    ax.set_yscale("log")
    ax.set_xlabel(r"Lag time, $\tau$")
    ax.grid(True, which="both", alpha=0.25)


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--condition", default="0.550,0.070", help="beta,h")
    p.add_argument("--coordinates", nargs="+", default=None, choices=list(plotting.STYLES),
                   help="default: every coordinate in rates.csv")
    args = p.parse_args()
    plotting.set_style()
    tag = conditions.tag(*(float(v) for v in args.condition.split(",")))
    rates = plotting.load_rates()
    names = args.coordinates or plotting.coordinates_in(rates[rates["tag"] == tag])

    fig, axes = plt.subplots(1, len(names), figsize=(3.8 * len(names), 4.0), sharey=True)
    axes = np.atleast_1d(axes)
    for ax, name in zip(axes, names):
        result = plotting.load_msm(tag, name)
        print(f"{name}: selected lag {int(result['selected_lag'])}")
        plot_panel(ax, result, plotting.STYLES[name]["label"])
    axes[0].set_ylabel("Implied timescale")
    axes[0].legend(frameon=False, fontsize="small", loc="lower right")
    fig.tight_layout()
    plotting.save(fig, "its_diagnostic")


if __name__ == "__main__":
    main()
