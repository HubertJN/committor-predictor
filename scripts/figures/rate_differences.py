"""Figure rate_differences: |J_MSM - J_BF| / J_BF against beta, one panel per regime.

Reads output/msm/rates.csv (scripts/run_msm.py): the MSM rate of each
coordinate at its selected lag and the brute-force rate. The error bars are
the 95% half-widths of the two rates, combined in quadrature as relative
errors and scaled by J_MSM / J_BF. The markers of a condition are spread
sideways so that they do not hide each other.

Example:
    python scripts/figures/rate_differences.py
    python scripts/figures/rate_differences.py --coordinates cnn lgcs fk   # the thesis figure
"""

import argparse

import matplotlib.pyplot as plt
import numpy as np

from committor import plotting

REGIMES = ("fast", "intermediate", "slow")
DODGE = 0.0012  # beta offset between neighbouring coordinates


def plot(rates, names):
    fig, axes = plt.subplots(len(REGIMES), 1, figsize=(6.4, 3.2 * len(REGIMES)))
    offsets = {name: (i - (len(names) - 1) / 2) * DODGE for i, name in enumerate(names)}
    for ax, regime in zip(axes, REGIMES):
        subset = rates[rates["regime"] == regime]
        for name in names:
            r = subset[subset["coordinate"] == name].sort_values("beta")
            ratio = r["rate"] / r["rate_bf"]
            rel_msm = (r["rate_high"] - r["rate_low"]) / 2 / r["rate"]
            rel_bf = (r["rate_bf_high"] - r["rate_bf_low"]) / 2 / r["rate_bf"]
            style = plotting.STYLES[name]
            ax.errorbar(r["beta"] + offsets[name], np.abs(ratio - 1),
                        yerr=ratio * np.sqrt(rel_msm ** 2 + rel_bf ** 2), fmt=style["marker"],
                        color=style["color"], ms=5, capsize=2, label=style["label"])
        ax.axhline(0.0, color="0.5", lw=0.8)
        ax.set_title(regime.capitalize())
        ax.set_xlabel(r"$\beta$")
        ax.set_ylabel("Absolute Relative Difference")
        ax.grid(alpha=0.3)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=len(names), frameon=True)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    return fig


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--coordinates", nargs="+", default=None, choices=list(plotting.STYLES),
                   help="default: every coordinate in rates.csv")
    args = p.parse_args()
    plotting.set_style()
    rates = plotting.load_rates()
    names = args.coordinates or plotting.coordinates_in(rates)
    plotting.save(plot(rates[rates["coordinate"].isin(names)], names), "rate_differences")


if __name__ == "__main__":
    main()
