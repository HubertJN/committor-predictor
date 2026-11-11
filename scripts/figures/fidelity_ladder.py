"""Figures fidelity_ladder and lag_sensitivity: rate error against committor fidelity and lag.

The ladder is the set of coordinates, spanning a range of committor fidelity.
For every condition and coordinate, the fidelity is the residual committor
scatter sqrt(E Var[p_B | q]) from output/tables/fidelity.csv
(scripts/tables/fidelity.py) and the rate error is |ln(J_MSM / J_BF)| at the
selected lag from output/msm/rates.csv (scripts/run_msm.py).

fidelity_ladder: rate error against residual scatter, one point per condition
and coordinate, with the median and interquartile range of each coordinate.
lag_sensitivity: J_MSM / J_BF against the selected lag; the legend gives, per
coordinate, the correlation of ln(lag) with ln|ln(J_MSM / J_BF)|.

Example:
    python scripts/figures/fidelity_ladder.py
"""

import argparse

import matplotlib.pyplot as plt
import numpy as np

from committor import plotting


def collect_points():
    """Rates joined with fidelity: one row per condition and coordinate with a positive rate.

    Returns
    -------
    pandas.DataFrame with tag, regime, coordinate, lag, ratio, log_error,
    rms_residual and omega2.
    """
    fidelity = plotting.load_fidelity()[["tag", "coordinate", "rms_residual", "omega2"]]
    points = plotting.load_rates().merge(fidelity, on=["tag", "coordinate"])
    points = points[np.isfinite(points["ratio"]) & (points["ratio"] > 0)]
    return points.assign(log_error=np.abs(np.log(points["ratio"])))


def lag_correlation(points):
    """Pearson r of ln(lag) with ln|ln ratio|; NaN with fewer than three points."""
    if len(points) < 3:
        return np.nan
    return float(np.corrcoef(np.log(points["lag"]), np.log(points["log_error"] + 1e-9))[0, 1])


def plot_ladder(points, names):
    fig, ax = plt.subplots(figsize=(7.0, 4.8))
    for name in reversed(names):
        subset, style = points[points["coordinate"] == name], plotting.STYLES[name]
        x, y = subset["rms_residual"].to_numpy(), subset["log_error"].to_numpy()
        ax.scatter(x, y, s=42, color=style["color"], marker=style["marker"], alpha=0.75,
                   edgecolor="black", linewidth=0.4, label=f"{style['label']} (n={x.size})")
        mx, my = np.median(x), np.median(y)
        ax.errorbar(mx, my,
                    xerr=[[mx - np.quantile(x, 0.25)], [np.quantile(x, 0.75) - mx]],
                    yerr=[[my - np.quantile(y, 0.25)], [np.quantile(y, 0.75) - my]],
                    color=style["color"], marker=style["marker"], ms=13,
                    markeredgecolor="black", markeredgewidth=1.2, elinewidth=2.0, capsize=4,
                    zorder=5)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel(r"committor residual $\sqrt{E\,\mathrm{Var}[p_B|q]}$")
    ax.set_ylabel(r"rate error $|\ln(J_\mathrm{MSM}/J_\mathrm{BF})|$")
    ax.grid(alpha=0.2, which="both")
    ax.legend(frameon=False, loc="best")
    fig.tight_layout()
    return fig


def plot_lag_sensitivity(points, names):
    fig, ax = plt.subplots(figsize=(7.0, 4.8))
    for name in reversed(names):
        subset, style = points[points["coordinate"] == name], plotting.STYLES[name]
        ax.scatter(subset["lag"], subset["ratio"], s=42, color=style["color"],
                   marker=style["marker"], alpha=0.8, edgecolor="black", linewidth=0.4)
        ax.plot([], [], color=style["color"], marker=style["marker"], lw=0,
                label=f"{style['label']}  (r={lag_correlation(subset):+.2f})")
    ax.axhline(1.0, color="0.3", ls="--", lw=1.3)
    ax.set_xscale("log", base=2)
    ax.set_yscale("log")
    ax.set_xlabel("lag selected by the implied-timescale criterion / MC sweeps")
    ax.set_ylabel(r"$J_\mathrm{MSM}/J_\mathrm{BF}$ at that lag")
    ax.grid(alpha=0.2, which="both")
    ax.legend(frameon=False, loc="best", fontsize=plotting.FONT_SIZE * 0.8,
              title="correlation of log rate error with log lag",
              title_fontsize=plotting.FONT_SIZE * 0.75)
    fig.tight_layout()
    return fig


def print_report(points, names):
    print(f"{'coordinate':>14}{'resid':>9}{'omega2':>9}{'geo J/J_BF':>12}{'|ln r|':>9}{'r(lag)':>9}"
          f"{'n':>4}   lags of |ln r| > ln 1.25")
    for name in names:
        subset = points[points["coordinate"] == name]
        large = sorted(subset["lag"][subset["log_error"] > np.log(1.25)].astype(int))
        print(f"{name:>14}{subset['rms_residual'].median():>9.3f}{subset['omega2'].median():>9.3f}"
              f"{np.exp(np.log(subset['ratio']).mean()):>12.3f}{subset['log_error'].median():>9.3f}"
              f"{lag_correlation(subset):>+9.2f}{len(subset):>4d}   {large}")
    r = np.corrcoef(np.log(points["rms_residual"]), np.log(points["log_error"]))[0, 1]
    print(f"correlation of ln rate error with ln residual over {len(points)} points: r = {r:.3f}")


def main():
    argparse.ArgumentParser(description=__doc__,
                            formatter_class=argparse.RawDescriptionHelpFormatter).parse_args()
    plotting.set_style()
    points = collect_points()
    names = plotting.coordinates_in(points)
    print_report(points, names)
    plotting.save(plot_ladder(points, names), "fidelity_ladder")
    plotting.save(plot_lag_sensitivity(points, names), "lag_sensitivity")


if __name__ == "__main__":
    main()
