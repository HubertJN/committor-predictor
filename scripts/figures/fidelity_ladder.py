"""Figure fidelity_ladder: rate error against committor fidelity.

The ladder is the set of coordinates, spanning a range of committor fidelity.
For every condition and coordinate, the fidelity is the residual committor
scatter sqrt(E Var[p_B | q]) from output/tables/fidelity.csv
(scripts/tables/fidelity.py) and the rate error is |ln(J_MSM / J_BF)| at the
selected lag from output/msm/rates.csv (scripts/run_msm.py).

fidelity_ladder: rate error against residual scatter, one point per condition
and coordinate, with the median and interquartile range of each coordinate. Also prints, per coordinate, the correlation of ln(selected lag)
with ln|ln(J_MSM / J_BF)|.

Example:
    python scripts/figures/fidelity_ladder.py
    python scripts/figures/fidelity_ladder.py --ymin 5e-4 --legend-bottom --height 4.2 --font-size 15 \
        --legend-font-size 10.5   # paper
"""

import argparse

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import FixedLocator, FuncFormatter, NullFormatter

from committor import plotting


def collect_points():
    """Rates joined with fidelity: one row per condition and coordinate with a positive rate.

    Returns
    -------
    pandas.DataFrame with tag, regime, coordinate, lag, ratio, log_error,
    rms_residual and eta2.
    """
    fidelity = plotting.load_fidelity()[["tag", "coordinate", "rms_residual", "eta2"]]
    points = plotting.load_rates().merge(fidelity, on=["tag", "coordinate"])
    points = points[np.isfinite(points["ratio"]) & (points["ratio"] > 0)]
    return points.assign(log_error=np.abs(np.log(points["ratio"])))


def lag_correlation(points):
    """Pearson r of ln(lag) with ln|ln ratio|; NaN with fewer than three points."""
    if len(points) < 3:
        return np.nan
    return float(np.corrcoef(np.log(points["lag"]), np.log(points["log_error"] + 1e-9))[0, 1])


def x_range(points):
    return points["rms_residual"].min(), points["rms_residual"].max()


def plot_ladder(points, names, ymin=None, legend_bottom=False, height=4.8,
                legend_font_size="small"):
    fig, ax = plt.subplots(figsize=(7.0, height))
    for name in reversed(names):
        subset, style = points[points["coordinate"] == name], plotting.STYLES[name]
        x, y = subset["rms_residual"].to_numpy(), subset["log_error"].to_numpy()
        ax.scatter(x, y, s=42, color=style["color"], marker=style["marker"], alpha=0.75,
                   edgecolor="black", linewidth=0.4, label=style["label"])
        mx, my = np.median(x), np.median(y)
        ax.errorbar(mx, my,
                    xerr=[[mx - np.quantile(x, 0.25)], [np.quantile(x, 0.75) - mx]],
                    yerr=[[my - np.quantile(y, 0.25)], [np.quantile(y, 0.75) - my]],
                    color=style["color"], marker=style["marker"], ms=13,
                    markeredgecolor="black", markeredgewidth=1.2, elinewidth=2.0, capsize=4,
                    zorder=5)
    ax.set_xscale("log")
    ax.set_yscale("log")
    # plain residual ticks; the default minor labels (3e-2, 4e-2) run into each other
    ticks = [t for t in (0.01, 0.02, 0.03, 0.05, 0.1, 0.2) if x_range(points)[0] <= t <= x_range(points)[1]]
    ax.xaxis.set_major_locator(FixedLocator(ticks))
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
    ax.xaxis.set_minor_formatter(NullFormatter())
    ax.set_xlabel(r"committor residual $\sigma_\mathrm{res}$")
    ax.set_ylabel(r"rate error $|\ln(J_\mathrm{MSM}/J_\mathrm{BF})|$")
    ax.grid(alpha=0.2, which="both")
    if ymin is not None:  # points below ymin fall outside the axes
        ax.set_ylim(bottom=ymin)
    handles, labels = ax.get_legend_handles_labels()
    order = [labels.index(plotting.STYLES[name]["label"]) for name in names]
    if legend_bottom:  # one row along the bottom inside the axes
        ax.legend([handles[i] for i in order], [labels[i] for i in order], frameon=False,
                  loc="lower center", ncol=len(names), fontsize=legend_font_size, handletextpad=0.1,
                  columnspacing=0.6, borderaxespad=0.3)
    else:
        ax.legend([handles[i] for i in order], [labels[i] for i in order], frameon=False,
                  loc="best")
    fig.tight_layout()
    return fig


def print_report(points, names):
    print(f"{'coordinate':>14}{'resid':>9}{'eta2':>9}{'geo J/J_BF':>12}{'|ln r|':>9}{'r(lag)':>9}"
          f"{'n':>4}   lags of |ln r| > ln 1.25")
    for name in names:
        subset = points[points["coordinate"] == name]
        large = sorted(subset["lag"][subset["log_error"] > np.log(1.25)].astype(int))
        print(f"{name:>14}{subset['rms_residual'].median():>9.3f}{subset['eta2'].median():>9.3f}"
              f"{np.exp(np.log(subset['ratio']).mean()):>12.3f}{subset['log_error'].median():>9.3f}"
              f"{lag_correlation(subset):>+9.2f}{len(subset):>4d}   {large}")
    r = np.corrcoef(np.log(points["rms_residual"]), np.log(points["log_error"]))[0, 1]
    print(f"correlation of ln rate error with ln residual over {len(points)} points: r = {r:.3f}")


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--ymin", type=float, default=None,
                   help="lower limit of the rate-error axis; smaller errors are cut off")
    p.add_argument("--legend-bottom", action="store_true",
                   help="legend in one row along the bottom inside the axes")
    p.add_argument("--height", type=float, default=4.8, help="figure height in inches")
    p.add_argument("--font-size", type=float, default=plotting.FONT_SIZE)
    p.add_argument("--legend-font-size", type=float, default=None,
                   help="default: small, relative to the font size")
    args = p.parse_args()
    plotting.FONT_SIZE = args.font_size
    plotting.set_style()
    points = collect_points()
    names = plotting.coordinates_in(points)
    print_report(points, names)
    plotting.save(plot_ladder(points, names, args.ymin, args.legend_bottom,
                              args.height, args.legend_font_size or "small"), "fidelity_ladder")


if __name__ == "__main__":
    main()
