"""Figure nucleation: MSM nucleation rates of every coordinate against brute force.

Reads output/msm/rates.csv (scripts/run_msm.py). Each condition has a cross for
the brute-force rate and one marker per coordinate for its MSM rate at the
selected lag, with 95% intervals; colours follow beta, and the markers of a
condition are spread sideways so that they do not hide each other.

Example:
    python scripts/figures/nucleation.py
    python scripts/figures/nucleation.py --coordinates cnn lgcs fk --height 7 --font-size 20   # thesis
    python scripts/figures/nucleation.py --height 4.8 --font-size 16 --legend-font-size 14   # paper
"""

import argparse

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

from committor import plotting

DODGE = 0.0012  # beta offset between neighbouring coordinates


def errorbar(ax, x, rate, low, high, **kwargs):
    yerr = [[max(0.0, rate - low)], [max(0.0, high - rate)]]
    ax.errorbar([x], [rate], yerr=yerr, linestyle="None", capsize=2, capthick=1.0, **kwargs)


def data_boxes(ax, renderer):
    """Display boxes of every marker and error bar drawn on the axes."""
    boxes = [line.get_window_extent(renderer) for line in ax.lines]
    for collection in ax.collections:  # error bars
        for path in collection.get_paths():
            boxes.append(path.get_extents(collection.get_transform()))
    return [b for b in boxes if b.width > 0 or b.height > 0]


def label_points(ax, points):
    """Write a label next to each point, trying offsets until one fits inside the axes
    without overlapping an earlier label or any marker or error bar; where none fits,
    the offset with the fewest overlaps is kept.

    Parameters
    ----------
    points : list of (x, y, text, colour)
    """
    renderer = ax.figure.canvas.get_renderer()
    axes_box = ax.get_window_extent(renderer)
    obstacles = data_boxes(ax, renderer)
    (x0, x1), (y0, y1) = ax.get_xlim(), np.log10(ax.get_ylim())
    placed = []
    for x, y, text, color in points:
        fx, fy = (x - x0) / (x1 - x0), (np.log10(y) - y0) / (y1 - y0)
        scale = plotting.FONT_SIZE / 13  # offsets grow with the label font
        dx = (-24 if fx > 0.82 else 24) * scale
        dy = (-11 if fy > 0.82 else 11) * scale
        # above or below first, clear of the markers spread to either side of the cross
        offsets = [(0, dy), (0, -dy), (dx, dy), (dx, -dy), (-dx, dy), (-dx, -dy)]
        offsets += [(ox, k * oy) for k in (1.8, 2.6) for ox, oy in offsets[:6]]
        best = None
        for ox, oy in offsets:
            label = ax.annotate(text, (x, y), xytext=(ox, oy), textcoords="offset points",
                                ha="center" if ox == 0 else "right" if ox < 0 else "left",
                                va="top" if oy < 0 else "bottom",
                                color=color, fontsize=plotting.FONT_SIZE * 0.75, alpha=0.9)
            box = label.get_window_extent(renderer).expanded(1.08, 1.15)
            inside = (box.x0 >= axes_box.x0 and box.x1 <= axes_box.x1
                      and box.y0 >= axes_box.y0 and box.y1 <= axes_box.y1)
            clashes = sum(box.overlaps(b) for b in placed + obstacles) + (0 if inside else 100)
            if best is None or clashes < best[0]:
                if best is not None:
                    best[1].remove()
                best = (clashes, label, box)
            else:
                label.remove()
            if clashes == 0:
                break
        placed.append(best[2])


def plot(rates, names, figsize=(12.0, 4.6), legend_columns=None, legend_font_size=None):
    """Rates against beta.

    Parameters
    ----------
    rates : pandas.DataFrame
        From plotting.load_rates.
    names : list of str
        Coordinates to show.
    legend_columns : int, optional
        Columns of the legend below the axes; default one row.
    legend_font_size : float, optional
        Default 0.9 of the font size.
    """
    betas = sorted(rates["beta"].unique())
    colors = {b: plt.get_cmap("tab10")(i % 10) for i, b in enumerate(betas)}
    offsets = {name: (i - (len(names) - 1) / 2) * DODGE for i, name in enumerate(names)}
    brute = rates.drop_duplicates("tag")

    fig, ax = plt.subplots(figsize=figsize)
    for r in brute.itertuples():
        errorbar(ax, r.beta, r.rate_bf, r.rate_bf_low, r.rate_bf_high, marker="x", markersize=16,
                 color=colors[r.beta], ecolor=colors[r.beta], elinewidth=0.9, alpha=0.45, zorder=2)
    for r in rates[rates["coordinate"].isin(names)].itertuples():
        if not (np.isfinite(r.rate) and r.rate > 0):
            continue
        style = plotting.STYLES[r.coordinate]
        errorbar(ax, r.beta + offsets[r.coordinate], r.rate, r.rate_low, r.rate_high,
                 marker=style["marker"], markersize=5.5, color=colors[r.beta],
                 markeredgecolor="black", markeredgewidth=0.4, ecolor=colors[r.beta],
                 elinewidth=1.0, zorder=3)

    ax.set_yscale("log")
    ax.set_xlabel(r"$\beta$")
    ax.set_ylabel(r"$\mathcal{J}$ MCSS$^{-1}$")
    ax.grid(True, which="both", alpha=0.2)
    ax.margins(x=0.08, y=0.18)
    ax.set_xlim(ax.get_xlim())
    ax.set_ylim(ax.get_ylim())

    handles = [Line2D([0], [0], color="black", marker=plotting.STYLES[name]["marker"],
                      linestyle="None", markersize=6, label=plotting.STYLES[name]["label"])
               for name in names]
    handles.append(Line2D([0], [0], color="black", marker="x", linestyle="None", markersize=8,
                          label="Brute force"))
    ax.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, -0.2),
              ncol=legend_columns or len(handles), fontsize=legend_font_size or plotting.FONT_SIZE * 0.9)
    fig.tight_layout()
    fig.canvas.draw()
    label_points(ax, [(r.beta, r.rate_bf, f"h={r.h:.3f}", colors[r.beta])
                      for r in brute.sort_values(["h", "beta"]).itertuples()])
    return fig


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--coordinates", nargs="+", default=None, choices=list(plotting.STYLES),
                   help="default: every coordinate in rates.csv")
    p.add_argument("--height", type=float, default=4.6, help="figure height in inches")
    p.add_argument("--font-size", type=float, default=plotting.FONT_SIZE)
    p.add_argument("--legend-columns", type=int, default=None, help="default: one row")
    p.add_argument("--legend-font-size", type=float, default=None,
                   help="default: 0.9 of the font size")
    args = p.parse_args()
    plotting.FONT_SIZE = args.font_size
    plotting.set_style()
    rates = plotting.load_rates()
    plotting.save(plot(rates, args.coordinates or plotting.coordinates_in(rates),
                       figsize=(12.0, args.height),
                       legend_columns=args.legend_columns,
                       legend_font_size=args.legend_font_size), "nucleation")


if __name__ == "__main__":
    main()
