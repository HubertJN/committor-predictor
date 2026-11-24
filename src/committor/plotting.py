"""What the figure and table scripts share: styles, and readers of the pipeline's results."""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from committor import conditions, paths

FONT_SIZE = 13
# coordinates from the highest committor fidelity to the lowest
STYLES = {
    "cnn": {"label": r"$p_B$-NN", "marker": "o", "color": "#1F77B4"},
    "size_perimeter": {"label": "Size + perimeter", "marker": "P", "color": "#8C564B"},
    "lgcs": {"label": "LGCS", "marker": "s", "color": "#2CA02C"},
    "fk": {"label": "FK", "marker": "^", "color": "#9467BD"},
    "magnetisation": {"label": "Magnetisation", "marker": "D", "color": "#FF7F0E"},
}
REGIME_COLORS = {"fast": "#D62728", "intermediate": "#2CA02C", "slow": "#1F77B4"}


def set_style():
    plt.rcParams.update({
        "font.size": FONT_SIZE, "font.family": "serif", "axes.titlesize": FONT_SIZE,
        "axes.labelsize": FONT_SIZE, "xtick.labelsize": FONT_SIZE * 0.85,
        "ytick.labelsize": FONT_SIZE * 0.85, "legend.fontsize": FONT_SIZE * 0.8,
        "svg.fonttype": "none",
    })


def _with_tag(table):
    table["tag"] = [conditions.tag(b, h) for b, h in zip(table["beta"], table["h"])]
    return table


def load_rates():
    """output/msm/rates.csv (scripts/run_msm.py), with a tag column."""
    return _with_tag(pd.read_csv(paths.rates_file()))


def load_fidelity():
    """output/tables/fidelity.csv (scripts/tables/fidelity.py), with a tag column."""
    return _with_tag(pd.read_csv(paths.fidelity_file()))


def load_msm(tag, name):
    """The per-lag MSM analysis of one condition and coordinate (committor.analysis.run)."""
    with np.load(paths.msm_file(tag, name)) as d:
        return {key: d[key] for key in d.files}


def coordinates_in(table):
    """The coordinates present in `table`, in the order of STYLES."""
    return [name for name in STYLES if name in set(table["coordinate"])]


def centred_grid(n, columns, panel=(3.8, 3.6)):
    """Figure with n panels, `columns` per row, the last row centred.

    Each panel spans two cells of a grid twice as wide, so a short last row can
    shift by half a panel.

    Returns
    -------
    fig, numpy array of the n axes in reading order
    """
    rows = -(-n // columns)
    fig = plt.figure(figsize=(panel[0] * columns, panel[1] * rows))
    spec = fig.add_gridspec(rows, 2 * columns)
    axes = []
    for i in range(n):
        row, col = divmod(i, columns)
        shift = columns - min(columns, n - row * columns)  # empty half-cells on each side
        axes.append(fig.add_subplot(spec[row, shift + 2 * col: shift + 2 * col + 2]))
    return fig, np.array(axes)


def save(fig, name):
    """Write fig to output/figures/{name}.svg, close it and print the path."""
    out = paths.figure_dir() / f"{name}.svg"
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    print(out)
