"""What the figure and table scripts share: styles, and readers of the pipeline's results."""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from committor import conditions, paths

FONT_SIZE = 13
# coordinates from the highest committor fidelity to the lowest
STYLES = {
    "cnn": {"label": r"$p_B$-NN", "marker": "o", "color": "#1F77B4"},
    "lgcs": {"label": "LGCS", "marker": "s", "color": "#2CA02C"},
    "fk": {"label": "FK", "marker": "^", "color": "#9467BD"},
    "magnetisation": {"label": "Magnetisation", "marker": "D", "color": "#FF7F0E"},
    "neg_energy": {"label": "Energy", "marker": "v", "color": "#7F7F7F"},
}
REGIME_COLORS = {"fast": "#D62728", "intermediate": "#2CA02C", "slow": "#1F77B4"}
# computed and kept in the tables, but left out of the figures: the energy's committor
# fidelity is near zero and its MSM bounds and rates are not meaningful
NOT_PLOTTED = ("neg_energy",)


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


def coordinates_in(table, plotted=True):
    """The coordinates present in `table`, in the order of STYLES.

    With plotted (the default, for figures) the coordinates in NOT_PLOTTED are left out;
    tables pass plotted=False to list every coordinate.
    """
    present = set(table["coordinate"])
    return [name for name in STYLES
            if name in present and not (plotted and name in NOT_PLOTTED)]


def save(fig, name):
    """Write fig to output/figures/{name}.svg, close it and print the path."""
    out = paths.figure_dir() / f"{name}.svg"
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    print(out)
