"""Figure nucleation: MSM and brute-force nucleation rates against beta for every condition.

MSM rates are recomputed with committor.msm from the stored count matrices
(C_matrices_{tag}_{rc}.npz) at the lag the published figure used
(config/published_lags.csv). Their 95% intervals are the multinomial bootstrap
of committor.msm.analyse with seed 0, run over the lags up to the published one
in increasing order, which reproduces the stored msm_analysis_*.npz intervals.
Brute-force rates are refitted from the GASP nucleation files with
committor.brute_force.

Points are coloured by beta; the dotted boxes group the conditions by regime
(A fast, B intermediate, C slow: the regime column of config/conditions.csv)
and the solid box marks a highlighted condition. The published figure has no FK
points; --fk adds them as triangles. --source new plots instead the rates of
the regenerated trajectories (results/msm, written by scripts/run_msm.py).

Example:
    python scripts/figures/nucleation.py
    python scripts/figures/nucleation.py --fk
    python scripts/figures/nucleation.py --fk --source new
"""

import argparse
import colorsys
import csv
import os
import warnings
from multiprocessing import Pool
from pathlib import Path

import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import FancyBboxPatch
from matplotlib.transforms import Bbox

from committor import brute_force, conditions, msm, paths

FONT_SIZE = 16
COUNTS_DIR = paths.GASP_DATA.parent / "committor-predictor" / "data"
PUBLISHED_LAGS = paths.REPO / "config" / "published_lags.csv"
RNG_SEED = 0
N_BOOTSTRAP = 1000
# cv -> (rc in the count-matrix file name, column in published_lags.csv)
CV_FILES = {"cnn": ("cnn", "cnn"), "lgcs": ("lcs", "lgcs"), "fk": ("fk", "fk")}
CV_STYLES = {
    "cnn": {"label": r"$p_B$-NN", "marker": "o", "lightness": 0.8},
    "lgcs": {"label": "LGCS", "marker": "s", "lightness": 1.2},
    "fk": {"label": "FK", "marker": "^", "lightness": 1.0},
}
REGIMES = conditions.REGIMES
REGIME_BOXES = {"fast": ("A", "tab:red"), "intermediate": ("B", "tab:green"),
                "slow": ("C", "tab:blue")}
HIGHLIGHT = "0.511_0.028"


# ---------------------------------------------------------------- rates

def published_lags(path=PUBLISHED_LAGS):
    """Return {tag: {cv: lag}} from config/published_lags.csv."""
    with open(path) as f:
        return {
            conditions.tag(float(r["beta"]), float(r["h"])):
                {cv: int(r[col]) for cv, (_, col) in CV_FILES.items()}
            for r in csv.DictReader(f)
        }


def read_counts(tag, cv, counts_dir=COUNTS_DIR):
    """Count matrices {lag: C} stored as C_matrices_{tag}_{rc}.npz."""
    with np.load(Path(counts_dir) / f"C_matrices_{tag}_{CV_FILES[cv][0]}.npz") as d:
        return {int(k[3:]): d[k] for k in d.files if k.startswith("C_m")}


def msm_rate(tag, cv, lag, L, counts_dir=COUNTS_DIR, n_bootstrap=N_BOOTSTRAP):
    """MSM rate per site and its bootstrap interval at `lag`.

    The bootstrap runs over every stored lag up to `lag`, in increasing order,
    with one generator seeded RNG_SEED, as the published analysis did.

    Returns
    -------
    rate, low, high : float
    """
    counts = {m: C for m, C in read_counts(tag, cv, counts_dir).items() if m <= lag}
    result = msm.analyse(counts, L, np.random.default_rng(RNG_SEED), n_bootstrap)
    i = list(result["lags"]).index(lag)
    return float(result["rate"][i]), float(result["rate_low"][i]), float(result["rate_high"][i])


def _msm_row(job):
    condition, cv, lag, L, counts_dir, n_bootstrap = job
    with warnings.catch_warnings():
        # singular or degenerate bootstrap samples; their non-finite rates are dropped
        warnings.simplefilter("ignore")
        rate, low, high = msm_rate(condition.tag, cv, lag, L, counts_dir, n_bootstrap)
    return dict(beta=condition.beta, h=condition.h, tag=condition.tag, cv=cv, lag=lag,
                rate=rate, low=low, high=high)


def brute_force_rate(condition):
    """Brute-force rate per site, its standard error and 95% interval."""
    d = brute_force.read(paths.nucleation_file(condition.tag))
    fit = brute_force.rate_from_fraction(d["frac"], d["n"], d["L"], d["sample_interval"])
    return dict(beta=condition.beta, h=condition.h, tag=condition.tag, cv="brute", lag=0,
                rate=fit["rate"], low=fit["rate_low"], high=fit["rate_high"], se=fit["rate_se"],
                L=d["L"])


def new_rate(condition, cv):
    """MSM rate at the selected lag from results/msm (scripts/run_msm.py on the new data)."""
    with np.load(paths.msm_file(condition.tag, cv), allow_pickle=True) as r:
        lag = int(r["selected_lag"])
        i = list(r["lags"]).index(lag)
        return dict(beta=condition.beta, h=condition.h, tag=condition.tag, cv=cv, lag=lag,
                    rate=float(r["rate"][i]), low=float(r["rate_low"][i]),
                    high=float(r["rate_high"][i]))


def collect_rates(cvs, counts_dir=COUNTS_DIR, n_bootstrap=N_BOOTSTRAP, processes=None,
                  source="published"):
    """Brute-force and MSM rates of every condition.

    source is "published" (stored count matrices at the published lags) or
    "new" (the selected-lag results of scripts/run_msm.py in results/msm).

    Returns
    -------
    list of dict with beta, h, tag, cv ('brute' or a CV name), lag, rate, low,
    high (and se for brute force), ordered by condition then CV.
    """
    brute = [brute_force_rate(c) for c in conditions.load_conditions()]
    if source == "new":
        return brute + [new_rate(c, cv) for c in conditions.load_conditions() for cv in cvs]
    lags = published_lags()
    jobs = [(c, cv, lags[c.tag][cv], int(b["L"]), counts_dir, n_bootstrap)
            for c, b in zip(conditions.load_conditions(), brute) for cv in cvs]
    with Pool(processes or min(6, os.cpu_count())) as pool:
        rows = pool.map(_msm_row, jobs)
    return brute + rows


def regimes(rows):
    """{tag: regime} of the conditions in rows, from config/conditions.csv."""
    table = {c.tag: c.regime for c in conditions.load_conditions()}
    return {r["tag"]: table[r["tag"]] for r in rows}


def print_rates(rows):
    for r in rows:
        print(f"{r['tag']}  {r['cv']:5s}  lag {r['lag']:5d}  "
              f"{r['rate']:.6e}  [{r['low']:.6e}, {r['high']:.6e}]")


# ---------------------------------------------------------------- plot

def adjust_lightness(color, factor):
    h, lightness, s = colorsys.rgb_to_hls(*mcolors.to_rgb(color))
    return colorsys.hls_to_rgb(h, min(1.0, max(0.0, lightness * factor)), s)


def errorbar(ax, r, **kwargs):
    yerr = [[max(0.0, r["rate"] - r["low"])], [max(0.0, r["high"] - r["rate"])]]
    ax.errorbar([r["beta"]], [r["rate"]], yerr=yerr, linestyle="None", capsize=2, capthick=1.0,
                **kwargs)


def label_points(ax, points):
    """Write h next to each brute-force point, trying offsets until a label fits
    inside the axes without overlapping an earlier one. Points are labelled in
    the order given (the published figure used increasing h, then beta).

    Returns
    -------
    list of matplotlib.text.Annotation, one per point
    """
    renderer = ax.figure.canvas.get_renderer()
    axes_box = ax.get_window_extent(renderer)
    (x0, x1), (y0, y1) = ax.get_xlim(), np.log10(ax.get_ylim())
    placed, labels = [], []
    for x, y, text, color in points:
        fx, fy = (x - x0) / (x1 - x0), (np.log10(y) - y0) / (y1 - y0)
        dx = -6 if fx > 0.82 else 6
        dy = -10 if fy > 0.82 else 6
        offsets = [(dx, dy), (dx, -dy), (-dx, dy), (-dx, -dy), (1.7 * dx, dy), (1.7 * dx, -dy),
                   (-1.7 * dx, dy), (-1.7 * dx, -dy), (dx, 1.7 * dy), (dx, -1.7 * dy)]
        for (ox, oy), size in [(o, 0.75) for o in offsets] + [(offsets[0], 0.85)]:
            label = ax.annotate(text, (x, y), xytext=(ox, oy), textcoords="offset points",
                                ha="right" if ox < 0 else "left", va="top" if oy < 0 else "bottom",
                                color=color, fontsize=FONT_SIZE * size, alpha=0.9)
            box = label.get_window_extent(renderer).expanded(1.08, 1.15)
            inside = (box.x0 >= axes_box.x0 and box.x1 <= axes_box.x1
                      and box.y0 >= axes_box.y0 and box.y1 <= axes_box.y1)
            if size == 0.85 or (inside and not any(box.overlaps(b) for b in placed)):
                break  # the last, larger-font candidate is the fallback
            label.remove()
        placed.append(box)
        labels.append(label)
    return labels


def draw_box(ax, display_box, pad, **kwargs):
    """Rounded box around a display-space Bbox, padded by `pad` (axes fractions)."""
    (x0, y0), (x1, y1) = ax.transAxes.inverted().transform(display_box.get_points())
    box = FancyBboxPatch((x0 - pad[0], y0 - pad[1]), x1 - x0 + 2 * pad[0], y1 - y0 + 2 * pad[1],
                         boxstyle="round,pad=0,rounding_size=0.015", transform=ax.transAxes,
                         fill=False, clip_on=False, **kwargs)
    ax.add_patch(box)
    return box


def data_box(ax, xs, ys):
    """Display-space Bbox spanning the data points (xs, ys)."""
    return Bbox(ax.transData.transform([(min(xs), min(ys)), (max(xs), max(ys))]))


def plot(rows, cvs, figsize=(12.0, 4.25), boxes=True, highlight=HIGHLIGHT):
    """Rates against beta, one colour per beta.

    Parameters
    ----------
    rows : list of dict
        From collect_rates.
    cvs : list of str
        MSM CVs to show.
    boxes : bool
        Draw the regime boxes A, B, C and the box around `highlight`.
    highlight : str or None
        Tag of the condition to box.
    """
    brute = [r for r in rows if r["cv"] == "brute"]
    shown = [r for r in rows if r["cv"] == "brute" or r["cv"] in cvs]
    betas = sorted({r["beta"] for r in brute})
    colors = {b: plt.get_cmap("tab10")(i % 10) for i, b in enumerate(betas)}

    fig, ax = plt.subplots(figsize=figsize)
    for r in shown:
        c = colors[r["beta"]]
        if r["cv"] == "brute":
            errorbar(ax, r, marker="x", markersize=16, color=c, ecolor=c, elinewidth=0.9,
                     alpha=0.45, zorder=2)
        else:
            style = CV_STYLES[r["cv"]]
            c = adjust_lightness(c, style["lightness"])
            errorbar(ax, r, marker=style["marker"], markersize=7, color=c, ecolor=c,
                     elinewidth=1.2, zorder=3)

    ax.set_yscale("log")
    ax.set_xlabel(r"$\beta$")
    ax.set_ylabel(r"$\mathcal{J}$ MCSS$^{-1}$")
    ax.grid(True, which="both", alpha=0.2)
    ax.margins(x=0.08, y=0.18)
    ax.set_xlim(ax.get_xlim())
    ax.set_ylim(ax.get_ylim())

    handles = [Line2D([0], [0], color="black", marker=CV_STYLES[cv]["marker"], linestyle="None",
                      markersize=7, label=CV_STYLES[cv]["label"]) for cv in cvs]
    handles.append(Line2D([0], [0], color="black", marker="x", linestyle="None", markersize=8,
                          label="Brute force"))
    ax.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, -0.25),
              ncol=len(handles), fontsize=FONT_SIZE * 0.9)
    fig.tight_layout()
    fig.canvas.draw()

    order = sorted(brute, key=lambda r: (r["h"], r["beta"]))
    labels = label_points(ax, [(r["beta"], r["rate"], f"h={r['h']:.3f}", colors[r["beta"]])
                               for r in order])
    if not boxes:
        return fig

    # boxes span the published series only, so FK outliers do not stretch them
    boxed = [r for r in shown if r["cv"] in ("brute", "cnn", "lgcs")]
    regime = regimes(brute)
    for name in REGIMES:
        members = [r for r in boxed if regime[r["tag"]] == name]
        letter, color = REGIME_BOXES[name]
        box = data_box(ax, [b + d for b in betas for d in (-0.0025, 0.0025)],
                       [r["rate"] for r in members])
        draw_box(ax, box, pad=(0.0, 0.06), edgecolor=color, linestyle=":", linewidth=1.5)
        y_mid = ax.transAxes.inverted().transform(box.get_points()).mean(axis=0)[1]
        ax.text(1.01, y_mid, letter, transform=ax.transAxes, color=color, ha="left",
                va="center", fontsize=FONT_SIZE)
    if highlight:
        members = [r for r in boxed if r["tag"] == highlight]
        label = labels[next(i for i, r in enumerate(order) if r["tag"] == highlight)]
        box = Bbox.union([data_box(ax, [r["beta"] for r in members], [r["rate"] for r in members]),
                          label.get_window_extent(fig.canvas.get_renderer())])
        draw_box(ax, box, pad=(0.008, 0.035), edgecolor="black", linewidth=1.5)
    return fig


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--fk", action="store_true", help="also plot the FK MSM rates")
    p.add_argument("--no-boxes", action="store_true", help="omit the regime and highlight boxes")
    p.add_argument("--source", choices=("published", "new"), default="published",
                   help="published: stored count matrices; new: results/msm from run_msm.py")
    p.add_argument("--counts-dir", type=Path, default=COUNTS_DIR)
    p.add_argument("--n-bootstrap", type=int, default=N_BOOTSTRAP)
    p.add_argument("--processes", type=int, default=None)
    p.add_argument("--out-dir", type=Path, default=paths.figure_dir())
    args = p.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.size": FONT_SIZE, "xtick.labelsize": FONT_SIZE * 0.9,
                         "ytick.labelsize": FONT_SIZE * 0.9, "svg.fonttype": "none"})

    cvs = ["cnn", "lgcs"] + (["fk"] if args.fk else [])
    rows = collect_rates(cvs, args.counts_dir, args.n_bootstrap, args.processes, args.source)
    print_rates(rows)
    fig = plot(rows, cvs, boxes=not args.no_boxes)
    suffix = ("_fk" if args.fk else "") + ("_new" if args.source == "new" else "")
    out = args.out_dir / f"nucleation{suffix}.svg"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    print(out)


if __name__ == "__main__":
    main()
