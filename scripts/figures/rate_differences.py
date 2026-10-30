"""Supplementary figure rate_differences: |J_MSM / J_brute - 1| against beta, one panel per regime.

Rates and intervals are those of the nucleation figure (see nucleation.py):
MSM rates recomputed from the stored count matrices at the published lags,
brute-force rates refitted from the GASP nucleation files. The error bar is
linear propagation of the MSM half-width max(rate - low, high - rate) and the
brute-force standard error, taken as independent.

Regimes are those of config/conditions.csv, as in the nucleation figure.
(0.511, 0.028) is left out by default, as in the paper, so beta = 0.511 has no
slow point. The published figure instead ranked the regimes among the
remaining conditions, which put (0.511, 0.040) in slow. --exclude changes the
omitted conditions (--exclude with no tags keeps all 21).

Example:
    python scripts/figures/rate_differences.py
    python scripts/figures/rate_differences.py --exclude --fk
"""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from nucleation import (
    COUNTS_DIR,
    CV_STYLES,
    FONT_SIZE,
    N_BOOTSTRAP,
    REGIMES,
    collect_rates,
    print_rates,
    regimes,
)

from committor import paths

EXCLUDE = ["0.511_0.028"]
COLORS = {"cnn": "#1F77B4", "lgcs": "#2CA02C", "fk": "#FF7F0E"}


def relative_differences(rows, cv):
    """|rate / brute - 1| and its propagated error for every condition with a `cv` rate.

    Returns
    -------
    list of dict with tag, beta, diff, err
    """
    brute = {r["tag"]: r for r in rows if r["cv"] == "brute"}
    out = []
    for r in rows:
        if r["cv"] != cv:
            continue
        b = brute[r["tag"]]
        rate_err = max(abs(r["rate"] - r["low"]), abs(r["high"] - r["rate"]))
        err = np.hypot(rate_err / b["rate"], r["rate"] * b["se"] / b["rate"] ** 2)
        out.append(dict(tag=r["tag"], beta=r["beta"], diff=abs(r["rate"] / b["rate"] - 1.0),
                        err=float(err)))
    return out


def plot(rows, cvs, figsize=(12.0, 4.0)):
    regime = regimes([r for r in rows if r["cv"] == "brute"])
    fig, axes = plt.subplots(1, len(REGIMES), figsize=figsize)
    for ax, name in zip(axes, REGIMES):
        for cv in cvs:
            points = sorted((d for d in relative_differences(rows, cv) if regime[d["tag"]] == name),
                            key=lambda d: d["beta"])
            ax.errorbar([d["beta"] for d in points], [d["diff"] for d in points],
                        yerr=[d["err"] for d in points], linestyle="None", markersize=6.8,
                        marker=CV_STYLES[cv]["marker"], color=COLORS[cv], elinewidth=1.1,
                        capsize=2, capthick=1.0, label=CV_STYLES[cv]["label"], zorder=3)
        ax.set_title(name.capitalize())
        ax.set_xlabel(r"$\beta$")
        ax.grid(True, which="both", alpha=0.2)
        ax.margins(x=0.08, y=0.2)
    axes[0].set_ylabel("Absolute Relative Difference")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=len(cvs), bbox_to_anchor=(0.5, 0.05),
               fontsize=FONT_SIZE * 0.9)
    fig.tight_layout()
    return fig


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--exclude", nargs="*", default=EXCLUDE, metavar="TAG",
                   help="conditions to leave out (default: %(default)s)")
    p.add_argument("--fk", action="store_true", help="also plot the FK MSM rates")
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
    rows = [r for r in collect_rates(cvs, args.counts_dir, args.n_bootstrap, args.processes,
                                     args.source)
            if r["tag"] not in args.exclude]
    print_rates(rows)
    fig = plot(rows, cvs)
    suffix = ("_fk" if args.fk else "") + ("_new" if args.source == "new" else "")
    out = args.out_dir / f"rate_differences{suffix}.svg"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    print(out)


if __name__ == "__main__":
    main()
