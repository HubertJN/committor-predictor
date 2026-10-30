"""Figures fidelity_ladder and lag_sensitivity: rate error against committor fidelity and lag.

Referee B asked for a ladder of coordinates spanning a range of committor
fidelity, plotted against the resulting rate error. The rungs are FK, LGCS and
the learned committor. Fidelity is the residual committor scatter
sqrt(E Var[p_B | q]) (column rms_resid_{cv}) from the conditional-committor
fidelity summary CSV (--fidelity-csv; by default the September draft, written
by legacy/revision_conditional_committor.py; the CSV may name LGCS lgcs or lcs).
The rate error is |ln(J_MSM / J_BF)| at the lag of the rate table (see
scripts/tables/rate_table.py; --source published or new), computed here without
the bootstrap.

fidelity_ladder: rate error against residual scatter, one point per condition
and CV, with the median and interquartile range of each CV.
lag_sensitivity: J_MSM / J_BF against the selected lag; the legend gives, per
CV, the correlation of ln(lag) with ln|ln(J_MSM / J_BF)|.

Conditions in --exclude (default 0.511_0.028) are left out.

Example:
    python scripts/figures/fidelity_ladder.py
    python scripts/figures/fidelity_ladder.py --source new
"""

import argparse
import csv
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from lagtime import set_style
from nucleation import COUNTS_DIR, CV_STYLES

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tables"))
from rate_table import collect  # noqa: E402

from committor import conditions, paths  # noqa: E402

FONT_SIZE = 13
FIDELITY_CSV = (paths.GASP_DATA.parent / "committor-predictor" / "figures"
                / "revision_fidelity_summary.csv")
EXCLUDE = ["0.511_0.028"]
CVS = ("fk", "lgcs", "cnn")  # plotting order
COLORS = {"cnn": "#1F77B4", "lgcs": "#2CA02C", "fk": "#9467BD"}
LEGACY_NAMES = {"lgcs": "lcs"}


def read_fidelity(path):
    """{tag: row} from the fidelity summary CSV."""
    with open(path) as f:
        return {conditions.tag(float(r["beta"]), float(r["h"])): r for r in csv.DictReader(f)}


def fidelity_value(row, name, cv):
    """row[f"{name}_{cv}"], falling back to the legacy CV name (lcs for lgcs)."""
    key = f"{name}_{cv}"
    return float(row[key] if key in row else row[f"{name}_{LEGACY_NAMES.get(cv, cv)}"])


def collect_points(records, fidelity, exclude):
    """One point per condition and CV with a positive finite rate ratio.

    Returns
    -------
    list of dict with tag, regime, cv, ratio, log_error, residual, omega2, lag
    """
    points = []
    for rec in records:
        if rec["tag"] in exclude or rec["tag"] not in fidelity:
            continue
        for cv in CVS:
            ratio = rec[f"ratio_{cv}"]
            if not (np.isfinite(ratio) and ratio > 0):
                continue
            points.append(dict(tag=rec["tag"], regime=rec["regime"], cv=cv, ratio=ratio,
                               log_error=abs(np.log(ratio)),
                               residual=fidelity_value(fidelity[rec["tag"]], "rms_resid", cv),
                               omega2=fidelity_value(fidelity[rec["tag"]], "omega2", cv),
                               lag=float(rec[f"lag_{cv}"])))
    return points


def lag_correlation(points, cv):
    """Pearson r of ln(lag) with ln|ln ratio| over the points of `cv`."""
    subset = [p for p in points if p["cv"] == cv]
    x = np.log([p["lag"] for p in subset])
    y = np.log(np.array([p["log_error"] for p in subset]) + 1e-9)
    return float(np.corrcoef(x, y)[0, 1])


def plot_ladder(points):
    fig, ax = plt.subplots(figsize=(7.0, 4.8))
    for cv in CVS:
        subset = [p for p in points if p["cv"] == cv]
        x = np.array([p["residual"] for p in subset])
        y = np.array([p["log_error"] for p in subset])
        ax.scatter(x, y, s=42, color=COLORS[cv], marker=CV_STYLES[cv]["marker"], alpha=0.75,
                   edgecolor="black", linewidth=0.4,
                   label=f"{CV_STYLES[cv]['label']} (n={x.size})")
        mx, my = np.median(x), np.median(y)
        ax.errorbar(mx, my,
                    xerr=[[mx - np.quantile(x, 0.25)], [np.quantile(x, 0.75) - mx]],
                    yerr=[[my - np.quantile(y, 0.25)], [np.quantile(y, 0.75) - my]],
                    color=COLORS[cv], marker=CV_STYLES[cv]["marker"], ms=13,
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


def plot_lag_sensitivity(points):
    fig, ax = plt.subplots(figsize=(7.0, 4.8))
    for cv in CVS:
        subset = [p for p in points if p["cv"] == cv]
        ax.scatter([p["lag"] for p in subset], [p["ratio"] for p in subset], s=42,
                   color=COLORS[cv], marker=CV_STYLES[cv]["marker"], alpha=0.8,
                   edgecolor="black", linewidth=0.4)
        ax.plot([], [], color=COLORS[cv], marker=CV_STYLES[cv]["marker"], lw=0,
                label=f"{CV_STYLES[cv]['label']}  (r={lag_correlation(points, cv):+.2f})")
    ax.axhline(1.0, color="0.3", ls="--", lw=1.3)
    ax.set_xscale("log", base=2)
    ax.set_yscale("log")
    ax.set_xlabel("lag selected by the implied-timescale criterion / MC sweeps")
    ax.set_ylabel(r"$J_\mathrm{MSM}/J_\mathrm{BF}$ at that lag")
    ax.grid(alpha=0.2, which="both")
    ax.legend(frameon=False, loc="lower left", fontsize=FONT_SIZE * 0.8,
              title="correlation of log rate error with log lag",
              title_fontsize=FONT_SIZE * 0.75)
    fig.tight_layout()
    return fig


def print_report(points):
    print(f"{'CV':>8}{'resid':>9}{'omega2':>9}{'geo J/J_BF':>12}{'|ln r|':>9}{'r(lag)':>9}"
          f"{'n':>4}   lags of |ln r| > ln 1.25")
    for cv in CVS:
        subset = [p for p in points if p["cv"] == cv]
        large = sorted(int(p["lag"]) for p in subset if p["log_error"] > np.log(1.25))
        print(f"{cv:>8}{np.median([p['residual'] for p in subset]):>9.3f}"
              f"{np.median([p['omega2'] for p in subset]):>9.3f}"
              f"{np.exp(np.mean(np.log([p['ratio'] for p in subset]))):>12.3f}"
              f"{np.median([p['log_error'] for p in subset]):>9.3f}"
              f"{lag_correlation(points, cv):>+9.2f}{len(subset):>4d}   {large}")
    r = np.corrcoef(np.log([p["residual"] for p in points]),
                    np.log([p["log_error"] for p in points]))[0, 1]
    print(f"correlation of ln rate error with ln residual over {len(points)} points: r = {r:.3f}")


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--source", choices=("published", "new"), default="published",
                   help="published: stored count matrices; new: results/msm from run_msm.py")
    p.add_argument("--fidelity-csv", type=Path, default=FIDELITY_CSV)
    p.add_argument("--exclude", nargs="*", default=EXCLUDE, metavar="TAG",
                   help="conditions to leave out (default: %(default)s)")
    p.add_argument("--counts-dir", type=Path, default=COUNTS_DIR)
    p.add_argument("--processes", type=int, default=4)
    p.add_argument("--out-dir", type=Path, default=paths.figure_dir())
    args = p.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    set_style()
    suffix = "_new" if args.source == "new" else ""

    records = collect(("cnn", "lgcs", "fk"), args.source, args.counts_dir, n_bootstrap=0,
                      processes=args.processes)
    points = collect_points(records, read_fidelity(args.fidelity_csv), args.exclude)
    print_report(points)
    for name, plot in (("fidelity_ladder", plot_ladder), ("lag_sensitivity", plot_lag_sensitivity)):
        fig = plot(points)
        out = args.out_dir / f"{name}{suffix}.svg"
        fig.savefig(out, bbox_inches="tight")
        plt.close(fig)
        print(out)


if __name__ == "__main__":
    main()
