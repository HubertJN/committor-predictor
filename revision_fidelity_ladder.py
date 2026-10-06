#!/usr/bin/env python
"""Rate error against committor fidelity, for a ladder of reaction coordinates.

Referee B asks for a ladder of coordinates spanning a range of committor
fidelity plotted against the resulting rate error, as the figure that would
settle whether pointwise fidelity and rate accuracy are really separable. The
rungs are the mean largest FK cluster, the largest geometric cluster, and the
learned committor, with fidelity measured by the reparametrisation-invariant
correlation ratio from revision_conditional_committor.py.
"""

from __future__ import annotations

import argparse
import csv
import os
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")

import matplotlib.pyplot as plt
import numpy as np

FONT_SIZE = 13
plt.rcParams.update(
    {
        "font.size": FONT_SIZE,
        "axes.titlesize": FONT_SIZE,
        "axes.labelsize": FONT_SIZE,
        "xtick.labelsize": FONT_SIZE * 0.85,
        "ytick.labelsize": FONT_SIZE * 0.85,
        "legend.fontsize": FONT_SIZE * 0.8,
        "font.family": "serif",
    }
)

CV_LABELS = {"cnn": r"$p_B$-NN", "lcs": "LGCS", "fk": "FK"}
CV_COLORS = {"cnn": "#1F77B4", "lcs": "#2CA02C", "fk": "#9467BD"}
CV_MARKERS = {"cnn": "o", "lcs": "s", "fk": "^"}


def read_csv(path: Path) -> list[dict]:
    with path.open() as handle:
        return list(csv.DictReader(handle))


def _key(row) -> tuple[float, float]:
    # The two CSVs are written with different float formats, so join on values.
    return (round(float(row["beta"]), 3), round(float(row["h"]), 3))


def collect(fidelity_csv: Path, rate_csv: Path, excluded) -> list[dict]:
    fidelity = {_key(r): r for r in read_csv(fidelity_csv)}
    points = []
    for row in read_csv(rate_csv):
        key = _key(row)
        if key in excluded:
            continue
        if key not in fidelity:
            continue
        for rc in ("cnn", "lcs", "fk"):
            ratio = row.get(f"ratio_{rc}", "")
            residual = fidelity[key].get(f"rms_resid_{rc}", "")
            omega2 = fidelity[key].get(f"omega2_{rc}", "")
            if not ratio or not residual:
                continue
            ratio = float(ratio)
            if not np.isfinite(ratio) or ratio <= 0:
                continue
            points.append({
                "beta": float(row["beta"]),
                "h": float(row["h"]),
                "regime": row["regime"],
                "rc": rc,
                "ratio": ratio,
                "log_error": abs(np.log(ratio)),
                "residual": float(residual),
                "omega2": float(omega2),
                "lag": float(row.get(f"lag_{rc}", "nan") or "nan"),
            })
    return points


def plot_lag_sensitivity(points, out_path: Path) -> None:
    """Rate error against the lag the plateau criterion selected.

    A coordinate that tracks the committor well gives the right rate whatever
    lag is chosen; a poorer one only does so once the lag is long enough, so its
    rate error inherits the unreliability of the lag-selection criterion.
    """
    fig, ax = plt.subplots(figsize=(7.0, 4.8))

    for rc in ("fk", "lcs", "cnn"):
        subset = [p for p in points if p["rc"] == rc and np.isfinite(p["lag"])]
        if not subset:
            continue
        x = np.array([p["lag"] for p in subset])
        y = np.array([p["ratio"] for p in subset])
        ax.scatter(x, y, s=42, color=CV_COLORS[rc], marker=CV_MARKERS[rc],
                   alpha=0.8, edgecolor="black", linewidth=0.4)

        r = np.corrcoef(np.log(x), np.log(np.abs(np.log(y)) + 1e-9))[0, 1]
        ax.plot([], [], color=CV_COLORS[rc], marker=CV_MARKERS[rc], lw=0,
                label=f"{CV_LABELS[rc]}  (r={r:+.2f})")

    ax.axhline(1.0, color="0.3", ls="--", lw=1.3)
    ax.set_xscale("log", base=2)
    ax.set_yscale("log")
    ax.set_xlabel(r"lag selected by the implied-timescale criterion / MC sweeps")
    ax.set_ylabel(r"$J_\mathrm{MSM}/J_\mathrm{BF}$ at that lag")
    ax.grid(alpha=0.2, which="both")
    ax.legend(frameon=False, loc="lower left", fontsize=FONT_SIZE * 0.8,
              title="correlation of log rate error with log lag",
              title_fontsize=FONT_SIZE * 0.75)
    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    print(f"Wrote {out_path}")


def plot_ladder(points, out_path: Path, xkey: str, xlabel: str) -> None:
    fig, ax = plt.subplots(figsize=(7.0, 4.8))

    for rc in ("fk", "lcs", "cnn"):
        subset = [p for p in points if p["rc"] == rc]
        if not subset:
            continue
        x = np.array([p[xkey] for p in subset])
        y = np.array([p["log_error"] for p in subset])
        ax.scatter(x, y, s=42, color=CV_COLORS[rc], marker=CV_MARKERS[rc],
                   alpha=0.75, edgecolor="black", linewidth=0.4,
                   label=f"{CV_LABELS[rc]} (n={x.size})")
        ax.errorbar(np.median(x), np.median(y),
                    xerr=[[np.median(x) - np.quantile(x, 0.25)],
                          [np.quantile(x, 0.75) - np.median(x)]],
                    yerr=[[np.median(y) - np.quantile(y, 0.25)],
                          [np.quantile(y, 0.75) - np.median(y)]],
                    color=CV_COLORS[rc], marker=CV_MARKERS[rc], ms=13,
                    markeredgecolor="black", markeredgewidth=1.2,
                    elinewidth=2.0, capsize=4, zorder=5)

    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel(xlabel)
    ax.set_ylabel(r"rate error $|\ln(J_\mathrm{MSM}/J_\mathrm{BF})|$")
    ax.grid(alpha=0.2, which="both")
    ax.legend(frameon=False, loc="best")
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    print(f"Wrote {out_path}")


def report(points) -> None:
    print("\nLadder summary (median over conditions)")
    print(f"{'coordinate':>12}{'RMS resid':>12}{'omega^2':>10}"
          f"{'J/J_BF':>10}{'|ln ratio|':>12}{'n':>4}")
    for rc in ("fk", "lcs", "cnn"):
        subset = [p for p in points if p["rc"] == rc]
        if not subset:
            continue
        ratios = np.array([p["ratio"] for p in subset])
        print(
            f"{CV_LABELS[rc]:>12}"
            f"{np.median([p['residual'] for p in subset]):>12.3f}"
            f"{np.median([p['omega2'] for p in subset]):>10.3f}"
            f"{np.exp(np.mean(np.log(ratios))):>10.3f}"
            f"{np.median([p['log_error'] for p in subset]):>12.3f}"
            f"{len(subset):>4d}"
        )

    residual = np.array([p["residual"] for p in points])
    error = np.array([p["log_error"] for p in points])
    if residual.size > 2:
        rho = np.corrcoef(np.log(residual), np.log(error))[0, 1]
        print(f"\nSpearman-like correlation of log rate error with log committor"
              f" residual across all {residual.size} points: r = {rho:.3f}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fidelity-csv", default="figures/revision_fidelity_summary.csv")
    parser.add_argument("--rate-csv", default="figures/revision_rate_table.csv")
    parser.add_argument("--out-dir", default="figures")
    parser.add_argument("--exclude", nargs="*", default=["0.511,0.028"])
    args = parser.parse_args()

    excluded = set()
    for item in args.exclude:
        beta_str, h_str = item.split(",")
        excluded.add((round(float(beta_str), 3), round(float(h_str), 3)))

    points = collect(Path(args.fidelity_csv), Path(args.rate_csv), excluded)
    if not points:
        raise SystemExit("No matching points; has the FK rate analysis been run?")

    out_dir = Path(args.out_dir)
    plot_ladder(points, out_dir / "revision_fidelity_ladder.svg",
                "residual", r"committor residual $\sqrt{E\,\mathrm{Var}[p_B|q]}$")
    plot_lag_sensitivity(points, out_dir / "revision_lag_sensitivity.svg")
    report(points)


if __name__ == "__main__":
    main()
