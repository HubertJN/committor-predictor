"""Map the LGCS stable-basin bounds onto the FK coordinate (the fk_qB column of conditions.csv).

The FK MSM is meant to vary committor fidelity while holding basin separation
fixed, so its stable-basin bound is the FK value corresponding to the LGCS
bound lgcs_qB rather than an independently chosen number. The correspondence
is taken from the labelled training configurations of each condition:
  direct  mean FK size (committor.clusters.fk) of the configurations whose
          LGCS is within --window * lgcs_qB of lgcs_qB, used when there are at
          least MIN_DIRECT of them;
  fit     otherwise, a straight line of FK against LGCS over the configurations
          with LGCS at or above the median, evaluated at lgcs_qB.

Prints both estimates for each condition and writes a CSV with columns
beta, h, lgcs_qB, fk_qB, fk_qB_direct, n_direct, fk_qB_fit, slope.
The parent-basin bounds are not derived here (see committor.msm.parent_basin_bound).

Example:
    python scripts/fk_basin_bounds.py --out fk_basin_bounds.csv
    python scripts/fk_basin_bounds.py --tags 0.550_0.070 --out check.csv --workers 4
"""

import argparse
import csv
from pathlib import Path

import numpy as np

from committor import clusters, conditions, paths, training_data

WINDOW = 0.1
MIN_DIRECT = 20


def fk_bound(condition, window=WINDOW, workers=4):
    """FK stable-basin bound matching condition.lgcs_qB, from its training configurations.

    Parameters
    ----------
    condition : committor.conditions.Condition
    window : float
        Half-width of the LGCS window around lgcs_qB, relative to lgcs_qB.
    workers : int
        Processes for the FK cluster sizes.

    Returns
    -------
    dict with fk_qB (the direct estimate if available, else the fit),
    fk_qB_direct (nan if fewer than MIN_DIRECT configurations), n_direct,
    fk_qB_fit and slope.
    """
    path = paths.training_file(condition.tag)
    lgcs = training_data.read_attrs(path)["lgcs"].astype(float)
    fk = clusters.fk_parallel(training_data.read_grids(path), condition.beta, condition.h,
                              workers=workers)
    up = condition.lgcs_qB

    direct = np.abs(lgcs - up) <= window * up
    n_direct = int(direct.sum())
    upper = lgcs >= np.quantile(lgcs, 0.5)
    slope, intercept = np.polyfit(lgcs[upper], fk[upper], 1)
    fit = float(slope * up + intercept)
    estimate = float(fk[direct].mean()) if n_direct >= MIN_DIRECT else np.nan
    return {"fk_qB": estimate if np.isfinite(estimate) else fit, "fk_qB_direct": estimate,
            "n_direct": n_direct, "fk_qB_fit": fit, "slope": float(slope)}


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", type=Path, required=True, help="CSV to write")
    p.add_argument("--tags", nargs="+", help="conditions, e.g. 0.550_0.070 (default all)")
    p.add_argument("--window", type=float, default=WINDOW)
    p.add_argument("--workers", type=int, default=4)
    args = p.parse_args()

    conds = [c for c in conditions.load_conditions() if args.tags is None or c.tag in args.tags]
    rows = []
    print(f"{'beta':>6}{'h':>7}{'lgcs_qB':>9}{'direct':>9}{'n':>6}{'fit':>9}{'slope':>8}"
          f"{'fk_qB':>9}{'table':>9}")
    for c in conds:
        r = fk_bound(c, args.window, args.workers)
        print(f"{c.beta:>6.3f}{c.h:>7.3f}{c.lgcs_qB:>9.0f}{r['fk_qB_direct']:>9.2f}"
              f"{r['n_direct']:>6d}{r['fk_qB_fit']:>9.2f}{r['slope']:>8.3f}"
              f"{r['fk_qB']:>9.2f}{c.fk_qB:>9.2f}")
        rows.append({"beta": f"{c.beta:.3f}", "h": f"{c.h:.3f}", "lgcs_qB": f"{c.lgcs_qB:.0f}",
                     "fk_qB": f"{r['fk_qB']:.2f}", "fk_qB_direct": f"{r['fk_qB_direct']:.2f}",
                     "n_direct": r["n_direct"], "fk_qB_fit": f"{r['fk_qB_fit']:.2f}",
                     "slope": f"{r['slope']:.4f}"})

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    print(args.out)


if __name__ == "__main__":
    main()
