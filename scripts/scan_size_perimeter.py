"""Choose lambda in n + lambda P without the committor, and build size_perimeter_its.

For each condition, the MSM on n + lambda P (n the size and P the perimeter of
the largest geometric cluster) is built for every lambda of
committor.analysis.SCAN_LAMBDAS (-1 to 3), and lambda is the value whose slowest
implied timescale is longest (the variational principle: a coordinate that
resolves the slow process better shows it slower). The timescale is the mean
over the lag selected for lambda = 0 and its two neighbours, smoothed by a
3-point running mean over lambda (analysis.scan_size_perimeter, choose_lambda).
Only the trajectories are used, not p_B or the brute-force rate.

Writes every lambda's timescale to output/tables/size_perimeter_its_scan.csv
(beta, h, lambda, its, its_smoothed, ref_lag, chosen) and the size_perimeter_its column to
the labelled and trajectory tables. Needs the lgcs and perimeter columns
(scripts/build_database.py).

Example:
    python scripts/scan_size_perimeter.py --tags 0.550_0.070
    python scripts/scan_size_perimeter.py --all
"""

import argparse
import logging
import warnings

import numpy as np
import pandas as pd

from committor import analysis, conditions, database, paths

logger = logging.getLogger("scan_size_perimeter")


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    which = p.add_mutually_exclusive_group(required=True)
    which.add_argument("--tags", nargs="+", help="conditions, e.g. 0.550_0.070")
    which.add_argument("--all", action="store_true", help="every condition in conditions.csv")
    args = p.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    warnings.filterwarnings("ignore", module="deeptime")

    tags = args.tags or [c.tag for c in conditions.load_conditions()]
    out = paths.size_perimeter_scan_file()
    scans = pd.read_csv(out) if out.exists() else pd.DataFrame()
    for tag in tags:
        condition = analysis.condition(tag)
        scan = analysis.scan_size_perimeter(condition)
        if scan["its"].isna().all():
            raise ValueError(f"[{tag}] no lambda gives usable state bounds")
        best, smoothed = analysis.choose_lambda(scan)
        scan = scan.assign(beta=condition.beta, h=condition.h, its_smoothed=smoothed,
                           chosen=np.isclose(scan["lambda"], best))
        database.add_size_perimeter_its(tag, best)
        zero = np.isclose(scan["lambda"], 0.0)
        logger.info("[%s] lambda = %+.1f: timescale %.3f x that of lambda = 0 (smoothed), "
                    "around lag %d", tag, best,
                    np.nanmax(smoothed) / scan.loc[zero, "its_smoothed"].iloc[0],
                    scan["ref_lag"].iloc[0])
        if len(scans):
            scans = scans[~(np.isclose(scans["beta"], condition.beta)
                            & np.isclose(scans["h"], condition.h))]
        scans = pd.concat([scans, scan]) if len(scans) else scan
        out.parent.mkdir(parents=True, exist_ok=True)
        scans[["beta", "h", "lambda", "its", "its_smoothed", "ref_lag", "chosen"]].sort_values(
            ["beta", "h", "lambda"]).to_csv(out, index=False)


if __name__ == "__main__":
    main()
