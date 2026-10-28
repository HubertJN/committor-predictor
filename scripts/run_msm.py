"""Build MSMs from the CV database and write counts and rates to results/msm.

Prints, for each condition and CV, the selected lag and the rate relative to
the brute-force rate.

Example:
    python scripts/run_msm.py --tags 0.550_0.070 --cvs cnn lgcs_legacy
    python scripts/run_msm.py --all --plateau-threshold 0.1
"""

import argparse
import warnings

import numpy as np

from committor import analysis, conditions, database, msm, paths

CVS = (*database.CVS, "lgcs_legacy")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    which = p.add_mutually_exclusive_group(required=True)
    which.add_argument("--tags", nargs="+", help="conditions, e.g. 0.550_0.070")
    which.add_argument("--all", action="store_true", help="every condition with a CV file")
    p.add_argument("--cvs", nargs="+", default=["cnn", "lgcs_legacy", "fk"], choices=CVS)
    p.add_argument("--plateau-threshold", type=float, default=msm.PLATEAU_THRESHOLD)
    p.add_argument("--bootstrap", type=int, default=1000)
    p.add_argument("--rng-seed", type=int, default=0)
    args = p.parse_args()
    warnings.filterwarnings("ignore", module="deeptime")

    tags = args.tags or [c.tag for c in conditions.load_conditions() if paths.cv_file(c.tag).exists()]
    for tag in tags:
        cond = analysis.condition(tag)
        J_bf = analysis.brute_force_rate(tag)
        for cv in args.cvs:
            try:
                r = analysis.run(cond, cv, args.rng_seed, args.bootstrap, args.plateau_threshold)
            except (KeyError, ValueError) as err:
                print(f"[{tag}] {cv}: skipped ({err})")
                continue
            ratio = r["rate"] / J_bf
            lag = r["selected_lag"]
            at = ratio[list(r["lags"]).index(lag)] if lag is not None else np.nan
            print(f"[{tag}] {cv:12s} selected lag {lag}  J/J_BF = {at:.3f}  "
                  f"(all lags: {np.array2string(ratio, precision=2)})")


if __name__ == "__main__":
    main()
