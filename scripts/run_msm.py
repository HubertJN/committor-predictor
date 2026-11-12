"""Build the MSMs of one or more conditions from their trajectory tables.

For each condition and coordinate, writes the count matrices and the per-lag
analysis to output/msm/ (counts_{tag}_{name}.npz, msm_{tag}_{name}.npz) and one
row to output/msm/rates.csv: the state bounds q_A and q_B (in the coordinate's MSM
scale, committor.analysis.msm_scale: the log-odds for cnn), the selected lag, the
rate at that lag with its 95% interval, the brute-force rate with its interval
and mean nucleation time t_bf = 1 / lambda, and the ratio of the two rates.
Rows already in rates.csv for other conditions or coordinates are kept. A
coordinate whose state bounds cannot be set at a condition is reported and skipped.

Example:
    python scripts/run_msm.py --tags 0.550_0.070 --coordinates cnn lgcs
    python scripts/run_msm.py --all
"""

import argparse
import logging
import warnings

import pandas as pd

from committor import analysis, conditions, coordinates, msm, paths

logger = logging.getLogger("run_msm")


def rate_row(condition, name, result, bf):
    """The rates.csv row of one MSM: its values at the selected lag."""
    k = list(result["lags"]).index(result["selected_lag"])
    return {
        "beta": condition.beta, "h": condition.h, "regime": condition.regime,
        "coordinate": name, "q_A": result["q_A"], "q_B": result["q_B"],
        "lag": result["selected_lag"], "has_plateau": result["has_plateau"],
        "rate": result["rate"][k], "rate_low": result["rate_low"][k],
        "rate_high": result["rate_high"][k], "rate_bf": bf["rate"],
        "rate_bf_low": bf["rate_low"], "rate_bf_high": bf["rate_high"],
        "t_bf": 1.0 / bf["lambda"], "ratio": result["rate"][k] / bf["rate"],
    }


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    which = p.add_mutually_exclusive_group(required=True)
    which.add_argument("--tags", nargs="+", help="conditions, e.g. 0.550_0.070")
    which.add_argument("--all", action="store_true", help="every condition in conditions.csv")
    p.add_argument("--coordinates", nargs="+", default=list(coordinates.NAMES),
                   choices=coordinates.NAMES)
    p.add_argument("--plateau-threshold", type=float, default=msm.PLATEAU_THRESHOLD)
    p.add_argument("--bootstrap", type=int, default=1000)
    p.add_argument("--rng-seed", type=int, default=0)
    args = p.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    warnings.filterwarnings("ignore", module="deeptime")

    tags = args.tags or [c.tag for c in conditions.load_conditions()]
    rows = []
    for tag in tags:
        condition = analysis.condition(tag)
        bf = analysis.brute_force_rate(tag)
        for name in args.coordinates:
            try:
                result = analysis.run(condition, name, args.rng_seed, args.bootstrap,
                                      args.plateau_threshold)
            except ValueError as error:  # no usable state bounds for this coordinate
                logger.warning("[%s] %-13s skipped: %s", tag, name, error)
                continue
            rows.append(rate_row(condition, name, result, bf))
            logger.info("[%s] %-13s q_A %.4g  q_B %.4g  lag %4d  J/J_BF = %.3f", tag, name,
                        result["q_A"], result["q_B"], result["selected_lag"], rows[-1]["ratio"])

    table = pd.DataFrame(rows)
    out = paths.rates_file()
    if out.exists():
        old = pd.read_csv(out)
        keys = ["beta", "h", "coordinate"]
        done = table[keys].round(6).apply(tuple, axis=1)
        table = pd.concat([old[~old[keys].round(6).apply(tuple, axis=1).isin(done)], table])
    order = {name: i for i, name in enumerate(coordinates.NAMES)}
    table = table.sort_values(["beta", "h", "coordinate"], key=lambda s: s.map(order).fillna(s))
    table.to_csv(out, index=False)
    logger.info("wrote %s (%d rows)", out, len(table))


if __name__ == "__main__":
    main()
