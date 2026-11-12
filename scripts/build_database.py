"""Build the labelled set and the trajectory table of one or more conditions.

Writes output/labelled/grids_{tag}.hdf5 and labelled_{tag}.csv from GASP's
training file, and output/coordinates/trajectories_{tag}.parquet from GASP's
trajectory file (see committor.database). Coordinates already in a table are
not recomputed, so a build can be resumed and a coordinate added later.

Example:
    python scripts/build_database.py --tags 0.550_0.070
    python scripts/build_database.py --all --only labelled
    python scripts/build_database.py --all --coordinates lgcs fk
    python scripts/build_database.py --all --coordinates cnn --rebuild   # after retraining
"""

import argparse
import logging
import time

from committor import conditions, coordinates, database

logger = logging.getLogger("build_database")


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    which = p.add_mutually_exclusive_group(required=True)
    which.add_argument("--tags", nargs="+", help="conditions, e.g. 0.550_0.070")
    which.add_argument("--all", action="store_true", help="every condition in conditions.csv")
    p.add_argument("--coordinates", nargs="+", default=list(coordinates.NAMES),
                   choices=coordinates.NAMES)
    p.add_argument("--only", choices=("labelled", "trajectories"),
                   help="build only one of the two datasets")
    p.add_argument("--workers", type=int, default=10, help="processes for FK")
    p.add_argument("--rebuild", action="store_true",
                   help="recompute --coordinates even where the tables have them")
    args = p.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")

    tags = args.tags or [c.tag for c in conditions.load_conditions()]
    for tag in tags:
        start = time.perf_counter()
        if args.only != "trajectories":
            database.build_labelled(tag, args.coordinates, args.workers, args.rebuild)
        if args.only != "labelled":
            database.build_trajectories(tag, args.coordinates, args.workers, args.rebuild)
        logger.info("[%s] built in %.0f s", tag, time.perf_counter() - start)


if __name__ == "__main__":
    main()
