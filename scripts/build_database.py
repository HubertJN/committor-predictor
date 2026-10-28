"""Evaluate the CVs on GASP trajectory files and update the master database file.

Example:
    python scripts/build_database.py --tags 0.550_0.070 --cvs cnn lgcs lgcs_open fk
    python scripts/build_database.py --all
"""

import argparse
import time

from committor import conditions, database, paths


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    which = p.add_mutually_exclusive_group(required=True)
    which.add_argument("--tags", nargs="+", help="conditions, e.g. 0.550_0.070")
    which.add_argument("--all", action="store_true", help="every condition with a trajectory file")
    p.add_argument("--cvs", nargs="+", default=list(database.CVS), choices=database.CVS)
    p.add_argument("--workers", type=int, default=10, help="processes for FK")
    args = p.parse_args()

    tags = args.tags or [
        c.tag for c in conditions.load_conditions() if paths.trajectory_file(c.tag).exists()
    ]
    for tag in tags:
        t0 = time.perf_counter()
        database.build(tag, cvs=args.cvs, workers=args.workers,
                       log=lambda msg: print(msg, flush=True))
        print(f"[{tag}] built in {time.perf_counter() - t0:.0f} s", flush=True)
    database.update_master()


if __name__ == "__main__":
    main()
