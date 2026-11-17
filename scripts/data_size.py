"""Data-size study for the CNN committor (PLAN.md, stage 10C).

Trains the CNN of config/cnn.json (scripts/select_cnn.py --architecture) on
--sizes training configurations per p_B bin, every size for the same number of
optimizer steps (--steps), and appends one row per size to
output/tables/data_size.csv:

    train_per_bin, n_train, epochs, steps, train_s, val_loss, val_floor, then
    val_ and test_ rms_residual, rmse_p, logodds_rmse (tables written before
    2026-11-17 also have omega2)

The validation and test sets are those of the full split at every size
(committor.training.load_labelled with train_per_bin), so the sizes are scored
on the same configurations, and no size's training rows are in the test set.
"max" is the most the condition offers (its smallest training bin); "cap" is the
most every condition offers, the ceiling on the size used to retrain them all
(scripts/select_cnn.py --data-size). Rows already in the table (same size and
steps) are skipped.

Example:
    python scripts/data_size.py --sizes 10 max --steps 50 --out /tmp/x.csv   # smoke test
    python scripts/data_size.py
"""

import argparse
import logging
import time
from pathlib import Path

import numpy as np
import pandas as pd

from committor import conditions, database, fidelity, model, paths, training

SIZES = ("10", "25", "50", "100", "cap", "250", "max")
logger = logging.getLogger("data_size")


def main():
    config = paths.cnn_config()
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--tag", default="0.550_0.070")
    p.add_argument("--sizes", nargs="+", default=list(SIZES))
    p.add_argument("--steps", type=int, default=config["steps"])
    p.add_argument("--out", type=Path, default=paths.data_size_file())
    args = p.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    logging.getLogger("committor.training").setLevel(logging.WARNING)
    if args.steps is None:
        raise SystemExit("no step count: set --steps or run scripts/select_cnn.py --architecture")
    arch = (config["channels"], config["cnn_layers"], config["fc_layers"])

    available = training.train_per_bin_available(database.read_labelled(args.tag)["pb"])
    cap = min(training.train_per_bin_available(database.read_labelled(c.tag)["pb"])
              for c in conditions.load_conditions())
    named = {"max": available, "cap": cap}
    sizes = sorted({min(named[s] if s in named else int(s), available) for s in args.sizes})
    args.out.parent.mkdir(parents=True, exist_ok=True)
    done = pd.read_csv(args.out) if args.out.exists() else pd.DataFrame(
        columns=["train_per_bin", "steps"])
    logger.info("CNN%s, %d steps, sizes %s (max %d per bin)", arch, args.steps, sizes, available)
    for k in sizes:
        if len(done) and ((done["train_per_bin"] == k) & (done["steps"] == args.steps)).any():
            continue
        data = training.load_labelled(args.tag, train_per_bin=k)
        pb = data["pb"].astype(np.float64)
        start = time.perf_counter()
        final, history = training.train(data, *arch, steps=args.steps)
        train_s = time.perf_counter() - start
        net = model.from_checkpoint(final)
        row = {"train_per_bin": k, "n_train": len(data["train"]), "epochs": final["epoch"],
               "steps": args.steps, "train_s": round(train_s, 1),
               "val_loss": history["val_loss"].iloc[-1], "val_floor": history["val_floor"].iloc[-1]}
        for part, prefix in (("valid", "val"), ("test", "test")):
            z = model.predict_logits(net, data["grids"][data[part]])
            row.update({f"{prefix}_{key}": v
                        for key, v in fidelity.prediction_scores(z, pb[data[part]]).items()})
        pd.DataFrame([row]).to_csv(args.out, mode="a", header=not args.out.exists(), index=False)
        logger.info("%4d per bin (%5d train, %5d epochs): %5.0f s, val residual %.4f, "
                    "loss %.4f (floor %.4f)", k, row["n_train"], row["epochs"], train_s,
                    row["val_rms_residual"], row["val_loss"], row["val_floor"])


if __name__ == "__main__":
    main()
