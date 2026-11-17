"""Architecture search for the CNN committor (PLAN.md, stage 10B).

Trains every architecture of GRID (or those given by --indices), one after
another, with the package's training (committor.training.train: cross-entropy
on smoothed targets, cosine schedule, bf16, final model kept), and appends one
row per (architecture, seed) to output/tables/parameter_search.csv:

    channels, cnn_layers, fc_layers, seed, epochs, params, train_s,
    val_loss, val_floor, then for the validation set (val_) and the test set
    (test_): rms_residual, rmse_p, logodds_rmse (tables written before
    2026-11-17 also have omega2)

The scores are committor.fidelity.prediction_scores of the predicted log-odds
against the labels. Architectures
are compared on the validation columns; the test columns are for reporting.
Rows already in the table (same architecture, seed and epochs) are skipped, so
an interrupted search resumes.

Example:
    python scripts/parameter_search.py --indices 0 1 --epochs 2   # smoke test
    python scripts/parameter_search.py --epochs 40                # coarse pass
    python scripts/parameter_search.py --indices 17 20 --seeds 1 2 --epochs 40
"""

import argparse
import itertools
import logging
import time
from pathlib import Path

import numpy as np
import pandas as pd

from committor import fidelity, model, paths, training

GRID = list(itertools.product((4, 8, 12, 16, 24, 32), (1, 2, 3, 4), (0, 1, 2)))
KEY = ["channels", "cnn_layers", "fc_layers", "seed", "epochs"]
logger = logging.getLogger("parameter_search")


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--tag", default="0.550_0.070")
    p.add_argument("--indices", type=int, nargs="+", help="positions in GRID (default all)")
    p.add_argument("--seeds", type=int, nargs="+", default=[0])
    p.add_argument("--epochs", type=int, default=40)
    p.add_argument("--out", type=Path, default=paths.parameter_search_file())
    args = p.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    logging.getLogger("committor.training").setLevel(logging.WARNING)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    done = pd.read_csv(args.out) if args.out.exists() else pd.DataFrame(columns=KEY)
    data = training.load_labelled(args.tag)
    pb = data["pb"].astype(np.float64)
    indices = args.indices if args.indices is not None else range(len(GRID))
    for i in indices:
        channels, cnn_layers, fc_layers = GRID[i]
        for seed in args.seeds:
            key = dict(zip(KEY, (channels, cnn_layers, fc_layers, seed, args.epochs)))
            if len(done) and (done[KEY] == pd.Series(key)).all(axis=1).any():
                continue
            start = time.perf_counter()
            final, history = training.train(data, channels, cnn_layers, fc_layers,
                                            args.epochs, seed=seed)
            train_s = time.perf_counter() - start
            net = model.from_checkpoint(final)
            row = {**key, "params": sum(t.numel() for t in net.parameters()),
                   "train_s": round(train_s, 1), "val_loss": history["val_loss"].iloc[-1],
                   "val_floor": history["val_floor"].iloc[-1]}
            for part, prefix in (("valid", "val"), ("test", "test")):
                z = model.predict_logits(net, data["grids"][data[part]])
                row.update({f"{prefix}_{k}": v for k, v in fidelity.prediction_scores(z, pb[data[part]]).items()})
            pd.DataFrame([row]).to_csv(args.out, mode="a", header=not args.out.exists(),
                                       index=False)
            logger.info("[%2d] ch %2d cnn %d fc %d seed %d: %6d params, %5.0f s, val residual "
                        "%.4f, loss %.4f (floor %.4f)", i, channels, cnn_layers,
                        fc_layers, seed, row["params"], train_s, row["val_rms_residual"],
                        row["val_loss"], row["val_floor"])


if __name__ == "__main__":
    main()
