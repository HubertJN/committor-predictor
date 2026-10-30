"""Train one CNN architecture of the hyperparameter grid and record its validation RMSE.

The grid is channels in (8, 16, 32, 64) x CNN blocks 1..8 x FC blocks 1..8
(256 architectures); --index picks one (default: SLURM_ARRAY_TASK_ID), so a
SLURM array of 256 tasks covers the grid. Each task appends
channels, cnn_layers, fc_layers, param_count, rmse, train_time_s
to models/parameter_search.csv, which scripts/figures/parameter_search.py reads.

Example:
    sbatch --array=0-255 ... python scripts/parameter_search.py --tag 0.550_0.070
    python scripts/parameter_search.py --tag 0.550_0.070 --index 0
"""

import argparse
import itertools
import os
import time
from pathlib import Path

import numpy as np

from committor import model, paths, training

GRID = list(itertools.product((8, 16, 32, 64), range(1, 9), range(1, 9)))
HEADER = "channels,cnn_layers,fc_layers,param_count,rmse,train_time_s\n"


def append_row(path, line):
    """Append line to the CSV, writing the header first if the file is new."""
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o644)
        os.write(fd, (HEADER + line).encode())
    except FileExistsError:
        fd = os.open(path, os.O_WRONLY | os.O_APPEND)
        os.write(fd, line.encode())
    os.close(fd)


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--tag", default="0.550_0.070")
    p.add_argument("--index", type=int, default=int(os.environ.get("SLURM_ARRAY_TASK_ID", 0)))
    p.add_argument("--epochs", type=int, default=training.EPOCHS)
    p.add_argument("--device", default=None)
    p.add_argument("--out", type=Path, default=paths.MODELS / "parameter_search.csv")
    args = p.parse_args()

    channels, cnn_layers, fc_layers = GRID[args.index]
    data = training.load_labelled(paths.training_file(args.tag))
    start = time.perf_counter()
    best, _ = training.train(data, channels, cnn_layers, fc_layers, args.epochs,
                             device=args.device)
    elapsed = time.perf_counter() - start

    net = model.CNN(channels, cnn_layers, fc_layers)
    net.load_state_dict(best["model_state_dict"])
    net.eval()
    pred = model.predict(net, data["grids"][data["valid"]])
    rmse = float(np.sqrt(np.mean((pred - data["pb"][data["valid"]]) ** 2)))
    params = sum(t.numel() for t in net.parameters() if t.requires_grad)
    row = f"{channels},{cnn_layers},{fc_layers},{params},{rmse:.6g},{elapsed:.2f}\n"
    append_row(args.out, row)
    print(f"ch {channels} cnn {cnn_layers} fc {fc_layers}: rmse {rmse:.4g}, {elapsed:.0f} s")


if __name__ == "__main__":
    main()
