#!/usr/bin/env python
"""Map the LGCS basin bounds onto the FK coordinate.

The FK MSM is meant to vary committor fidelity while holding basin separation
fixed, so its stable-basin bound is placed at the FK value that corresponds to
the LGCS bound already used for the LGCS MSM, rather than at an independently
chosen number. The correspondence is taken from the labelled configurations:
mean FK size is a smooth, near-linear function of LGCS at large cluster size.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from markov import fk_sizes_parallel
from utils.dataset import load_hdf5_raw


def fk_bound_for(beta: float, h: float, up: float, h5dir: Path, window: float) -> dict:
    grids, attrs, _ = load_hdf5_raw(str(h5dir / f"gridstates_training_{beta:.3f}_{h:.3f}.hdf5"))
    lcs = np.asarray(attrs[:, 1], dtype=float)
    fk = fk_sizes_parallel(grids, beta=beta, h=h)

    direct = np.abs(lcs - up) <= window * up
    n_direct = int(direct.sum())

    # Fit over the upper half of the sampled range so the bound can be placed
    # even where few configurations sit exactly at the LGCS boundary.
    upper = lcs >= np.quantile(lcs, 0.5)
    slope, intercept = np.polyfit(lcs[upper], fk[upper], 1)
    fitted = float(slope * up + intercept)

    return {
        "up_fk_direct": float(np.mean(fk[direct])) if n_direct >= 20 else np.nan,
        "n_direct": n_direct,
        "up_fk_fit": fitted,
        "slope": float(slope),
        "lcs_max": float(lcs.max()),
        "fk_max": float(fk.max()),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--in-csv", default="h_beta_dn_up.csv")
    parser.add_argument("--out-csv", default="h_beta_fk_qab.csv")
    parser.add_argument("--h5dir", default="../data")
    parser.add_argument("--window", type=float, default=0.1)
    args = parser.parse_args()

    table = np.atleast_1d(np.genfromtxt(args.in_csv, delimiter=",", names=True))
    lines = ["h,beta,dn,up,up_lcs,n_direct,slope"]

    print(f"{'beta':>6}{'h':>7}{'up_LGCS':>9}{'up_FK_dir':>11}{'up_FK_fit':>11}{'n':>6}{'slope':>8}")
    for row in table:
        beta, h, dn, up = (float(row["beta"]), float(row["h"]),
                           float(row["dn"]), float(row["up"]))
        info = fk_bound_for(beta, h, up, Path(args.h5dir), args.window)
        chosen = info["up_fk_direct"] if np.isfinite(info["up_fk_direct"]) else info["up_fk_fit"]
        print(f"{beta:>6.3f}{h:>7.3f}{up:>9.0f}{info['up_fk_direct']:>11.1f}"
              f"{info['up_fk_fit']:>11.1f}{info['n_direct']:>6d}{info['slope']:>8.3f}")
        # dn is refined from a short test run inside markov.py, so it is carried
        # through unchanged and only the stable-basin bound is remapped.
        lines.append(f"{h:.3f},{beta:.3f},{dn:.0f},{chosen:.2f},{up:.0f},"
                     f"{info['n_direct']},{info['slope']:.4f}")

    Path(args.out_csv).write_text("\n".join(lines) + "\n")
    print(f"\nWrote {args.out_csv}")


if __name__ == "__main__":
    main()
