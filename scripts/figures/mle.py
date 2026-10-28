"""Supplementary figure mle: nucleated fraction of brute-force swarms with the fitted model.

One panel per swarm, written as mle_{beta}_{h}.svg; the paper composes the
three panels at beta = 0.55, h = 0.093, 0.070, 0.058. The swarms are GASP
nucleated-fraction files (frac sampled every 100 sweeps, 3328 systems).

Example:
    python scripts/figures/mle.py
"""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from committor import brute_force, paths

L = 64
N_SYSTEMS = 3328
SAMPLE_INTERVAL = 100
SWARMS_DIR = paths.GASP_DATA.parent / "Jupyter"
# (beta, h, file, x limit) of the published panels
PANELS = [
    (0.55, 0.093, "nucleated_fraction64-3328-100000-0.55-0.093-100-100.npz", 2e4),
    (0.55, 0.070, "nucleated_fraction64-3328-100000-0.55-0.07-100-100.npz", None),
    (0.55, 0.058, "nucleated_fraction64-3328-1000000-0.55-0.058-100-100.npz", None),
]


def plot_panel(frac, xmax=None):
    fit = brute_force.rate_from_fraction(frac, N_SYSTEMS, L, SAMPLE_INTERVAL)
    t = np.arange(frac.size) * SAMPLE_INTERVAL - fit["t_ind"]
    lam, se = fit["lambda"], fit["lambda_se"]

    fig, ax = plt.subplots(figsize=(7.5, 4.6))
    ax.plot(t, frac, color="tab:blue", label="Data")
    ax.fill_between(t, 1 - np.exp(-(lam - 1.96 * se) * t), 1 - np.exp(-(lam + 1.96 * se) * t),
                    color="tab:blue", alpha=0.2, label="95% Confidence")
    ax.set_xlabel("MC sweeps")
    ax.set_ylabel("Fraction of samples nucleated")
    ax.set_ylim(bottom=0.0)
    if xmax is not None:
        ax.set_xlim(right=xmax)
    ax.ticklabel_format(axis="x", style="sci", scilimits=(0, 0), useMathText=True)
    ax.legend(loc="lower right")
    fig.tight_layout()
    return fig


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--swarms-dir", type=Path, default=SWARMS_DIR)
    p.add_argument("--out-dir", type=Path, default=paths.figure_dir())
    args = p.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    plt.rcParams["font.size"] = 14.4

    for beta, h, name, xmax in PANELS:
        frac = np.load(args.swarms_dir / name)["frac"]
        fig = plot_panel(frac, xmax)
        out = args.out_dir / f"mle_{beta:.3f}_{h:.3f}.svg"
        fig.savefig(out)
        plt.close(fig)
        print(out)


if __name__ == "__main__":
    main()
