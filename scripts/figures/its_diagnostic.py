"""Supplementary figure its_diagnostic: implied timescales against lag at (0.550, 0.070).

Two panels, p_B-NN and LGCS, each with the three slowest implied timescales of
the lumped MSM (committor.msm.analyse) at every stored lag. The circled point
is the lag chosen by committor.msm.select_lag with --plateau-threshold.

The count matrices are read from npz files with one C_m{lag} entry per lag.
--source legacy (default) uses the matrices of the original analysis, which
give the published figure; --source package uses those written by
committor.analysis.run (results/msm/counts_{tag}_{cv}.npz, periodic LGCS), which
come from the regenerated trajectories, and writes its_diagnostic_new.svg.

The circled lag is the selection at the canonical threshold 0.1
(msm.PLATEAU_THRESHOLD), which is the lag of the published CNN rate. The
published figure circles lag 256 in both panels, the selection at 0.2;
--plateau-threshold 0.2 reproduces it.

Example:
    python scripts/figures/its_diagnostic.py
"""

import argparse
import warnings
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from committor import msm, paths

TAG = "0.550_0.070"
L = 64
LEGACY_DATA = paths.GASP_DATA.parent / "committor-predictor" / "data"
# (title, legacy file name, package CV name) of each panel
PANELS = [
    (r"$p_B$-NN", "cnn", "cnn"),
    ("LGCS", "lcs", "lgcs"),
]


def load_counts(path):
    """{lag: count matrix} from an npz with C_m{lag} entries."""
    with np.load(path) as d:
        return {int(k[3:]): d[k] for k in d.files if k.startswith("C_m")}


def plot_panel(ax, result, title):
    lags, its = result["lags"], result["timescales"]
    for i in range(its.shape[1]):
        ax.plot(lags, its[:, i], marker="o", ms=4, lw=1.4, label=fr"$t_{i + 1}$")
    lag = result["selected_lag"]
    ax.axvline(lag, color="0.55", lw=1.0, ls="--", zorder=1)
    ax.scatter([lag], [its[list(lags).index(lag), 0]], s=150, facecolors="none",
               edgecolors="black", linewidths=1.6, zorder=5)
    ax.set_title(title)
    ax.set_xscale("log", base=2)
    ax.set_yscale("log")
    ax.set_xlabel(r"Lag time, $\tau$")
    ax.grid(True, which="both", alpha=0.25)


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--source", choices=["legacy", "package"], default="legacy")
    p.add_argument("--legacy-dir", type=Path, default=LEGACY_DATA)
    p.add_argument("--plateau-threshold", type=float, default=msm.PLATEAU_THRESHOLD)
    p.add_argument("--out-dir", type=Path, default=paths.figure_dir())
    args = p.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    plt.rcParams["font.size"] = 14.4

    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2), sharey=True)
    for ax, (title, legacy_name, cv) in zip(axes, PANELS):
        if args.source == "legacy":
            path = args.legacy_dir / f"C_matrices_{TAG}_{legacy_name}.npz"
        else:
            path = paths.count_matrix_file(TAG, cv)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")  # complex eigenvalues and empty rows at long lags
            result = msm.analyse(load_counts(path), L, np.random.default_rng(0), n_bootstrap=0,
                                 plateau_threshold=args.plateau_threshold)
        print(f"{title}: selected lag {result['selected_lag']}")
        for lag, ts in zip(result["lags"], result["timescales"]):
            print(f"  {lag:5d} " + " ".join(f"{t:10.4g}" for t in ts))
        plot_panel(ax, result, title)
    axes[0].set_ylabel("Implied timescale")
    axes[0].legend(frameon=False, fontsize="small", loc="lower right")
    axes[1].legend(frameon=False, fontsize="small", loc="upper left")
    fig.tight_layout()
    out = args.out_dir / ("its_diagnostic.svg" if args.source == "legacy" else "its_diagnostic_new.svg")
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    print(out)


if __name__ == "__main__":
    main()
