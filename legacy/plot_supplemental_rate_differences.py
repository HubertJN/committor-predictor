"""Compatibility wrapper for the rate-difference plot.

The plotting implementation now lives in plot_nucleation_rates.py so the
nucleation-rate and MSM/brute-force difference figures share the same loaders,
filters, styling, and output-directory handling.
"""

from __future__ import annotations

import argparse
from pathlib import Path

from plot_nucleation_rates import plot_rate_differences
from utils.config import load_config


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Plot log10 MSM/brute-force rate differences split by nucleation regime."
    )
    parser.add_argument("--msm-dir", default="data", help="Directory containing msm_analysis_*.npz files")
    parser.add_argument(
        "--brute-dir",
        default=None,
        help="Directory containing nucleation_*.npz files. Defaults to --msm-dir.",
    )
    parser.add_argument("--regime-csv", default="h_beta_dn_up.csv", help="CSV used to classify fast/intermediate/slow")
    parser.add_argument("--out", default="rate_differences.svg", help="Output filename or path")
    parser.add_argument("--figsize", type=float, nargs=2, default=(12.0, 4.0), metavar=("W", "H"))
    parser.add_argument("--beta-min", type=float, default=0.5)
    parser.add_argument("--beta-max", type=float, default=0.6)
    args = parser.parse_args()

    msm_dir = Path(args.msm_dir)
    brute_dir = Path(args.brute_dir) if args.brute_dir is not None else msm_dir
    plot_rate_differences(
        config=load_config("config.yaml"),
        msm_dir=msm_dir,
        brute_dir=brute_dir,
        regime_csv=Path(args.regime_csv),
        out=args.out,
        figsize=(float(args.figsize[0]), float(args.figsize[1])),
        beta_min=args.beta_min,
        beta_max=args.beta_max,
    )


if __name__ == "__main__":
    main()
