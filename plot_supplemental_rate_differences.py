"""Plot supplemental MSM-vs-brute-force logarithmic rate differences."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from plot_nucleation_rates import (
    FONT_SIZE,
    RC_STYLES,
    REGIME_ORDER,
    _beta_window_mask,
    _brute_rate_for_pair,
    _load_brute_force_rates,
    _load_msm_per_run_files,
    _load_regime_labels,
    _pair_mask,
    _regime_for_pair,
    _top_h_pair_set,
)
from utils.config import load_config


def _missing_data_message(missing: list[Path]) -> str:
    lines = ["Required input files are missing:"]
    lines.extend(f"  - {path}" for path in missing)
    lines.append("")
    lines.append("Generate missing MSM files with commands shaped like:")
    lines.append("  python markov_analyse.py --beta 0.550 --h 0.070 --rc cnn")
    lines.append("  python markov_analyse.py --beta 0.550 --h 0.070 --rc lcs")
    lines.append("Generate missing brute-force files with commands shaped like:")
    lines.append("  python brute_nucleation.py --beta 0.550 --h 0.070")
    return "\n".join(lines)


def _validate_expected_inputs(data_dir: Path, regime_csv: Path) -> None:
    missing: list[Path] = []
    if not regime_csv.exists():
        missing.append(regime_csv)
    if not data_dir.exists():
        missing.append(data_dir)
    if missing:
        raise FileNotFoundError(_missing_data_message(missing))


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Plot supplemental log10 MSM/brute-force rate differences split by nucleation regime."
    )
    parser.add_argument("--msm-dir", default="data", help="Directory containing msm_analysis_*.npz files")
    parser.add_argument(
        "--brute-dir",
        default=None,
        help="Directory containing nucleation_*.npz files. Defaults to --msm-dir.",
    )
    parser.add_argument("--regime-csv", default="h_beta_dn_up.csv", help="CSV used to classify fast/intermediate/slow")
    parser.add_argument("--out", default="supplemental_rate_differences.svg", help="Output filename or path")
    parser.add_argument("--figsize", type=float, nargs=2, default=(12.0, 4.0), metavar=("W", "H"))
    parser.add_argument("--beta-min", type=float, default=0.5)
    parser.add_argument("--beta-max", type=float, default=0.6)
    args = parser.parse_args()

    config = load_config("config.yaml")
    msm_dir = Path(args.msm_dir)
    brute_dir = Path(args.brute_dir) if args.brute_dir is not None else msm_dir
    regime_csv = Path(args.regime_csv)
    _validate_expected_inputs(msm_dir, regime_csv)

    try:
        msm = _load_msm_per_run_files(msm_dir)
        brute = _load_brute_force_rates(brute_dir)
    except (FileNotFoundError, ValueError) as exc:
        raise SystemExit(f"{exc}\n\n{_missing_data_message([])}") from exc

    mask_beta = _beta_window_mask(msm["beta"], args.beta_min, args.beta_max)
    beta = msm["beta"][mask_beta]
    h = msm["h"][mask_beta]
    rc = msm["rc"][mask_beta]
    rates = msm["J_central"][mask_beta]

    brute_mask_beta = _beta_window_mask(brute["beta"], args.beta_min, args.beta_max)
    for key in list(brute.keys()):
        brute[key] = np.asarray(brute[key])[brute_mask_beta]

    allowed_pairs = _top_h_pair_set(
        np.concatenate([beta, brute["beta"]]),
        np.concatenate([h, brute["h"]]),
        max_h_values_per_beta=3,
    )
    keep = _pair_mask(beta, h, allowed_pairs)
    beta = beta[keep]
    h = h[keep]
    rc = rc[keep]
    rates = rates[keep]

    regime_labels = _load_regime_labels(regime_csv)

    fig, axes = plt.subplots(1, 3, figsize=(float(args.figsize[0]), float(args.figsize[1])), sharey=True)
    if len(REGIME_ORDER) == 1:
        axes = [axes]

    offsets = {"cnn": -0.0016, "lcs": 0.0016}
    for ax, regime in zip(axes, REGIME_ORDER):
        for rc_val in ("cnn", "lcs"):
            xs: list[float] = []
            ys: list[float] = []
            for beta_val, h_val, msm_rc, rate in zip(beta, h, rc, rates):
                if str(msm_rc) != rc_val:
                    continue
                if _regime_for_pair(regime_labels, float(beta_val), float(h_val)) != regime:
                    continue
                brute_rate = _brute_rate_for_pair(brute, float(beta_val), float(h_val))
                if not (np.isfinite(rate) and np.isfinite(brute_rate) and rate > 0.0 and brute_rate > 0.0):
                    continue
                xs.append(float(beta_val) + offsets[rc_val])
                ys.append(float(np.log10(float(rate) / brute_rate)))

            if not xs:
                continue
            order = np.argsort(xs)
            style = RC_STYLES[rc_val]
            ax.scatter(
                np.asarray(xs)[order],
                np.asarray(ys)[order],
                s=46,
                marker=style["marker"],
                color=style["color"],
                label=style["label"],
                zorder=3,
            )

        ax.axhline(0.0, color="black", linewidth=1.1, alpha=0.75)
        ax.set_title(regime.capitalize())
        ax.set_xlabel(r"$\beta$")
        ax.grid(True, which="both", alpha=0.2)
        ax.margins(x=0.08, y=0.2)

    axes[0].set_ylabel(r"$\Delta \log_{10} J$")
    handles = []
    labels = []
    for ax in axes:
        ax_handles, ax_labels = ax.get_legend_handles_labels()
        for handle, label in zip(ax_handles, ax_labels):
            if label not in labels:
                handles.append(handle)
                labels.append(label)
    if handles:
        fig.legend(handles, labels, loc="upper center", ncol=2, bbox_to_anchor=(0.5, 1.03), fontsize=FONT_SIZE * 0.9)
    fig.tight_layout()

    out = Path(args.out)
    if out.parent == Path("."):
        out = Path(config.paths.plot_dir) / out
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved supplemental rate-difference plot to {out}")


if __name__ == "__main__":
    main()
