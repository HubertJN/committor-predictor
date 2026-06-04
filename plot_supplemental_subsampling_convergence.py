"""Plot supplemental MSM rate convergence under row-wise subset bootstrap."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from markov_analyse import (
    analyse_one,
    counts_to_transition_matrices,
    load_count_matrices,
    mfpt_A_to_B,
    subsampling_rate_analysis,
    save_subsampling_analysis_npz,
)
from plot_nucleation_rates import FONT_SIZE, RC_STYLES, _as_scalar
from plot_lagtime_rates import load_brute_rate
from utils.config import load_config


DEFAULT_CONDITIONS = {
    "fast": (0.550, 0.093),
    "intermediate": (0.550, 0.070),
    "slow": (0.550, 0.058),
}
DEFAULT_SAMPLE_COUNTS = [
    32,
    48,
    64,
    96,
    128,
    192,
    256,
    384,
    512,
    768,
    1024,
    1536,
    2048,
    3072,
    4096,
    6144,
    8192,
    12288,
    16384,
]


def _parse_condition(value: str) -> tuple[str, float, float]:
    parts = value.split(":")
    if len(parts) != 3:
        raise argparse.ArgumentTypeError("Condition must have form regime:beta:h, e.g. fast:0.550:0.093")
    regime, beta_text, h_text = parts
    if not regime:
        raise argparse.ArgumentTypeError("Condition regime label cannot be empty")
    return regime, float(beta_text), float(h_text)


def _parse_sample_counts(value: str) -> list[int]:
    counts = [int(x) for x in value.split(",") if x.strip()]
    counts = sorted(set(counts))
    if not counts:
        raise argparse.ArgumentTypeError("At least one sample count is required")
    if counts[0] < 32:
        raise argparse.ArgumentTypeError("Minimum sample count must be at least 32")
    return counts


def _missing_message(missing: list[Path], beta: float, h: float, rc: str) -> str:
    lines = ["Required input files are missing:"]
    lines.extend(f"  - {path}" for path in missing)
    lines.append("")
    lines.append("Generate missing count matrices and selected-lag MSM analysis with commands shaped like:")
    lines.append(f"  python markov.py --beta {beta:.3f} --h {h:.3f} --rc {rc}")
    lines.append(f"  python markov_analyse.py --beta {beta:.3f} --h {h:.3f} --rc {rc}")
    return "\n".join(lines)


def _load_selected_record(msm_path: Path, count_path: Path, beta: float, h: float, rc: str) -> dict[str, float]:
    if msm_path.exists():
        data = np.load(str(msm_path), allow_pickle=True)
        if "J_central" in data and "m" in data:
            selected = np.asarray(data["lag_is_selected"], dtype=bool) if "lag_is_selected" in data else None
            idx = int(np.where(selected)[0][0]) if selected is not None and np.any(selected) else 0
            return {
                "m": int(np.asarray(data["m"], dtype=int).ravel()[idx]),
                "tau": float(np.asarray(data["tau"], dtype=float).ravel()[idx]) if "tau" in data else float(np.asarray(data["m"], dtype=int).ravel()[idx]),
                "J_full": float(np.asarray(data["J_central"], dtype=float).ravel()[idx]),
            }
        if "selected_m" in data and "nucleation_rate" in data:
            m = int(_as_scalar(data["selected_m"], dtype=int))
            return {"m": m, "tau": float(m), "J_full": float(_as_scalar(data["nucleation_rate"]))}
        raise ValueError(f"{msm_path} is missing selected-lag MSM rate fields")

    records = analyse_one(beta=beta, h=h, rc=rc, n_boot=1, rng_seed=12345, verbose=False, c_matrix_in=str(count_path))
    selected = next((record for record in records if record.get("lag_is_selected", False)), records[0])
    return {"m": int(selected["m"]), "tau": float(selected["tau"]), "J_full": float(selected["J_central"])}


def _compute_full_rate(C: np.ndarray, tau: float) -> float:
    T = counts_to_transition_matrices([1], {1: C})[1]
    A_states = np.array([0])
    B_states = np.array([T.shape[0] - 1])
    mfpt = mfpt_A_to_B(T, tau, A_states, B_states)
    return float((1.0 / mfpt) / (64 * 64)) if np.isfinite(mfpt) and mfpt > 0.0 else np.nan


def _load_or_compute(
    data_dir: Path,
    beta: float,
    h: float,
    rc: str,
    sample_counts: list[int],
    n_boot: int,
    seed: int,
    reuse_cache: bool,
) -> dict[str, np.ndarray | float | int]:
    cache_path = data_dir / f"subsampling_analysis_{beta:.3f}_{h:.3f}_{rc}.npz"
    if reuse_cache and cache_path.exists():
        cached = np.load(str(cache_path), allow_pickle=True)
        return {key: cached[key] for key in cached.files}

    count_path = data_dir / f"C_matrices_{beta:.3f}_{h:.3f}_{rc}.npz"
    msm_path = data_dir / f"msm_analysis_{beta:.3f}_{h:.3f}_{rc}.npz"
    legacy_count_path = data_dir / f"C_matrices_{beta:.3f}_{h:.3f}.npz"
    if not count_path.exists() and not (rc == "cnn" and legacy_count_path.exists()):
        raise FileNotFoundError(_missing_message([count_path], beta, h, rc))
    actual_count_path = legacy_count_path if rc == "cnn" and not count_path.exists() else count_path

    _, C_dict = load_count_matrices(beta, h, rc=rc, c_matrix_in=str(actual_count_path))
    selected = _load_selected_record(msm_path, actual_count_path, beta, h, rc)
    best_m = int(selected["m"])
    if best_m not in C_dict:
        raise ValueError(f"Selected lag m={best_m} from {msm_path} is not present in {actual_count_path}")

    C_best = np.asarray(C_dict[best_m], dtype=float)
    tau = float(selected["tau"])
    A_states = np.array([0])
    B_states = np.array([C_best.shape[0] - 1])

    results = subsampling_rate_analysis(
        C_best=C_best,
        tau=tau,
        A_states=A_states,
        B_states=B_states,
        sample_counts=sample_counts,
        n_boot=n_boot,
        rng_seed=seed,
        verbose=False,
    )
    save_subsampling_analysis_npz(beta, h, rc, best_m, results, cache_path)

    full_rate = float(selected["J_full"])
    if not np.isfinite(full_rate) or full_rate <= 0.0:
        full_rate = _compute_full_rate(C_best, tau)

    updated = dict(results)
    updated.update({"beta": beta, "h": h, "rc": rc, "best_m": best_m, "J_full": full_rate})
    with np.load(str(cache_path), allow_pickle=True) as cached:
        existing = {key: cached[key] for key in cached.files}
    np.savez(str(cache_path), **existing, J_full=np.float64(full_rate), n_boot=np.int32(n_boot), rng_seed=np.int32(seed))
    return updated


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Plot supplemental MSM rate convergence under subset bootstrap resampling."
    )
    parser.add_argument(
        "--condition",
        action="append",
        type=_parse_condition,
        help="Override/add representative condition as regime:beta:h, e.g. fast:0.550:0.093",
    )
    parser.add_argument("--data-dir", default="data", help="Directory containing C_matrices_*.npz and MSM files")
    parser.add_argument("--out", default="supplemental_subsampling_convergence.svg", help="Output filename or path")
    parser.add_argument("--reference", choices=["full", "brute"], default="full", help="Rate ratio denominator")
    parser.add_argument("--n-boot", type=int, default=200, help="Subset-bootstrap repeats")
    parser.add_argument("--seed", type=int, default=12345, help="RNG seed")
    parser.add_argument("--reuse-cache", action="store_true", help="Reuse existing data/subsampling_analysis_*.npz files")
    parser.add_argument("--sample-counts", type=_parse_sample_counts, default=DEFAULT_SAMPLE_COUNTS)
    parser.add_argument("--figsize", type=float, nargs=2, default=(12.0, 4.0), metavar=("W", "H"))
    args = parser.parse_args()

    config = load_config("config.yaml")
    data_dir = Path(args.data_dir)
    if not data_dir.exists():
        example_beta, example_h = DEFAULT_CONDITIONS["intermediate"]
        raise SystemExit(_missing_message([data_dir], example_beta, example_h, "cnn"))

    conditions = DEFAULT_CONDITIONS.copy()
    if args.condition:
        conditions = {regime: (beta, h) for regime, beta, h in args.condition}

    fig, axes = plt.subplots(1, len(conditions), figsize=(float(args.figsize[0]), float(args.figsize[1])), sharey=True)
    axes = np.atleast_1d(axes)

    for ax, (regime, (beta, h)) in zip(axes, conditions.items()):
        for rc in ("cnn", "lcs"):
            analysis = _load_or_compute(
                data_dir=data_dir,
                beta=float(beta),
                h=float(h),
                rc=rc,
                sample_counts=list(args.sample_counts),
                n_boot=int(args.n_boot),
                seed=int(args.seed),
                reuse_cache=bool(args.reuse_cache),
            )
            sample_counts = np.asarray(analysis["sample_counts"], dtype=float)
            rates = np.asarray(analysis["rates"], dtype=float)
            ci_low = np.asarray(analysis["rate_ci_low"], dtype=float)
            ci_high = np.asarray(analysis["rate_ci_high"], dtype=float)

            if args.reference == "full":
                reference_rate = float(np.asarray(analysis["J_full"]).ravel()[0]) if "J_full" in analysis else float(rates[-1])
            else:
                brute_path = data_dir / f"nucleation_{beta:.3f}_{h:.3f}.npz"
                if not brute_path.exists():
                    raise FileNotFoundError(_missing_message([brute_path], float(beta), float(h), rc))
                reference_rate = float(load_brute_rate(brute_path)["rate"])

            if not np.isfinite(reference_rate) or reference_rate <= 0.0:
                raise ValueError(f"Invalid {args.reference} reference rate for beta={beta:.3f}, h={h:.3f}, rc={rc}")

            style = RC_STYLES[rc]
            ratio = rates / reference_rate
            ratio_low = ci_low / reference_rate
            ratio_high = ci_high / reference_rate
            ax.plot(
                sample_counts,
                ratio,
                marker=style["marker"],
                color=style["color"],
                linewidth=1.8,
                markersize=5,
                label=style["label"],
                zorder=3,
            )
            ax.fill_between(sample_counts, ratio_low, ratio_high, color=style["color"], alpha=0.16, linewidth=0)

        ax.axhline(1.0, color="black", linewidth=1.1, alpha=0.75)
        ax.set_xscale("log", base=2)
        ax.set_title(f"{regime.capitalize()}\n$\\beta={beta:.3f}, h={h:.3f}$")
        ax.set_xlabel("Transitions per MSM row")
        ax.grid(True, which="both", alpha=0.2)

    axes[0].set_ylabel(r"$J_\mathrm{subset}/J_\mathrm{full}$" if args.reference == "full" else r"$J_\mathrm{subset}/J_\mathrm{BF}$")
    handles = []
    labels = []
    for ax in axes:
        ax_handles, ax_labels = ax.get_legend_handles_labels()
        for handle, label in zip(ax_handles, ax_labels):
            if label not in labels:
                handles.append(handle)
                labels.append(label)
    if handles:
        fig.legend(handles, labels, loc="upper center", ncol=2, bbox_to_anchor=(0.5, 1.04), fontsize=FONT_SIZE * 0.9)
    fig.tight_layout()

    out = Path(args.out)
    if out.parent == Path("."):
        out = Path(config.paths.plot_dir) / out
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved supplemental subsampling-convergence plot to {out}")


if __name__ == "__main__":
    main()
