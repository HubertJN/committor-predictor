#!/usr/bin/env python
"""Implied timescales and MSM rates as a function of lag time, for every condition.

Rebuilds the per-lag MSM diagnostics from the cached count matrices (no new
simulation) and compares them to the brute-force nucleation timescale. Answers
how far each coordinate's slowest implied timescale falls short of the reference
at the shortest lag, and the first lag at which each coordinate's timescale and
rate come within a tolerance of brute force.
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")

import matplotlib.pyplot as plt
import numpy as np
from deeptime.markov.msm import MarkovStateModel

from markov_deeptime import (
    available_count_lags,
    choose_coarse_graining,
    coarse_grain_first_n_states,
    count_to_transition,
    load_count_matrix,
)
from revision_rate_table import load_conditions

FONT_SIZE = 13
plt.rcParams.update(
    {
        "font.size": FONT_SIZE,
        "axes.titlesize": FONT_SIZE,
        "axes.labelsize": FONT_SIZE,
        "xtick.labelsize": FONT_SIZE * 0.85,
        "ytick.labelsize": FONT_SIZE * 0.85,
        "legend.fontsize": FONT_SIZE * 0.8,
        "font.family": "serif",
    }
)

RC_LABELS = {"cnn": r"$p_B$-NN", "lcs": "LGCS", "fk": "FK"}
REGIME_COLORS = {"fast": "#D62728", "intermediate": "#2CA02C", "slow": "#1F77B4"}
RETENTION_THRESHOLD = 0.5


def analyse_condition(beta: float, h: float, rc: str, L: int) -> dict:
    """Slowest implied timescale and MFPT rate at every cached lag."""
    lags = np.asarray(available_count_lags(beta, h, rc), dtype=int)
    its = np.full(lags.size, np.nan)
    rates = np.full(lags.size, np.nan)

    for i, lag in enumerate(lags):
        counts_raw = load_count_matrix(beta, h, rc, int(lag))
        coarse = choose_coarse_graining(counts_raw, retention_threshold=RETENTION_THRESHOLD)
        counts = coarse_grain_first_n_states(counts_raw, coarse["n_combine"])
        transition = count_to_transition(counts, normalize_rows=True)
        msm = MarkovStateModel(transition_matrix=transition, lagtime=int(lag), reversible=False)

        its[i] = float(msm.timescales()[0])
        rates[i] = 1.0 / msm.mfpt(0, transition.shape[0] - 1) / (L * L)

    return {"lags": lags, "its": its, "rates": rates}


def reference_timescale(data_dir: Path, beta: float, h: float) -> tuple[float, float]:
    """Brute-force mean nucleation time in sweeps, and rate per spin."""
    with np.load(str(data_dir / f"nucleation_{beta:.3f}_{h:.3f}.npz"), allow_pickle=True) as data:
        lambda_hat = float(np.asarray(data["lambda_hat"]).ravel()[0])
        j_bf = float(np.asarray(data["rate_per_site"]).ravel()[0])
    return 1.0 / lambda_hat, j_bf


def build_cache(data_dir: Path, conditions, rcs, L: int) -> dict:
    payload: dict[str, np.ndarray] = {}
    keys = []
    for beta, h, regime in conditions:
        t_ref, j_bf = reference_timescale(data_dir, beta, h)
        keys.append((beta, h, regime, t_ref, j_bf))
        for rc in rcs:
            print(f"  beta={beta:.3f} h={h:.3f} rc={rc}")
            result = analyse_condition(beta, h, rc, L)
            stem = f"{beta:.3f}_{h:.3f}_{rc}"
            for name, value in result.items():
                payload[f"{stem}__{name}"] = value

    payload["keys_beta"] = np.array([k[0] for k in keys], dtype=float)
    payload["keys_h"] = np.array([k[1] for k in keys], dtype=float)
    payload["keys_regime"] = np.array([k[2] for k in keys], dtype="<U12")
    payload["keys_t_ref"] = np.array([k[3] for k in keys], dtype=float)
    payload["keys_J_bf"] = np.array([k[4] for k in keys], dtype=float)
    payload["rcs"] = np.array(list(rcs), dtype="<U8")
    return payload


def iter_conditions(cache):
    for beta, h, regime, t_ref, j_bf in zip(
        cache["keys_beta"], cache["keys_h"], cache["keys_regime"],
        cache["keys_t_ref"], cache["keys_J_bf"]
    ):
        yield float(beta), float(h), str(regime), float(t_ref), float(j_bf)


def get(cache, beta, h, rc, name):
    return cache[f"{beta:.3f}_{h:.3f}_{rc}__{name}"]


def plot_ratio_panels(cache, rcs, quantity: str, ylabel: str, out_path: Path, excluded) -> None:
    fig, axes = plt.subplots(1, len(rcs), figsize=(5.2 * len(rcs), 4.4), sharey=True)
    axes = np.atleast_1d(axes)

    for ax, rc in zip(axes, rcs):
        for beta, h, regime, t_ref, j_bf in iter_conditions(cache):
            if (round(beta, 3), round(h, 3)) in excluded:
                continue
            lags = get(cache, beta, h, rc, "lags")
            if quantity == "its":
                values = get(cache, beta, h, rc, "its") / t_ref
            else:
                values = get(cache, beta, h, rc, "rates") / j_bf
            ax.plot(lags, values, marker="o", ms=3, lw=1.1,
                    color=REGIME_COLORS[regime], alpha=0.65)

        ax.axhline(1.0, color="0.3", ls="--", lw=1.2, zorder=1)
        ax.set_xscale("log", base=2)
        ax.set_yscale("log")
        ax.set_xlabel(r"Lag time $\tau$ / MC sweeps")
        ax.set_title(RC_LABELS.get(rc, rc))
        ax.grid(True, which="both", alpha=0.2)

    axes[0].set_ylabel(ylabel)
    handles = [plt.Line2D([], [], color=c, marker="o", ms=4, lw=1.2, label=r)
               for r, c in REGIME_COLORS.items()]
    axes[-1].legend(handles=handles, frameon=False, loc="lower right")
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    print(f"Wrote {out_path}")


def first_crossing(lags: np.ndarray, within: np.ndarray) -> float:
    """Smallest lag at which the quantity first falls within tolerance.

    Not required to stay there: at the longest lags the count matrices run out
    of statistics and both coordinates drift away from the reference again, so a
    sustained criterion would mostly measure that tail.
    """
    hits = np.where(within)[0]
    return float(lags[hits[0]]) if hits.size else np.nan


def summarise(cache, rcs, excluded, out_path: Path, its_tol: float, rate_tol: float) -> None:
    columns = ["beta", "h", "regime", "t_ref"]
    for rc in rcs:
        columns += [f"deficit_short_{rc}", f"ratio_short_{rc}", f"its_max_frac_{rc}",
                    f"lag_first_its_within_{rc}", f"lag_first_rate_within_{rc}"]
    rows = [columns]
    deficits: dict[str, list[float]] = {rc: [] for rc in rcs}
    residual: dict[str, list[float]] = {rc: [] for rc in rcs}
    conv_its: dict[str, list[float]] = {rc: [] for rc in rcs}
    conv_rate: dict[str, list[float]] = {rc: [] for rc in rcs}
    short_by_regime: dict[tuple[str, str], list[tuple[float, float]]] = {}

    for beta, h, regime, t_ref, j_bf in iter_conditions(cache):
        row = [f"{beta:.3f}", f"{h:.3f}", regime, f"{t_ref:.6g}"]
        for rc in rcs:
            lags = get(cache, beta, h, rc, "lags")
            its = get(cache, beta, h, rc, "its")
            rates = get(cache, beta, h, rc, "rates")

            its_short = float(its[0])
            deficit = t_ref / its_short if its_short > 0 else np.nan

            with np.errstate(invalid="ignore"):
                lag_its = first_crossing(lags, np.abs(its / t_ref - 1.0) <= its_tol)
                lag_rate = first_crossing(lags, np.abs(rates / j_bf - 1.0) <= rate_tol)

            row += [
                f"{deficit:.4g}", f"{float(rates[0] / j_bf):.4g}",
                f"{float(np.nanmax(its) / t_ref):.4g}", f"{lag_its:.0f}", f"{lag_rate:.0f}",
            ]
            if (round(beta, 3), round(h, 3)) not in excluded:
                deficits[rc].append(deficit)
                residual[rc].append(float(np.nanmax(its) / t_ref))
                conv_its[rc].append(lag_its)
                conv_rate[rc].append(lag_rate)
                short_by_regime.setdefault((regime, rc), []).append(
                    (deficit, float(rates[0] / j_bf))
                )
        rows.append(row)

    out_path.write_text("\n".join(",".join(r) for r in rows) + "\n")
    print(f"Wrote {out_path}")

    def report(title: str, store: dict[str, list[float]], fmt: str) -> None:
        print(f"\n{title}")
        for rc in rcs:
            values = np.array(store[rc], dtype=float)
            values = values[np.isfinite(values)]
            if values.size == 0:
                print(f"  {RC_LABELS.get(rc, rc):10s} no converged conditions")
                continue
            print(
                f"  {RC_LABELS.get(rc, rc):10s} median {format(np.median(values), fmt)}"
                f"  range [{format(values.min(), fmt)}, {format(values.max(), fmt)}]"
                f"  (n={values.size})"
            )

    report(
        "Slowest implied timescale at the shortest lag (tau=8), as a deficit\n"
        "factor t_ref / t_1 (1 would mean no deficit):",
        deficits, "8.1f",
    )
    report("Best slowest implied timescale over all lags, as a fraction of t_BF:",
           residual, ".3f")
    report(
        f"Smallest lag at which t_1 first reaches within {its_tol:.0%} of t_BF:",
        conv_its, ".0f",
    )
    report(
        f"Smallest lag at which J first reaches within {rate_tol:.0%} of J_BF:",
        conv_rate, ".0f",
    )

    print("\nAt the shortest lag, by regime (medians): t_BF / t_1 and J / J_BF")
    print(f"{'regime':>13}{'n':>3}" + "".join(f"{RC_LABELS.get(rc, rc):>22}" for rc in rcs))
    for regime in ("fast", "intermediate", "slow"):
        cells, n = [], 0
        for rc in rcs:
            pairs = np.array(short_by_regime.get((regime, rc), []), dtype=float)
            n = len(pairs)
            if n:
                cells.append(f"{np.median(pairs[:, 0]):>10.3g} {np.median(pairs[:, 1]):>10.3g} ")
        print(f"{regime:>13}{n:>3}" + "".join(f"{c:>22}" for c in cells))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", default="data")
    parser.add_argument("--out-dir", default="figures")
    parser.add_argument("--regime-csv", default="h_beta_dn_up.csv")
    parser.add_argument("--rc", nargs="+", default=["cnn", "lcs", "fk"])
    parser.add_argument("--L", type=int, default=64)
    parser.add_argument("--rebuild", action="store_true", help="Recompute the cache")
    parser.add_argument("--its-tol", type=float, default=0.2,
                        help="Relative tolerance: the first lag with |t_1/t_BF - 1| <= its-tol is reported")
    parser.add_argument("--rate-tol", type=float, default=0.25,
                        help="Relative tolerance: the first lag with |J/J_BF - 1| <= rate-tol is reported")
    parser.add_argument("--exclude", nargs="*", default=["0.511,0.028"])
    args = parser.parse_args()

    excluded = set()
    for item in args.exclude:
        beta_str, h_str = item.split(",")
        excluded.add((round(float(beta_str), 3), round(float(h_str), 3)))

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    cache_path = out_dir / "revision_lagtime_data.npz"

    if args.rebuild or not cache_path.exists():
        print("Rebuilding lag-time cache from count matrices...")
        conditions = load_conditions(Path(args.regime_csv))
        payload = build_cache(Path(args.data_dir), conditions, args.rc, args.L)
        np.savez(str(cache_path), **payload)
        print(f"Wrote {cache_path}")

    cache = dict(np.load(str(cache_path), allow_pickle=True))

    plot_ratio_panels(
        cache, args.rc, "its",
        r"$t_1(\tau)\,/\,t_\mathrm{BF}$",
        out_dir / "revision_its_vs_lag.svg", excluded,
    )
    plot_ratio_panels(
        cache, args.rc, "rate",
        r"$J_\mathrm{MSM}(\tau)\,/\,J_\mathrm{BF}$",
        out_dir / "revision_rate_vs_lag.svg", excluded,
    )
    summarise(
        cache, args.rc, excluded, out_dir / "revision_lagtime_summary.csv",
        args.its_tol, args.rate_tol,
    )


if __name__ == "__main__":
    main()
