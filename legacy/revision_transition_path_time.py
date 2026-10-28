#!/usr/bin/env python
"""Measure the transition path time and compare it with the MSM lag time.

Referee 1 asks whether the lag time used in the kinetic model is physically
meaningful, which requires knowing how long a trajectory actually takes to cross
from the parent basin to the stable phase once it commits.

A nucleation swarm records the largest-cluster history of every trajectory; for
each one that nucleates, the transition path time is the interval between its
last exit from the parent basin and its first entry into the stable basin. The
lag each MSM actually used is read from its analysis file for comparison.
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")

import matplotlib.pyplot as plt
import numpy as np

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

REGIME_COLORS = {"fast": "#D62728", "intermediate": "#2CA02C", "slow": "#1F77B4"}


def load_basins(csv_path: Path, beta: float, h: float) -> tuple[float, float]:
    table = np.atleast_1d(np.genfromtxt(str(csv_path), delimiter=",", names=True))
    mask = np.isclose(table["beta"], beta, atol=5e-4) & np.isclose(table["h"], h, atol=5e-4)
    if not np.any(mask):
        raise ValueError(f"No basin bounds for beta={beta}, h={h}")
    row = table[mask][0]
    return float(row["dn"]), float(row["up"])


def brute_force_paths(beta: float, h: float, L: int, ngrids: int, nsweeps: int,
                      grid_output_int: int, up_threshold: float) -> np.ndarray:
    """Largest-cluster history of every trajectory, shape (n_samples, ngrids)."""
    import gasp

    gasp.run_nucleation_swarm(
        int(L), int(ngrids), int(nsweeps), float(beta), float(h),
        cv="largest_cluster",
        up_threshold=float(up_threshold),
        # Only used to decide which grids are retained, and none are kept here,
        # but gasp rejects a magnitude below 2 for cluster-size CVs.
        dn_threshold=2.0,
        grid_output_int=int(grid_output_int),
        mag_output_int=int(grid_output_int),
        keep_grids=False,
        gpu_method=2,
        outname="None",
    )
    return np.asarray(gasp.largest_cluster, dtype=np.float32)


def transition_path_times(history: np.ndarray, q_a: float, q_b: float,
                          grid_output_int: int) -> dict:
    """Interval between last exit from A and first entry into B, per trajectory."""
    n_samples, ngrids = history.shape
    times, first_b, last_a = [], [], []

    for g in range(ngrids):
        series = history[:, g]
        reached = np.flatnonzero(series >= q_b)
        if reached.size == 0:
            continue
        idx_b = int(reached[0])

        in_a = np.flatnonzero(series[:idx_b] <= q_a)
        if in_a.size == 0:
            continue
        idx_a = int(in_a[-1])

        times.append((idx_b - idx_a) * grid_output_int)
        first_b.append(idx_b * grid_output_int)
        last_a.append(idx_a * grid_output_int)

    times = np.asarray(times, dtype=float)
    return {
        "t_tp": times,
        "first_b": np.asarray(first_b, dtype=float),
        "last_a": np.asarray(last_a, dtype=float),
        "n_nucleated": int(times.size),
        "n_grids": int(ngrids),
    }


def selected_lag(data_dir: Path, beta: float, h: float, rc: str) -> float | None:
    """Lag the implied-timescale criterion chose for this coordinate's MSM."""
    path = data_dir / f"msm_analysis_{beta:.3f}_{h:.3f}_{rc}.npz"
    if not path.exists():
        return None
    with np.load(str(path), allow_pickle=True) as data:
        return float(np.asarray(data["selected_m"]).ravel()[0])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--conditions", nargs="+",
                        default=["0.550,0.093,fast", "0.550,0.070,intermediate",
                                 "0.550,0.058,slow"],
                        help="beta,h,regime triples to simulate")
    parser.add_argument("--data-dir", default="data")
    parser.add_argument("--out-dir", default="figures")
    parser.add_argument("--basin-csv", default="h_beta_dn_up.csv")
    parser.add_argument("--L", type=int, default=64)
    parser.add_argument("--stable-basin", type=float, default=2048.0,
                        help="LGCS defining the stable phase (0.5 L^2 in the manuscript)")
    parser.add_argument("--sweeps-factor", type=float, default=4.0,
                        help="Run length as a multiple of the brute-force nucleation time")
    parser.add_argument("--max-samples", type=int, default=12_000_000,
                        help="Cap on n_samples * ngrids, to bound host memory")
    parser.add_argument("--ngrids", type=int, default=1024)
    parser.add_argument("--rebuild", action="store_true")
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    cache_path = out_dir / "revision_tpt_data.npz"
    data_dir = Path(args.data_dir)

    if args.rebuild or not cache_path.exists():
        payload: dict[str, np.ndarray] = {}
        keys = []

        for item in args.conditions:
            beta_str, h_str, regime = item.split(",")
            beta, h = float(beta_str), float(h_str)
            stem = f"{beta:.3f}_{h:.3f}"

            with np.load(str(data_dir / f"nucleation_{stem}.npz"), allow_pickle=True) as data:
                t_bf = 1.0 / float(np.asarray(data["lambda_hat"]).ravel()[0])

            nsweeps = int(args.sweeps_factor * t_bf)
            ngrids = args.ngrids
            # Resolve the crossing finely while keeping the recorded history
            # inside the memory cap.
            grid_output_int = max(2, int(np.ceil(nsweeps * ngrids / args.max_samples)))
            grid_output_int = int(2 ** np.ceil(np.log2(grid_output_int)))

            print(f"\n=== beta={beta:.3f} h={h:.3f} ({regime}) ===")
            print(f"  t_BF={t_bf:,.0f} sweeps -> nsweeps={nsweeps:,}, "
                  f"ngrids={ngrids}, grid_output_int={grid_output_int}")

            history = brute_force_paths(
                beta, h, args.L, ngrids, nsweeps, grid_output_int, args.stable_basin
            )
            print(f"  recorded history {history.shape}")

            q_a, q_b_lgcs = load_basins(Path(args.basin_csv), beta, h)
            physical = transition_path_times(history, q_a, args.stable_basin, grid_output_int)
            to_lgcs_bound = transition_path_times(history, q_a, q_b_lgcs, grid_output_int)
            del history

            print(f"  nucleated {physical['n_nucleated']}/{ngrids};"
                  f" t_TP (to 0.5L^2) mean {physical['t_tp'].mean():.0f} sweeps,"
                  f" median {np.median(physical['t_tp']):.0f}")
            print(f"  t_TP (to LGCS stable bound {q_b_lgcs:.0f}) mean"
                  f" {to_lgcs_bound['t_tp'].mean():.0f} sweeps,"
                  f" median {np.median(to_lgcs_bound['t_tp']):.0f}")

            payload[f"{stem}__t_tp_physical"] = physical["t_tp"]
            payload[f"{stem}__t_tp_to_lgcs_bound"] = to_lgcs_bound["t_tp"]
            payload[f"{stem}__first_b"] = physical["first_b"]
            payload[f"{stem}__meta"] = np.array(
                [t_bf, nsweeps, ngrids, grid_output_int, q_a, q_b_lgcs,
                 physical["n_nucleated"]], dtype=float
            )
            keys.append((beta, h, regime))

        payload["keys_beta"] = np.array([k[0] for k in keys], dtype=float)
        payload["keys_h"] = np.array([k[1] for k in keys], dtype=float)
        payload["keys_regime"] = np.array([k[2] for k in keys], dtype="<U12")
        np.savez(str(cache_path), **payload)
        print(f"\nWrote {cache_path}")

    cache = dict(np.load(str(cache_path), allow_pickle=True))
    plot_and_report(cache, data_dir, out_dir)


def plot_and_report(cache, data_dir: Path, out_dir: Path) -> None:
    betas = cache["keys_beta"]
    hs = cache["keys_h"]
    regimes = cache["keys_regime"]

    fig, axes = plt.subplots(1, len(betas), figsize=(4.6 * len(betas), 3.8), sharey=False)
    axes = np.atleast_1d(axes)

    rcs = ("cnn", "lcs", "fk")
    rows = [["beta", "h", "regime", "t_BF", "n_nucleated",
             "tTP_median", "tTP_mean", "tTP_p90", "tTP_median_to_lgcs_bound"]
            + [f"lag_{rc}" for rc in rcs]
            + [f"lag_over_tTP_to_lgcs_bound_{rc}" for rc in rcs]
            + [f"lag_over_tBF_{rc}" for rc in rcs]]

    print("\nTransition path time against the lag times actually used")
    print(f"{'beta':>6}{'h':>7}{'regime':>14}{'t_TP med':>10}{'t_TP p90':>10}"
          f"{'t_BF':>10}{'lag NN':>8}{'lag LGCS':>10}{'lag FK':>8}")

    for ax, beta, h, regime in zip(axes, betas, hs, regimes):
        stem = f"{beta:.3f}_{h:.3f}"
        t_tp = cache[f"{stem}__t_tp_physical"]
        t_tp_bound = cache[f"{stem}__t_tp_to_lgcs_bound"]
        meta = cache[f"{stem}__meta"]
        t_bf, n_nuc = meta[0], int(meta[6])

        ax.hist(t_tp, bins=40, color=REGIME_COLORS[str(regime)], alpha=0.75,
                edgecolor="black", lw=0.4)
        ax.axvline(np.median(t_tp), color="black", ls="--", lw=1.5,
                   label=f"median {np.median(t_tp):.0f}")

        lags = {}
        for rc, style in zip(rcs, (":", "-.", (0, (3, 1, 1, 1)))):
            lag = selected_lag(data_dir, float(beta), float(h), rc)
            if lag is None:
                continue
            lags[rc] = lag
            ax.axvline(lag, color="0.35", ls=style, lw=1.4, label=f"{rc} lag {lag:.0f}")

        ax.set_title(rf"$\beta={beta:.3f}$, $h={h:.3f}$ ({regime})")
        ax.set_xlabel("transition path time / MC sweeps")
        ax.legend(frameon=False, fontsize=8)
        ax.grid(alpha=0.2)

        print(f"{beta:>6.3f}{h:>7.3f}{str(regime):>14}{np.median(t_tp):>10.0f}"
              f"{np.quantile(t_tp, 0.9):>10.0f}{t_bf:>10,.0f}"
              f"{lags.get('cnn', np.nan):>8.0f}{lags.get('lcs', np.nan):>10.0f}"
              f"{lags.get('fk', np.nan):>8.0f}")

        median_bound = float(np.median(t_tp_bound))
        rows.append([f"{beta:.3f}", f"{h:.3f}", str(regime), f"{t_bf:.6g}", str(n_nuc),
                     f"{np.median(t_tp):.6g}", f"{t_tp.mean():.6g}",
                     f"{np.quantile(t_tp, 0.9):.6g}", f"{median_bound:.6g}"]
                    + [f"{lags.get(rc, np.nan):.0f}" for rc in rcs]
                    + [f"{lags.get(rc, np.nan) / median_bound:.4g}" for rc in rcs]
                    + [f"{lags.get(rc, np.nan) / t_bf:.4g}" for rc in rcs])

    axes[0].set_ylabel("count")
    fig.tight_layout()
    fig.savefig(out_dir / "revision_transition_path_time.svg", bbox_inches="tight")
    plt.close(fig)
    print(f"\nWrote {out_dir / 'revision_transition_path_time.svg'}")

    (out_dir / "revision_tpt_summary.csv").write_text(
        "\n".join(",".join(r) for r in rows) + "\n"
    )
    print(f"Wrote {out_dir / 'revision_tpt_summary.csv'}")


if __name__ == "__main__":
    main()
