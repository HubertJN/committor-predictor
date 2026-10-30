"""Revision figure: transition path time against the MSM selected lags (referee R1.3).

For each condition, a swarm of brute-force trajectories started in the parent
phase records the LGCS every few sweeps. For each trajectory that nucleates,
the transition path time t_TP is the interval between its last frame with
LGCS <= q_A and its first frame with LGCS >= q_B. Two q_B are used: 0.5 L^2
(the physical stable phase) and the stable-basin bound of the LGCS MSM. The
figure has one histogram per condition, with the median t_TP and the lag
selected for each CV's MSM marked; the CSV has the medians and the ratios of
each selected lag to t_TP (to the LGCS bound) and to the mean nucleation time
t_BF = 1 / lambda_hat of the brute-force fit.

Swarm file
----------
The npz has keys_beta, keys_h, keys_regime (one entry per condition), and per
condition with stem tag = f"{beta:.3f}_{h:.3f}" either
  {tag}__t_tp_physical, {tag}__t_tp_to_lgcs_bound   t_TP already measured, and
  {tag}__meta  [t_BF, nsweeps, ngrids, record_interval, q_A, q_B_lgcs, n_nucleated]
as in revision_tpt_data.npz, the cache of the original script (the default), or
  {tag}__lgcs             (n_records, n_trajectories) LGCS history
  {tag}__record_interval  sweeps between records
from which t_TP is measured here with q_A and q_B from the LGCS MSM of
results/msm (written by scripts/run_msm.py). The swarms themselves are run in
GASP; this repo does not simulate.

--source selects where the lags and t_BF come from:
  published  msm_analysis_{tag}_{rc}.npz (selected_m) and nucleation_{tag}.npz
             of the original analysis, giving the draft figure and CSV;
  new        results/msm/msm_{tag}_{cv}.npz (selected_lag) and the GASP
             nucleation file; outputs get the suffix _new.

Example:
    python scripts/figures/transition_path_time.py
    python scripts/figures/transition_path_time.py --source new
"""

import argparse
import csv
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from committor import conditions, paths

L = 64
LEGACY_DIR = paths.GASP_DATA.parent / "committor-predictor"
DEFAULT_SWARMS = LEGACY_DIR / "figures" / "revision_tpt_data.npz"
CVS = ("cnn", "lgcs", "fk")
LEGACY_RC = {"cnn": "cnn", "lgcs": "lcs", "fk": "fk"}
LAG_STYLES = {"cnn": ":", "lgcs": "-.", "fk": (0, (3, 1, 1, 1))}
REGIME_COLORS = {"fast": "#D62728", "intermediate": "#2CA02C", "slow": "#1F77B4"}


def transition_path_times(history, q_A, q_B, record_interval):
    """Transition path time of every trajectory that reaches q_B.

    Parameters
    ----------
    history : numpy.ndarray, shape (n_records, n_trajectories)
        LGCS of each trajectory, one row per record.
    q_A, q_B : float
        Parent-basin bound (LGCS <= q_A) and stable-basin bound (LGCS >= q_B).
    record_interval : int
        Sweeps between records.

    Returns
    -------
    numpy.ndarray of float, shape (n_crossing,)
        Sweeps from the last record in A before the first record in B to that
        first record in B. Trajectories that never reach B, or reach it
        without a record in A before, are left out.
    """
    times = []
    for series in np.asarray(history).T:
        reached = np.flatnonzero(series >= q_B)
        if reached.size == 0:
            continue
        in_a = np.flatnonzero(series[:reached[0]] <= q_A)
        if in_a.size:
            times.append((reached[0] - in_a[-1]) * record_interval)
    return np.asarray(times, dtype=float)


def mean_nucleation_time(tag, source):
    """t_BF = 1 / lambda_hat (sweeps) from the brute-force nucleation file."""
    path = (LEGACY_DIR / "data" / f"nucleation_{tag}.npz" if source == "published"
            else paths.nucleation_file(tag))
    with np.load(path, allow_pickle=True) as d:
        return 1.0 / float(np.ravel(d["lambda_hat"])[0])


def selected_lags(tag, source):
    """{cv: selected lag} for each CV whose MSM file exists (None if no lag was selected)."""
    lags = {}
    for cv in CVS:
        if source == "published":
            path = LEGACY_DIR / "data" / f"msm_analysis_{tag}_{LEGACY_RC[cv]}.npz"
            key = "selected_m"
        else:
            path, key = paths.msm_file(tag, cv), "selected_lag"
        if not path.exists():
            continue
        with np.load(path, allow_pickle=True) as d:
            value = np.ravel(d[key])[0]
        lags[cv] = None if value is None else float(value)
    return lags


def load_swarms(path, source):
    """Per-condition t_TP arrays and metadata from a swarm file (see the module docstring).

    Returns
    -------
    list of dict with beta, h, regime, tag, t_tp, t_tp_bound, n_nucleated
    """
    out = []
    with np.load(path, allow_pickle=True) as d:
        for beta, h, regime in zip(d["keys_beta"], d["keys_h"], d["keys_regime"]):
            tag = conditions.tag(beta, h)
            if f"{tag}__t_tp_physical" in d:
                t_tp, t_tp_bound = d[f"{tag}__t_tp_physical"], d[f"{tag}__t_tp_to_lgcs_bound"]
                n_nucleated = int(d[f"{tag}__meta"][6])
            else:
                history = d[f"{tag}__lgcs"]
                interval = int(d[f"{tag}__record_interval"])
                with np.load(paths.msm_file(tag, "lgcs")) as m:
                    q_A, q_B = float(m["q_A"]), float(m["q_B"])
                t_tp = transition_path_times(history, q_A, 0.5 * L * L, interval)
                t_tp_bound = transition_path_times(history, q_A, q_B, interval)
                n_nucleated = t_tp.size
            out.append(dict(beta=float(beta), h=float(h), regime=str(regime), tag=tag,
                            t_tp=t_tp, t_tp_bound=t_tp_bound, n_nucleated=n_nucleated))
    return out


def summarise(swarms, source):
    """One CSV row per condition: t_TP statistics, selected lags and their ratios."""
    rows = []
    for s in swarms:
        t_bf = mean_nucleation_time(s["tag"], source)
        lags = selected_lags(s["tag"], source)
        median_bound = float(np.median(s["t_tp_bound"]))
        row = {"beta": f"{s['beta']:.3f}", "h": f"{s['h']:.3f}", "regime": s["regime"],
               "t_BF": f"{t_bf:.6g}", "n_nucleated": s["n_nucleated"],
               "tTP_median": f"{np.median(s['t_tp']):.6g}",
               "tTP_mean": f"{s['t_tp'].mean():.6g}",
               "tTP_p90": f"{np.quantile(s['t_tp'], 0.9):.6g}",
               "tTP_median_to_lgcs_bound": f"{median_bound:.6g}"}
        lag = {cv: np.nan if lags.get(cv) is None else lags[cv] for cv in CVS}
        row.update({f"lag_{cv}": f"{lag[cv]:.0f}" for cv in CVS})
        row.update({f"lag_over_tTP_to_lgcs_bound_{cv}": f"{lag[cv] / median_bound:.4g}"
                    for cv in CVS})
        row.update({f"lag_over_tBF_{cv}": f"{lag[cv] / t_bf:.4g}" for cv in CVS})
        rows.append(row)
    return rows


def plot(swarms, rows):
    fig, axes = plt.subplots(1, len(swarms), figsize=(4.6 * len(swarms), 3.8))
    axes = np.atleast_1d(axes)
    for ax, s, row in zip(axes, swarms, rows):
        median = np.median(s["t_tp"])
        ax.hist(s["t_tp"], bins=40, color=REGIME_COLORS[s["regime"]], alpha=0.75,
                edgecolor="black", lw=0.4)
        ax.axvline(median, color="black", ls="--", lw=1.5, label=f"median {median:.0f}")
        for cv in CVS:
            lag = float(row[f"lag_{cv}"])
            if np.isfinite(lag):
                ax.axvline(lag, color="0.35", ls=LAG_STYLES[cv], lw=1.4,
                           label=f"{cv} lag {lag:.0f}")
        ax.set_title(rf"$\beta={s['beta']:.3f}$, $h={s['h']:.3f}$ ({s['regime']})")
        ax.set_xlabel("transition path time / MC sweeps")
        ax.legend(frameon=False, fontsize=8)
        ax.grid(alpha=0.2)
    axes[0].set_ylabel("count")
    fig.tight_layout()
    return fig


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--swarms", type=Path, default=DEFAULT_SWARMS, help="swarm npz file")
    p.add_argument("--source", choices=("published", "new"), default="published",
                   help="published: original msm_analysis files; new: results/msm from run_msm.py")
    p.add_argument("--out-dir", type=Path, default=paths.figure_dir())
    args = p.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.size": 13, "axes.titlesize": 13, "axes.labelsize": 13,
                         "xtick.labelsize": 11.05, "ytick.labelsize": 11.05,
                         "legend.fontsize": 10.4, "font.family": "serif"})

    swarms = load_swarms(args.swarms, args.source)
    rows = summarise(swarms, args.source)

    print(f"{'beta':>6}{'h':>7}{'regime':>14}{'tTP med':>9}{'to q_B':>8}{'t_BF':>10}"
          + "".join(f"{'lag ' + cv:>10}" for cv in CVS))
    for r in rows:
        print(f"{r['beta']:>6}{r['h']:>7}{r['regime']:>14}{r['tTP_median']:>9}"
              f"{r['tTP_median_to_lgcs_bound']:>8}{float(r['t_BF']):>10,.0f}"
              + "".join(f"{r['lag_' + cv]:>10}" for cv in CVS))
    ratios = [float(r[f"lag_over_tTP_to_lgcs_bound_{cv}"]) for r in rows for cv in CVS]
    of_tbf = [float(r[f"lag_over_tBF_{cv}"]) for r in rows for cv in CVS]
    print(f"selected lag / t_TP (to LGCS bound): {np.nanmin(ratios):.3g}"
          f" to {np.nanmax(ratios):.3g}")
    print(f"selected lag / t_BF: at most {np.nanmax(of_tbf):.3g}")

    suffix = "_new" if args.source == "new" else ""
    fig = plot(swarms, rows)
    out = args.out_dir / f"transition_path_time{suffix}.svg"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    print(out)

    out = args.out_dir / f"transition_path_time{suffix}.csv"
    with open(out, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    print(out)


if __name__ == "__main__":
    main()
