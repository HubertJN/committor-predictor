"""Figure transition_path_time: transition path time against the selected MSM lags.

data/transition_paths.npz holds, for a few conditions, the transition path
times t_TP measured on swarms of brute-force trajectories started in the parent
phase: for each trajectory that nucleates, the interval between its last record
with LGCS in the parent basin and its first record with LGCS >= 0.5 L^2
({tag}__t_tp_physical), or with LGCS at the stable bound of the LGCS MSM
({tag}__t_tp_to_lgcs_bound). The swarms are run and measured outside this
repository.

The figure has one histogram of t_TP per condition, with its median and the lag
selected for each coordinate's MSM (output/msm/rates.csv). Also writes
output/tables/transition_path_time.csv: the medians, the nucleation time t_BF
and, per coordinate, the selected lag and its ratios to the median t_TP (to the
LGCS bound) and to t_BF.

Example:
    python scripts/figures/transition_path_time.py
"""

import argparse

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from committor import conditions, paths, plotting

LINESTYLES = (":", "-.", (0, (3, 1, 1, 1)), (0, (5, 1)), (0, (1, 1)))


def load_swarms():
    """t_TP of every condition in the swarm file.

    Returns
    -------
    list of dict with tag, t_tp and t_tp_bound
    """
    with np.load(paths.transition_paths_file(), allow_pickle=True) as d:
        tags = [conditions.tag(beta, h) for beta, h in zip(d["keys_beta"], d["keys_h"])]
        return [{"tag": tag, "t_tp": d[f"{tag}__t_tp_physical"],
                 "t_tp_bound": d[f"{tag}__t_tp_to_lgcs_bound"]} for tag in tags]


def summarise(swarms, rates, names):
    """One row per condition; see the module docstring."""
    rows = []
    for s in swarms:
        cond = rates[rates["tag"] == s["tag"]].set_index("coordinate")
        t_bf, bound = cond["t_bf"].iloc[0], float(np.median(s["t_tp_bound"]))
        row = {"beta": cond["beta"].iloc[0], "h": cond["h"].iloc[0],
               "regime": cond["regime"].iloc[0], "t_bf": t_bf, "n_nucleated": s["t_tp"].size,
               "t_tp_median": np.median(s["t_tp"]), "t_tp_p90": np.quantile(s["t_tp"], 0.9),
               "t_tp_median_to_lgcs_bound": bound}
        for name in names:
            lag = cond["lag"].get(name, np.nan)
            row.update({f"lag_{name}": lag, f"lag_over_t_tp_{name}": lag / bound,
                        f"lag_over_t_bf_{name}": lag / t_bf})
        rows.append(row)
    return pd.DataFrame(rows)


def plot(swarms, table, names):
    fig, axes = plt.subplots(1, len(swarms), figsize=(4.6 * len(swarms), 3.8))
    for ax, s, row in zip(np.atleast_1d(axes), swarms, table.itertuples()):
        median = np.median(s["t_tp"])
        ax.hist(s["t_tp"], bins=40, color=plotting.REGIME_COLORS[row.regime], alpha=0.75,
                edgecolor="black", lw=0.4)
        ax.axvline(median, color="black", ls="--", lw=1.5, label=f"median {median:.0f}")
        for name, linestyle in zip(names, LINESTYLES):
            lag = getattr(row, f"lag_{name}")
            if np.isfinite(lag):
                ax.axvline(lag, color=plotting.STYLES[name]["color"], ls=linestyle, lw=1.6,
                           label=f"{plotting.STYLES[name]['label']} lag {lag:.0f}")
        ax.set_title(rf"$\beta={row.beta:.3f}$, $h={row.h:.3f}$ ({row.regime})")
        ax.set_xlabel("transition path time / MC sweeps")
        ax.legend(frameon=False, fontsize=8)
        ax.grid(alpha=0.2)
    np.atleast_1d(axes)[0].set_ylabel("count")
    fig.tight_layout()
    return fig


def main():
    argparse.ArgumentParser(description=__doc__,
                            formatter_class=argparse.RawDescriptionHelpFormatter).parse_args()
    plotting.set_style()
    rates = plotting.load_rates()
    names = plotting.coordinates_in(rates)
    swarms = [s for s in load_swarms() if s["tag"] in set(rates["tag"])]
    table = summarise(swarms, rates, names)
    out = paths.OUTPUT / "tables" / "transition_path_time.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(out, index=False, float_format="%.6g")
    print(table[["beta", "h", "t_tp_median", "t_tp_median_to_lgcs_bound", "t_bf"]
                + [f"lag_{name}" for name in names]].to_string(index=False))
    print(out)
    plotting.save(plot(swarms, table, names), "transition_path_time")


if __name__ == "__main__":
    main()
