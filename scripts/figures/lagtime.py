"""Figures its_vs_lag and rate_vs_lag: implied timescale and rate against lag.

For every condition and coordinate in output/msm/rates.csv, the slowest implied
timescale t_1 and the MSM rate J at every stored lag (output/msm/msm_*.npz),
relative to the brute-force nucleation time t_BF = 1 / lambda and rate J_BF.
One panel per coordinate, one line per condition, coloured by regime.

Also writes output/tables/lagtime.csv, one row per condition and coordinate:
    deficit_short   t_BF / t_1 at the shortest lag
    ratio_short     J / J_BF at the shortest lag
    its_max_frac    max over lags of t_1 / t_BF
    lag_first_its_within   first lag with |t_1 / t_BF - 1| <= --its-tol
    lag_first_rate_within  first lag with |J / J_BF - 1| <= --rate-tol
"First" means first reached, not sustained: at the longest lags the count
matrices run out of statistics and both quantities drift away again.

Example:
    python scripts/figures/lagtime.py
"""

import argparse

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from committor import paths, plotting

ITS_TOL = 0.2
RATE_TOL = 0.25


def per_lag(rates):
    """Lags, t_1 / t_BF and J / J_BF of every row of the rates table.

    Returns
    -------
    list of dict with tag, regime, coordinate, lags, its, rate
    """
    out = []
    for r in rates.itertuples():
        msm = plotting.load_msm(r.tag, r.coordinate)
        out.append({"tag": r.tag, "regime": r.regime, "coordinate": r.coordinate,
                    "lags": msm["lags"].astype(float), "its": msm["timescales"][:, 0] / r.t_bf,
                    "rate": msm["rate"] / r.rate_bf})
    return out


def first_lag(lags, within):
    """Smallest lag at which `within` holds (NaN if never)."""
    hits = np.flatnonzero(within)
    return float(lags[hits[0]]) if hits.size else np.nan


def summarise(curves, its_tol, rate_tol):
    """The lagtime.csv table; see the module docstring."""
    rows = []
    for c in curves:
        lags, its, rate = c["lags"], c["its"], c["rate"]
        finite = np.isfinite(its)
        with np.errstate(invalid="ignore", divide="ignore"):
            rows.append({
                "tag": c["tag"], "regime": c["regime"], "coordinate": c["coordinate"],
                "deficit_short": 1.0 / its[0] if finite[0] and its[0] > 0 else np.nan,
                "ratio_short": rate[0],
                "its_max_frac": its[finite].max() if finite.any() else np.nan,
                "lag_first_its_within": first_lag(lags, np.abs(its - 1.0) <= its_tol),
                "lag_first_rate_within": first_lag(lags, np.abs(rate - 1.0) <= rate_tol),
            })
    return pd.DataFrame(rows)


def plot_ratio(curves, names, quantity):
    """One panel per coordinate: t_1 / t_BF (quantity 'its') or J / J_BF ('rate') against lag."""
    fig, axes = plt.subplots(1, len(names), figsize=(3.6 * len(names), 4.0), sharey=True)
    axes = np.atleast_1d(axes)
    for ax, name in zip(axes, names):
        for c in curves:
            if c["coordinate"] != name:
                continue
            y = np.where(np.isfinite(c[quantity]) & (c[quantity] > 0), c[quantity], np.nan)
            ax.plot(c["lags"], y, marker="o", ms=3, lw=1.1,
                    color=plotting.REGIME_COLORS[c["regime"]], alpha=0.65)
        ax.axhline(1.0, color="0.3", ls="--", lw=1.2, zorder=1)
        ax.set_xscale("log", base=2)
        ax.set_yscale("log")
        # a lag too short for any trajectory to reach B gives a rate of zero: off the axis
        ax.set_ylim(bottom=max(ax.get_ylim()[0], 1e-3))
        ax.set_xlabel(r"Lag time $\tau$ / MC sweeps")
        ax.set_title(plotting.STYLES[name]["label"])
        ax.grid(True, which="both", alpha=0.2)
    axes[0].set_ylabel(r"$t_1(\tau)\,/\,t_\mathrm{BF}$" if quantity == "its"
                       else r"$J_\mathrm{MSM}(\tau)\,/\,J_\mathrm{BF}$")
    handles = [plt.Line2D([], [], color=c, marker="o", ms=4, lw=1.2, label=regime)
               for regime, c in plotting.REGIME_COLORS.items()]
    axes[-1].legend(handles=handles, frameon=False, loc="lower right")
    fig.tight_layout()
    return fig


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--its-tol", type=float, default=ITS_TOL)
    p.add_argument("--rate-tol", type=float, default=RATE_TOL)
    args = p.parse_args()
    plotting.set_style()

    rates = plotting.load_rates()
    names = plotting.coordinates_in(rates)
    curves = per_lag(rates)
    summary = summarise(curves, args.its_tol, args.rate_tol)
    out = paths.OUTPUT / "tables" / "lagtime.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    summary.to_csv(out, index=False, float_format="%.4g")

    medians = summary.groupby("coordinate", sort=False)[
        ["deficit_short", "ratio_short", "its_max_frac", "lag_first_rate_within"]].median()
    print(f"medians over {summary['tag'].nunique()} conditions:")
    print(medians.loc[names].to_string(float_format=lambda v: f"{v:.3g}"))
    print(out)
    plotting.save(plot_ratio(curves, names, "its"), "its_vs_lag")
    plotting.save(plot_ratio(curves, names, "rate"), "rate_vs_lag")


if __name__ == "__main__":
    main()
