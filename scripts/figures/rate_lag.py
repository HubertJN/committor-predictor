"""Figure rate_lag: the MSM rate against lag, and the lag each coordinate needs.

With x = lambda_BF tau = tau / t_BF, an MSM on an exact two-state coordinate jumps A -> B within
one lag with probability 1 - exp(-x), so its mean first passage time is
tau / (1 - exp(-x)) and its rate is

    J_MSM / J_BF = (1 - exp(-x)) / x                                  (the limit)

whatever the coordinate. The fall below 1 at long lags is therefore the
estimator's, not the coordinate's; a coordinate's own error is J_MSM / J_BF over
the limit.

(a) J_MSM(tau) / J_BF at every stored lag (output/msm/msm_*.npz) of every
    condition and coordinate against x (faint), with each coordinate's median
    in bins of a third of a decade of x (bold), the limit (dashed) and a band
    of the limit times / divided by 1 + --tol (grey).
(b) The shortest usable lag tau_min / t_BF against the committor residual
    sqrt(E Var[p_B | q]) of the test set (output/tables/fidelity.csv), one point
    per condition and coordinate. tau_min is the shortest stored lag from which
    |ln(J_MSM / J_BF / limit)| <= ln(1 + --tol) at that and every longer stored
    lag. Where that already holds at the shortest stored lag, tau_min is only an
    upper bound (censored in the table); it is drawn like the others.

Also writes output/tables/lag_needed.csv, one row per condition and coordinate:
    residual, t_bf, tau_min, x_min = tau_min / t_bf, censored
and prints the correlation of ln residual with ln x_min, overall and as the mean
within-condition Spearman correlation.

Example:
    python scripts/figures/rate_lag.py
"""

import argparse

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import FuncFormatter, NullFormatter

from committor import paths, plotting

TOL = 0.25


def limit(x):
    """J_MSM / J_BF at lag x = tau / t_BF of an MSM on an exact two-state coordinate."""
    return -np.expm1(-x) / x


def per_lag(rates):
    """x and J_MSM / J_BF at every stored lag of every row of the rates table."""
    out = []
    for r in rates.itertuples():
        msm = plotting.load_msm(r.tag, r.coordinate)
        lags = msm["lags"].astype(float)
        out.append(pd.DataFrame({"tag": r.tag, "regime": r.regime, "coordinate": r.coordinate,
                                 "t_bf": r.t_bf, "lag": lags, "x": lags / r.t_bf,
                                 "ratio": msm["rate"] / r.rate_bf}))
    return pd.concat(out, ignore_index=True)


def lag_needed(curves, residual, tol):
    """The lag_needed.csv table; see the module docstring."""
    rows = []
    for (tag, name), c in curves.groupby(["tag", "coordinate"], sort=False):
        c = c.sort_values("lag")
        with np.errstate(invalid="ignore", divide="ignore"):
            within = np.abs(np.log(c["ratio"] / limit(c["x"]))) <= np.log1p(tol)
        outside = np.flatnonzero(~within.to_numpy())
        first = 0 if outside.size == 0 else outside[-1] + 1
        tau_min = c["lag"].iloc[first] if first < len(c) else np.nan
        rows.append({"tag": tag, "regime": c["regime"].iloc[0], "coordinate": name,
                     "residual": residual[(tag, name)], "t_bf": c["t_bf"].iloc[0],
                     "tau_min": tau_min, "x_min": tau_min / c["t_bf"].iloc[0],
                     "censored": first == 0})
    return pd.DataFrame(rows)


def median_lag_inset(ax, needed, names):
    """Two-row table in the bottom left of ax: each coordinate and its median tau_min in sweeps."""
    medians = needed.groupby("coordinate")["tau_min"].median()
    labels = [plotting.STYLES[n]["label"].replace("Size + perimeter", "Size +\nperimeter")
              for n in names]
    table = ax.table(cellText=[labels, [f"{medians[n]:g}" for n in names]],
                     rowLabels=["", r"median $\tau_\mathrm{min}$ (sweeps)"],
                     cellLoc="center", rowLoc="right", edges="open",
                     bbox=[0.27, 0.03, 0.58, 0.17])
    table.auto_set_font_size(False)
    table.set_fontsize(plotting.FONT_SIZE * 0.65)
    for (row, col), cell in table.get_celld().items():
        if col >= 0:
            cell.get_text().set_color(plotting.STYLES[names[col]]["color"])
        if row == 0 and col >= 0:
            cell.get_text().set_fontweight("bold")


def plot(curves, needed, names, tol):
    fig, (a, b) = plt.subplots(1, 2, figsize=(12.5, 4.9), gridspec_kw={"width_ratios": [1.3, 1]})
    drawn = list(reversed(names))  # highest fidelity on top

    finite = curves[np.isfinite(curves["ratio"]) & (curves["ratio"] > 0)]
    xx = np.logspace(np.log10(finite["x"].min()) - 0.3, np.log10(finite["x"].max()) + 0.2, 300)
    a.fill_between(xx, limit(xx) / (1 + tol), limit(xx) * (1 + tol), color="0.88", lw=0,
                   zorder=0, label=f"within {tol:.0%} of the limit")
    a.plot(xx, limit(xx), "k--", lw=1.2, label=r"limit $(1-e^{-x})/x$")
    for name in drawn:
        c = finite[finite["coordinate"] == name]
        style = plotting.STYLES[name]
        a.plot(c["x"], c["ratio"], ".", color=style["color"], alpha=0.2, ms=4)
        xbin = 10.0 ** (np.round(np.log10(c["x"]) * 3) / 3)
        median = np.exp(np.log(c["ratio"]).groupby(xbin).median())
        a.plot(median.index, median.to_numpy(), "-", color=style["color"], lw=2,
               marker=style["marker"], ms=5, label=style["label"])
    a.set_xscale("log")
    a.set_yscale("log")
    # y range from the medians and the limit: a few single points at lag 1 lie far
    # outside it (down to 1e-13) and are left off the axes
    medians = np.exp(np.log(finite["ratio"]).groupby(
        [finite["coordinate"], 10.0 ** (np.round(np.log10(finite["x"]) * 3) / 3)]).median())
    a.set_ylim(min(medians.min(), limit(xx.max())) / 3, medians.max() * 3)
    a.set_xlabel(r"lag in units of the nucleation time, $x = \lambda_\mathrm{BF}\tau$")
    a.set_ylabel(r"$J_\mathrm{MSM}(\tau) / J_\mathrm{BF}$")
    a.set_title("(a)")
    handles, labels = a.get_legend_handles_labels()
    order = [labels.index(plotting.STYLES[n]["label"]) for n in names] + [1, 0]
    a.legend([handles[i] for i in order], [labels[i] for i in order], frameon=False,
             fontsize=plotting.FONT_SIZE * 0.7)
    median_lag_inset(a, needed, names)

    for name in drawn:
        n = needed[needed["coordinate"] == name]
        style = plotting.STYLES[name]
        b.plot(n["residual"], n["x_min"], style["marker"], color=style["color"], ms=6,
               alpha=0.85, label=style["label"])
    b.set_xscale("log")
    b.set_yscale("log")
    b.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
    b.xaxis.set_minor_formatter(NullFormatter())
    b.set_xticks([0.02, 0.03, 0.05, 0.1])
    b.set_xlabel(r"committor residual $\sigma_\mathrm{res}$")
    b.set_ylabel(r"shortest usable lag, $\lambda_\mathrm{BF}\tau_\mathrm{min}$")
    b.set_title("(b)")
    handles, labels = b.get_legend_handles_labels()
    b.legend(handles[::-1], labels[::-1], frameon=False, fontsize=plotting.FONT_SIZE * 0.7,
             loc="upper left")
    fig.tight_layout()
    return fig


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--tol", type=float, default=TOL)
    args = p.parse_args()
    plotting.set_style()

    rates = plotting.load_rates()
    names = plotting.coordinates_in(rates)
    fidelity = plotting.load_fidelity().set_index(["tag", "coordinate"])["rms_residual"]
    curves = per_lag(rates)
    needed = lag_needed(curves, fidelity, args.tol)
    out = paths.OUTPUT / "tables" / "lag_needed.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    needed.to_csv(out, index=False, float_format="%.4g")

    ok = np.isfinite(needed["x_min"])
    r = np.corrcoef(np.log(needed.loc[ok, "residual"]), np.log(needed.loc[ok, "x_min"]))[0, 1]
    spearman = np.nanmean([c[["residual", "x_min"]].corr("spearman").iloc[0, 1]
                           for _, c in needed.groupby("tag")])
    print(f"ln residual vs ln tau_min/t_BF over {ok.sum()} points: r = {r:.2f}; "
          f"mean within-condition Spearman {spearman:.2f}")
    print("upper bounds (within at the shortest lag):",
          needed[needed["censored"]].groupby("coordinate").size().to_dict())
    print("median tau_min in sweeps:")
    print(needed.pivot_table(index="regime", columns="coordinate", values="tau_min",
                             aggfunc="median")[names].to_string())
    print(out)
    plotting.save(plot(curves, needed, names, args.tol), "rate_lag")


if __name__ == "__main__":
    main()
