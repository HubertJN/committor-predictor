"""Supplementary figures its_vs_lag and rate_vs_lag: implied timescale and rate against lag.

For every condition and CV, the slowest implied timescale t_1 and the MSM rate J
at every stored lag, relative to the brute-force nucleation time t_BF = 1 / lambda
and rate J_BF (refitted from the GASP nucleation files with committor.brute_force).
One panel per CV, one line per condition, coloured by regime.

--source published rebuilds the per-lag MSMs with committor.msm.analyse from the
stored count matrices (C_matrices_{tag}_{rc}.npz, as in nucleation.py), which is
what the revision drafts used (FK: the September count matrices). --source new
reads the per-lag results of scripts/run_msm.py in results/msm instead. Rates
and timescales do not depend on the plateau threshold; only the selected lag does.

The summary CSV lists, per condition and CV:
    deficit_short   t_BF / t_1 at the shortest lag (8 sweeps)
    ratio_short     J / J_BF at the shortest lag
    its_max_frac    max over lags of t_1 / t_BF
    lag_first_its_within   first lag with |t_1 / t_BF - 1| <= --its-tol (0.2)
    lag_first_rate_within  first lag with |J / J_BF - 1| <= --rate-tol (0.25)
"First" means first reached, not sustained: at the longest lags the count
matrices run out of statistics and both quantities drift away again. The
figures and the printed medians leave out --exclude (default 0.511_0.028); the
CSV keeps every condition.

Example:
    python scripts/figures/lagtime.py
    python scripts/figures/lagtime.py --source new
"""

import argparse
import warnings
from multiprocessing import Pool
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from nucleation import COUNTS_DIR, CV_STYLES, read_counts

from committor import brute_force, conditions, msm, paths

FONT_SIZE = 13
CVS = ("cnn", "lgcs", "fk")
EXCLUDE = ["0.511_0.028"]
REGIME_COLORS = {"fast": "#D62728", "intermediate": "#2CA02C", "slow": "#1F77B4"}
ITS_TOL = 0.2
RATE_TOL = 0.25


# ---------------------------------------------------------------- data

def reference(condition):
    """Brute-force nucleation time t_BF = 1 / lambda (sweeps), rate per site J_BF, and L."""
    d = brute_force.read(paths.nucleation_file(condition.tag))
    fit = brute_force.rate_from_fraction(d["frac"], d["n"], d["L"], d["sample_interval"])
    return 1.0 / fit["lambda"], fit["rate"], d["L"]


def per_lag_published(tag, cv, L, counts_dir=COUNTS_DIR):
    """Lags, slowest implied timescale and rate from the stored count matrices."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        r = msm.analyse(read_counts(tag, cv, counts_dir), L, np.random.default_rng(0),
                        n_bootstrap=0)
    return dict(lags=r["lags"], its=r["timescales"][:, 0], rates=r["rate"])


def per_lag_new(tag, cv):
    """Lags, slowest implied timescale and rate from results/msm (scripts/run_msm.py)."""
    with np.load(paths.msm_file(tag, cv), allow_pickle=True) as r:
        return dict(lags=r["lags"], its=r["timescales"][:, 0], rates=r["rate"])


def _job(job):
    tag, cv, L, source, counts_dir = job
    if source == "new":
        return per_lag_new(tag, cv)
    return per_lag_published(tag, cv, L, counts_dir)


def collect(cvs=CVS, source="published", counts_dir=COUNTS_DIR, processes=4):
    """Per-lag t_1 and J of every condition and CV, with the brute-force references.

    Returns
    -------
    list of dict, one per condition, with beta, h, tag, regime, t_ref, J_bf and,
    for each cv, a dict {lags, its, rates}.
    """
    rows = []
    for c in conditions.load_conditions():
        t_ref, j_bf, L = reference(c)
        rows.append(dict(beta=c.beta, h=c.h, tag=c.tag, regime=c.regime, t_ref=t_ref,
                         J_bf=j_bf, L=L))
    jobs = [(r["tag"], cv, r["L"], source, counts_dir) for r in rows for cv in cvs]
    with Pool(processes) as pool:
        results = iter(pool.map(_job, jobs))
    for r in rows:
        for cv in cvs:
            r[cv] = next(results)
    return rows


def save_data(rows, cvs, path):
    """Per-lag arrays as {tag}_{cv}__{lags,its,rates}, plus the references."""
    payload = {f"{r['tag']}_{cv}__{k}": v for r in rows for cv in cvs for k, v in r[cv].items()}
    for key in ("beta", "h", "t_ref", "J_bf"):
        payload[f"keys_{key}"] = np.array([r[key] for r in rows])
    payload["keys_regime"] = np.array([r["regime"] for r in rows])
    payload["cvs"] = np.array(list(cvs))
    np.savez(path, **payload)


# ---------------------------------------------------------------- summary

def first_crossing(lags, within):
    """Smallest lag at which `within` holds (NaN if never)."""
    hits = np.flatnonzero(within)
    return float(lags[hits[0]]) if hits.size else np.nan


def summarise(rows, cvs, its_tol=ITS_TOL, rate_tol=RATE_TOL):
    """Per-condition diagnostics described in the module docstring.

    Returns
    -------
    list of dict with beta, h, tag, regime, t_ref and, per cv, deficit_short_{cv},
    ratio_short_{cv}, its_max_frac_{cv}, lag_first_its_within_{cv},
    lag_first_rate_within_{cv}.
    """
    out = []
    for r in rows:
        s = {k: r[k] for k in ("beta", "h", "tag", "regime", "t_ref")}
        for cv in cvs:
            lags, its, rates = (np.asarray(r[cv][k], dtype=float) for k in ("lags", "its", "rates"))
            with np.errstate(invalid="ignore", divide="ignore"):
                s[f"deficit_short_{cv}"] = r["t_ref"] / its[0] if its[0] > 0 else np.nan
                s[f"ratio_short_{cv}"] = rates[0] / r["J_bf"]
                s[f"its_max_frac_{cv}"] = np.nanmax(its) / r["t_ref"]
                s[f"lag_first_its_within_{cv}"] = first_crossing(
                    lags, np.abs(its / r["t_ref"] - 1.0) <= its_tol)
                s[f"lag_first_rate_within_{cv}"] = first_crossing(
                    lags, np.abs(rates / r["J_bf"] - 1.0) <= rate_tol)
        out.append(s)
    return out


SUMMARY_FIELDS = ("deficit_short", "ratio_short", "its_max_frac", "lag_first_its_within",
                  "lag_first_rate_within")


def write_summary(summary, cvs, path):
    columns = ["beta", "h", "regime", "t_ref"] + [f"{f}_{cv}" for cv in cvs
                                                  for f in SUMMARY_FIELDS]
    lines = [",".join(columns)]
    for s in summary:
        cells = [f"{s['beta']:.3f}", f"{s['h']:.3f}", s["regime"], f"{s['t_ref']:.6g}"]
        for cv in cvs:
            cells += [f"{s[f'{f}_{cv}']:.4g}" for f in SUMMARY_FIELDS[:3]]
            cells += [f"{s[f'{f}_{cv}']:.0f}" for f in SUMMARY_FIELDS[3:]]
        lines.append(",".join(cells))
    Path(path).write_text("\n".join(lines) + "\n")


def print_report(summary, cvs, its_tol=ITS_TOL, rate_tol=RATE_TOL):
    """Medians over the conditions in `summary` (already without excluded ones)."""
    def line(field, title, fmt):
        print(title)
        for cv in cvs:
            v = np.array([s[f"{field}_{cv}"] for s in summary], dtype=float)
            v = v[np.isfinite(v)]
            label = CV_STYLES[cv]["label"]
            if v.size == 0:
                print(f"  {label:10s} none")
                continue
            print(f"  {label:10s} median {np.median(v):{fmt}}  range "
                  f"[{v.min():{fmt}}, {v.max():{fmt}}]  (n={v.size} of {len(summary)})")

    print(f"Over {len(summary)} conditions")
    line("deficit_short", "t_BF / t_1 at the shortest lag", ".3g")
    line("its_max_frac", "best t_1 / t_BF over all lags", ".3f")
    line("lag_first_its_within", f"first lag with t_1 within {its_tol:.0%} of t_BF", ".0f")
    line("lag_first_rate_within", f"first lag with J within {rate_tol:.0%} of J_BF", ".0f")
    for cv in cvs:
        never = [s["tag"] for s in summary if not np.isfinite(s[f"lag_first_rate_within_{cv}"])]
        print(f"  {CV_STYLES[cv]['label']} rate never within {rate_tol:.0%}: {never}")

    print("\nShortest lag, medians by regime: t_BF / t_1 | J / J_BF")
    print(f"{'regime':>13}{'n':>3}" + "".join(f"{CV_STYLES[cv]['label']:>22}" for cv in cvs))
    for regime in conditions.REGIMES:
        members = [s for s in summary if s["regime"] == regime]
        cells = "".join(
            f"{np.median([s[f'deficit_short_{cv}'] for s in members]):>11.3g}"
            f"{np.median([s[f'ratio_short_{cv}'] for s in members]):>11.3g}" for cv in cvs)
        print(f"{regime:>13}{len(members):>3}{cells}")


# ---------------------------------------------------------------- plot

def plot_ratio(rows, cvs, quantity):
    """One panel per CV: t_1 / t_BF (quantity 'its') or J / J_BF ('rates') against lag."""
    fig, axes = plt.subplots(1, len(cvs), figsize=(5.2 * len(cvs), 4.4), sharey=True)
    for ax, cv in zip(np.atleast_1d(axes), cvs):
        for r in rows:
            ref = r["t_ref"] if quantity == "its" else r["J_bf"]
            ax.plot(r[cv]["lags"], np.asarray(r[cv][quantity]) / ref, marker="o", ms=3, lw=1.1,
                    color=REGIME_COLORS[r["regime"]], alpha=0.65)
        ax.axhline(1.0, color="0.3", ls="--", lw=1.2, zorder=1)
        ax.set_xscale("log", base=2)
        ax.set_yscale("log")
        ax.set_xlabel(r"Lag time $\tau$ / MC sweeps")
        ax.set_title(CV_STYLES[cv]["label"])
        ax.grid(True, which="both", alpha=0.2)
    axes[0].set_ylabel(r"$t_1(\tau)\,/\,t_\mathrm{BF}$" if quantity == "its"
                       else r"$J_\mathrm{MSM}(\tau)\,/\,J_\mathrm{BF}$")
    handles = [plt.Line2D([], [], color=c, marker="o", ms=4, lw=1.2, label=name)
               for name, c in REGIME_COLORS.items()]
    axes[-1].legend(handles=handles, frameon=False, loc="lower right")
    fig.tight_layout()
    return fig


def set_style():
    plt.rcParams.update({
        "font.size": FONT_SIZE, "axes.titlesize": FONT_SIZE, "axes.labelsize": FONT_SIZE,
        "xtick.labelsize": FONT_SIZE * 0.85, "ytick.labelsize": FONT_SIZE * 0.85,
        "legend.fontsize": FONT_SIZE * 0.8, "font.family": "serif",
    })


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--source", choices=("published", "new"), default="published",
                   help="published: stored count matrices; new: results/msm from run_msm.py")
    p.add_argument("--exclude", nargs="*", default=EXCLUDE, metavar="TAG",
                   help="conditions left out of the figures and medians (default: %(default)s)")
    p.add_argument("--its-tol", type=float, default=ITS_TOL)
    p.add_argument("--rate-tol", type=float, default=RATE_TOL)
    p.add_argument("--counts-dir", type=Path, default=COUNTS_DIR)
    p.add_argument("--processes", type=int, default=4)
    p.add_argument("--out-dir", type=Path, default=paths.figure_dir())
    args = p.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    set_style()
    suffix = "_new" if args.source == "new" else ""

    rows = collect(CVS, args.source, args.counts_dir, args.processes)
    save_data(rows, CVS, args.out_dir / f"lagtime_data{suffix}.npz")
    summary = summarise(rows, CVS, args.its_tol, args.rate_tol)
    write_summary(summary, CVS, args.out_dir / f"lagtime_summary{suffix}.csv")
    print_report([s for s in summary if s["tag"] not in args.exclude], CVS, args.its_tol,
                 args.rate_tol)

    shown = [r for r in rows if r["tag"] not in args.exclude]
    for quantity, name in (("its", "its_vs_lag"), ("rates", "rate_vs_lag")):
        fig = plot_ratio(shown, CVS, quantity)
        out = args.out_dir / f"{name}{suffix}.svg"
        fig.savefig(out, bbox_inches="tight")
        plt.close(fig)
        print(out)


if __name__ == "__main__":
    main()
