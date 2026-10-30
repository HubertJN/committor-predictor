"""Supplementary table rate_table: MSM rates relative to brute force, J_MSM / J_BF.

Rates, lags and intervals are those of the nucleation figure (see
scripts/figures/nucleation.py): --source published recomputes the MSM rates from
the stored count matrices at the published lags (config/published_lags.csv; the
FK lags are those of the September FK analysis, threshold 0.2), --source new
reads the selected-lag results of scripts/run_msm.py in results/msm. J_BF is
refitted from the GASP nucleation files.

Each 1-sigma is half the 95% interval over 1.96 (for brute force this is its
standard error); the ratio error propagates the two relative errors as
independent. Writes rate_table{_new}.csv (every condition) and
rate_table{_new}.tex (excluded conditions flagged with *), and prints geometric
means of the ratio over the conditions not in --exclude (default 0.511_0.028)
with the standard error exp(mean ln r) * std(ln r) / sqrt(n).

Example:
    python scripts/tables/rate_table.py
    python scripts/tables/rate_table.py --source new
"""

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "figures"))
from nucleation import COUNTS_DIR, N_BOOTSTRAP, collect_rates  # noqa: E402

from committor import conditions, paths  # noqa: E402

CVS = ("cnn", "lgcs", "fk")
LABELS = {"cnn": "pB-NN", "lgcs": "LGCS", "fk": "FK"}
EXCLUDE = ["0.511_0.028"]
TABLE_DIR = paths.RESULTS / "tables"


def sigma_from_interval(low, high):
    """1-sigma from a 95% interval; NaN if the interval is unusable."""
    if not (np.isfinite(low) and np.isfinite(high)) or high < low:
        return np.nan
    return 0.5 * (high - low) / 1.96


def collect(cvs=CVS, source="published", counts_dir=COUNTS_DIR, n_bootstrap=N_BOOTSTRAP,
            processes=4):
    """One record per condition with J_bf, sigma_bf and, per cv, J, sigma, lag, ratio, ratio_err.

    n_bootstrap=0 skips the MSM bootstrap (sigma and ratio_err are then NaN).

    Returns
    -------
    list of dict ordered by beta then h, with beta, h, tag, regime and the
    columns named J_{cv}, sigma_{cv}, lag_{cv}, ratio_{cv}, ratio_err_{cv}.
    """
    rows = collect_rates(list(cvs), counts_dir, n_bootstrap, processes, source)
    regime = {c.tag: c.regime for c in conditions.load_conditions()}
    records = {}
    for r in rows:
        if r["cv"] == "brute":
            records[r["tag"]] = dict(beta=r["beta"], h=r["h"], tag=r["tag"],
                                     regime=regime[r["tag"]], J_bf=r["rate"],
                                     sigma_bf=sigma_from_interval(r["low"], r["high"]))
    for r in rows:
        if r["cv"] == "brute":
            continue
        rec, cv = records[r["tag"]], r["cv"]
        sigma = sigma_from_interval(r["low"], r["high"])
        ratio = r["rate"] / rec["J_bf"]
        rec.update({f"J_{cv}": r["rate"], f"sigma_{cv}": sigma, f"lag_{cv}": r["lag"],
                    f"ratio_{cv}": ratio,
                    f"ratio_err_{cv}": ratio * np.hypot(sigma / r["rate"],
                                                        rec["sigma_bf"] / rec["J_bf"])})
    return list(records.values())


def geometric_mean(ratios):
    """Geometric mean of the finite ratios and its standard error."""
    ratios = np.asarray(ratios, dtype=float)
    log_r = np.log(ratios[np.isfinite(ratios)])
    geo = float(np.exp(log_r.mean()))
    return geo, geo * float(log_r.std(ddof=1)) / np.sqrt(log_r.size)


def print_summary(records, cvs, exclude):
    kept = [r for r in records if r["tag"] not in exclude]
    print(f"Over {len(kept)} conditions (excluded: {sorted(exclude)})")
    for cv in cvs:
        ratios = np.array([r[f"ratio_{cv}"] for r in kept])
        geo, se = geometric_mean(ratios)
        print(f"  {LABELS[cv]:6s} geometric mean J_MSM/J_BF = {geo:.3f} +/- {se:.3f}"
              f" | range [{ratios.min():.3f}, {ratios.max():.3f}]"
              f" | below 1: {int((ratios < 1).sum())}/{ratios.size}"
              f" | above 1.25: {int((ratios > 1.25).sum())}"
              f" | mean |ln r| = {np.abs(np.log(ratios)).mean():.3f}")
    for regime in conditions.REGIMES:
        subset = [r for r in kept if r["regime"] == regime]
        parts = [f"{LABELS[cv]} {geometric_mean([r[f'ratio_{cv}'] for r in subset])[0]:.3f}"
                 for cv in cvs]
        print(f"  {regime:>12s} (n={len(subset)}): " + ", ".join(parts))


def write_csv(records, cvs, path):
    columns = ["beta", "h", "regime", "J_bf", "sigma_bf"]
    for cv in cvs:
        columns += [f"J_{cv}", f"sigma_{cv}", f"lag_{cv}", f"ratio_{cv}", f"ratio_err_{cv}"]
    lines = [",".join(columns)]
    for r in records:
        lines.append(",".join(r[c] if isinstance(r[c], str) else f"{r[c]:.6g}" for c in columns))
    Path(path).write_text("\n".join(lines) + "\n")


def write_latex(records, cvs, path, exclude):
    header = r"$\beta$ & $h$ & $J_\mathrm{BF}$ & " + " & ".join(
        rf"$J_\mathrm{{{LABELS[cv]}}}/J_\mathrm{{BF}}$" for cv in cvs)
    lines = [r"\begin{ruledtabular}", r"\begin{tabular}{cc" + "c" * (1 + len(cvs)) + "}",
             header + r" \\", r"\hline"]
    for r in records:
        flag = "*" if r["tag"] in exclude else ""
        cells = [f"{r['beta']:.3f}{flag}", f"{r['h']:.3f}", f"{r['J_bf']:.3e}"]
        for cv in cvs:
            ratio, err = r[f"ratio_{cv}"], r[f"ratio_err_{cv}"]
            cells.append(f"{ratio:.3f}({err:.3f})" if np.isfinite(ratio) else "---")
        lines.append(" & ".join(cells) + r" \\")
    lines += [r"\end{tabular}", r"\end{ruledtabular}"]
    Path(path).write_text("\n".join(lines) + "\n")


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--source", choices=("published", "new"), default="published",
                   help="published: stored count matrices; new: results/msm from run_msm.py")
    p.add_argument("--exclude", nargs="*", default=EXCLUDE, metavar="TAG",
                   help="conditions flagged in the table and left out of the means "
                        "(default: %(default)s)")
    p.add_argument("--counts-dir", type=Path, default=COUNTS_DIR)
    p.add_argument("--n-bootstrap", type=int, default=N_BOOTSTRAP)
    p.add_argument("--processes", type=int, default=4)
    p.add_argument("--out-dir", type=Path, default=TABLE_DIR)
    args = p.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    suffix = "_new" if args.source == "new" else ""

    records = collect(CVS, args.source, args.counts_dir, args.n_bootstrap, args.processes)
    for ext, write in (("csv", write_csv), ("tex", write_latex)):
        out = args.out_dir / f"rate_table{suffix}.{ext}"
        write(records, CVS, out, *([args.exclude] if ext == "tex" else []))
        print(out)
    print_summary(records, CVS, args.exclude)


if __name__ == "__main__":
    main()
