#!/usr/bin/env python
"""Quantify MSM nucleation rates against brute force as ratios J_MSM / J_BF.

Reads the per-condition deeptime MSM outputs (msm_analysis_*.npz) and the
brute-force references (nucleation_*.npz), and writes a CSV and a LaTeX table
of the ratios with propagated uncertainties.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

RC_LABELS = {"cnn": "pB-NN", "lcs": "LGCS", "fk": "FK"}
REGIME_ORDER = ("fast", "intermediate", "slow")


def _scalar(value) -> float:
    return float(np.asarray(value).ravel()[0])


def _sigma_from_ci(low: float, high: float) -> float:
    """Symmetric 1-sigma from a 95% interval; NaN if the interval is unusable."""
    if not (np.isfinite(low) and np.isfinite(high)) or high < low:
        return np.nan
    return 0.5 * (high - low) / 1.96


def load_conditions(csv_path: Path) -> list[tuple[float, float, str]]:
    """Return (beta, h, regime) with regimes named as in the nucleation figure."""
    table = np.atleast_1d(np.genfromtxt(str(csv_path), delimiter=",", names=True))
    out: list[tuple[float, float, str]] = []
    for beta in np.unique(table["beta"]):
        h_values = np.sort(np.unique(table["h"][np.isclose(table["beta"], beta, atol=5e-4)]))
        for h in h_values:
            if h_values.size >= 3:
                regime = {
                    h_values[0]: "slow",
                    h_values[h_values.size // 2]: "intermediate",
                    h_values[-1]: "fast",
                }.get(h, "intermediate")
            else:
                regime = "intermediate"
            out.append((float(beta), float(h), regime))
    return sorted(out)


def load_rate(path: Path, central_key: str, low_key: str, high_key: str) -> tuple[float, float]:
    with np.load(str(path), allow_pickle=True) as data:
        central = _scalar(data[central_key])
        low = _scalar(data[low_key]) if low_key in data else np.nan
        high = _scalar(data[high_key]) if high_key in data else np.nan
    return central, _sigma_from_ci(low, high)


def collect(data_dir: Path, conditions, rcs) -> list[dict]:
    records: list[dict] = []
    for beta, h, regime in conditions:
        brute_path = data_dir / f"nucleation_{beta:.3f}_{h:.3f}.npz"
        if not brute_path.exists():
            raise FileNotFoundError(f"Missing brute-force file: {brute_path}")
        j_bf, sigma_bf = load_rate(
            brute_path, "rate_per_site", "rate_per_site_ci_low", "rate_per_site_ci_high"
        )

        record = {"beta": beta, "h": h, "regime": regime, "J_bf": j_bf, "sigma_bf": sigma_bf}
        for rc in rcs:
            msm_path = data_dir / f"msm_analysis_{beta:.3f}_{h:.3f}_{rc}.npz"
            if not msm_path.exists():
                record[f"J_{rc}"] = np.nan
                record[f"sigma_{rc}"] = np.nan
                record[f"lag_{rc}"] = -1
                continue
            j_msm, sigma_msm = load_rate(
                msm_path, "nucleation_rate", "nucleation_rate_ci_low", "nucleation_rate_ci_high"
            )
            with np.load(str(msm_path), allow_pickle=True) as data:
                lag = int(np.asarray(data["selected_m"]).ravel()[0])
            record[f"J_{rc}"] = j_msm
            record[f"sigma_{rc}"] = sigma_msm
            record[f"lag_{rc}"] = lag

            ratio = j_msm / j_bf
            rel = np.hypot(sigma_msm / j_msm, sigma_bf / j_bf)
            record[f"ratio_{rc}"] = ratio
            record[f"ratio_err_{rc}"] = ratio * rel
        records.append(record)
    return records


def summarise(records: list[dict], rcs, excluded: set[tuple[float, float]]) -> None:
    kept = [r for r in records if (round(r["beta"], 3), round(r["h"], 3)) not in excluded]
    print(f"\nSummary over {len(kept)} conditions "
          f"({len(records) - len(kept)} excluded: {sorted(excluded)})")

    for rc in rcs:
        ratios = np.array([r.get(f"ratio_{rc}", np.nan) for r in kept], dtype=float)
        ratios = ratios[np.isfinite(ratios)]
        if ratios.size == 0:
            print(f"  {RC_LABELS.get(rc, rc):6s}: no data")
            continue
        log_ratio = np.log(ratios)
        geo = float(np.exp(log_ratio.mean()))
        stderr = float(np.exp(log_ratio.mean()) * log_ratio.std(ddof=1) / np.sqrt(ratios.size))
        print(
            f"  {RC_LABELS.get(rc, rc):6s}: geometric mean J_MSM/J_BF = {geo:.3f} +/- {stderr:.3f}"
            f" | range [{ratios.min():.3f}, {ratios.max():.3f}]"
            f" | below unity {int((ratios < 1).sum())}/{ratios.size}"
            f" | mean |ln ratio| = {float(np.abs(log_ratio).mean()):.3f}"
        )

    for regime in REGIME_ORDER:
        subset = [r for r in kept if r["regime"] == regime]
        if not subset:
            continue
        parts = []
        for rc in rcs:
            ratios = np.array([r.get(f"ratio_{rc}", np.nan) for r in subset], dtype=float)
            ratios = ratios[np.isfinite(ratios)]
            if ratios.size:
                parts.append(f"{RC_LABELS.get(rc, rc)} {np.exp(np.log(ratios).mean()):.3f}")
        print(f"  {regime:>12s} (n={len(subset)}): " + ", ".join(parts))


def write_csv(records: list[dict], rcs, path: Path) -> None:
    columns = ["beta", "h", "regime", "J_bf", "sigma_bf"]
    for rc in rcs:
        columns += [f"J_{rc}", f"sigma_{rc}", f"lag_{rc}", f"ratio_{rc}", f"ratio_err_{rc}"]

    lines = [",".join(columns)]
    for record in records:
        row = []
        for column in columns:
            value = record.get(column, np.nan)
            row.append(value if isinstance(value, str) else f"{value:.6g}")
        lines.append(",".join(row))
    path.write_text("\n".join(lines) + "\n")
    print(f"Wrote {path}")


def write_latex(records: list[dict], rcs, path: Path, excluded: set[tuple[float, float]]) -> None:
    header = r"$\beta$ & $h$ & $J_\mathrm{BF}$ & " + " & ".join(
        rf"$J_\mathrm{{{RC_LABELS.get(rc, rc)}}}/J_\mathrm{{BF}}$" for rc in rcs
    )
    lines = [
        r"\begin{ruledtabular}",
        r"\begin{tabular}{cc" + "c" * (1 + len(rcs)) + "}",
        header + r" \\",
        r"\hline",
    ]
    for record in records:
        flag = "*" if (round(record["beta"], 3), round(record["h"], 3)) in excluded else ""
        cells = [f"{record['beta']:.3f}{flag}", f"{record['h']:.3f}", f"{record['J_bf']:.3e}"]
        for rc in rcs:
            ratio = record.get(f"ratio_{rc}", np.nan)
            err = record.get(f"ratio_err_{rc}", np.nan)
            cells.append("---" if not np.isfinite(ratio) else f"{ratio:.3f}({err:.3f})")
        lines.append(" & ".join(cells) + r" \\")
    lines += [r"\end{tabular}", r"\end{ruledtabular}"]
    path.write_text("\n".join(lines) + "\n")
    print(f"Wrote {path}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", default="data")
    parser.add_argument("--regime-csv", default="h_beta_dn_up.csv")
    parser.add_argument("--out-dir", default="figures")
    parser.add_argument("--rc", nargs="+", default=["cnn", "lcs"])
    parser.add_argument(
        "--exclude",
        nargs="*",
        default=["0.511,0.028"],
        help="beta,h pairs omitted from the summary statistics (percolating state points)",
    )
    args = parser.parse_args()

    excluded = set()
    for item in args.exclude:
        beta_str, h_str = item.split(",")
        excluded.add((round(float(beta_str), 3), round(float(h_str), 3)))

    conditions = load_conditions(Path(args.regime_csv))
    records = collect(Path(args.data_dir), conditions, args.rc)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    write_csv(records, args.rc, out_dir / "revision_rate_table.csv")
    write_latex(records, args.rc, out_dir / "revision_rate_table.tex", excluded)
    summarise(records, args.rc, excluded)


if __name__ == "__main__":
    main()
