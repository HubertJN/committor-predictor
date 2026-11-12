"""Table rate_table: MSM rates relative to brute force, J_MSM / J_BF.

Reads output/msm/rates.csv (scripts/run_msm.py) and writes
output/tables/rate_table.csv and rate_table.tex, one row per condition with the
brute-force rate and, per coordinate, the selected lag and the ratio with its
error. Each 1-sigma is half the 95% interval over 1.96; the ratio error
propagates the two relative errors as independent. Prints, per coordinate, the
geometric mean of the ratio over the conditions with its standard error
exp(mean ln r) * std(ln r) / sqrt(n).

Example:
    python scripts/tables/rate_table.py
"""

import argparse

import numpy as np
import pandas as pd

from committor import conditions, paths, plotting


def sigma(low, high):
    """1-sigma from a 95% interval."""
    return 0.5 * (high - low) / 1.96


def wide_table(rates, names):
    """One row per condition: J_bf, sigma_bf and lag, ratio, ratio_err of each coordinate."""
    rates = rates.assign(
        ratio_err=rates["ratio"] * np.hypot(
            sigma(rates["rate_low"], rates["rate_high"]) / rates["rate"],
            sigma(rates["rate_bf_low"], rates["rate_bf_high"]) / rates["rate_bf"]))
    first = rates.drop_duplicates("tag").set_index("tag")
    table = pd.DataFrame({
        "beta": first["beta"], "h": first["h"], "regime": first["regime"],
        "J_bf": first["rate_bf"], "sigma_bf": sigma(first["rate_bf_low"], first["rate_bf_high"]),
    })
    for name in names:
        rows = rates[rates["coordinate"] == name].set_index("tag")
        for column in ("lag", "ratio", "ratio_err"):
            table[f"{column}_{name}"] = rows[column]
    return table.reset_index(drop=True)


def geometric_mean(ratios):
    """Geometric mean of the positive finite ratios and its standard error."""
    ratios = np.asarray(ratios, dtype=float)
    log_r = np.log(ratios[np.isfinite(ratios) & (ratios > 0)])
    geo = float(np.exp(log_r.mean()))
    return geo, geo * float(log_r.std(ddof=1)) / np.sqrt(log_r.size)


def write_latex(table, names, path):
    header = r"$\beta$ & $h$ & $J_\mathrm{BF}$ & " + " & ".join(
        rf"$J_\mathrm{{{plotting.STYLES[name]['label'].replace('$', '')}}}/J_\mathrm{{BF}}$"
        for name in names)
    lines = [r"\begin{ruledtabular}", r"\begin{tabular}{cc" + "c" * (1 + len(names)) + "}",
             header + r" \\", r"\hline"]
    for r in table.itertuples():
        cells = [f"{r.beta:.3f}", f"{r.h:.3f}", f"{r.J_bf:.3e}"]
        for name in names:
            ratio, err = getattr(r, f"ratio_{name}"), getattr(r, f"ratio_err_{name}")
            cells.append(f"{ratio:.3f}({err:.3f})" if np.isfinite(ratio) else "---")
        lines.append(" & ".join(cells) + r" \\")
    lines += [r"\end{tabular}", r"\end{ruledtabular}"]
    path.write_text("\n".join(lines) + "\n")


def main():
    argparse.ArgumentParser(description=__doc__,
                            formatter_class=argparse.RawDescriptionHelpFormatter).parse_args()
    rates = plotting.load_rates()
    names = plotting.coordinates_in(rates, plotted=False)
    table = wide_table(rates, names)
    out = paths.OUTPUT / "tables"
    out.mkdir(parents=True, exist_ok=True)
    table.to_csv(out / "rate_table.csv", index=False, float_format="%.6g")
    write_latex(table, names, out / "rate_table.tex")

    print(f"J_MSM / J_BF over {len(table)} conditions:")
    for name in names:
        ratios = table[f"ratio_{name}"].to_numpy()
        geo, se = geometric_mean(ratios)
        by_regime = ", ".join(
            f"{regime} {geometric_mean(ratios[table['regime'] == regime])[0]:.2f}"
            for regime in conditions.REGIMES if (table["regime"] == regime).sum() > 1)
        print(f"  {name:14s} geometric mean {geo:.3f} +/- {se:.3f} | range "
              f"[{np.nanmin(ratios):.3f}, {np.nanmax(ratios):.3f}] | {by_regime}")
    print(out / "rate_table.csv")
    print(out / "rate_table.tex")


if __name__ == "__main__":
    main()
