"""Table lag_table: the selected MSM lag against the brute-force nucleation time.

Reads output/msm/rates.csv (scripts/run_msm.py) and writes
output/tables/lag_table.csv, one row per condition with the brute-force
nucleation time t_BF in sweeps and, per coordinate, the selected lag tau and
tau / t_BF, and lag_table.tex, one row per coordinate with the median of
tau / t_BF over the conditions of each regime and, in brackets, its maximum. Prints, per coordinate, the
largest tau / t_BF.

Example:
    python scripts/tables/lag_table.py
"""

import argparse

import numpy as np
import pandas as pd

from committor import conditions, paths, plotting


def wide_table(rates, names):
    """One row per condition: t_bf and lag, lag_over_t_bf of each coordinate."""
    first = rates.drop_duplicates("tag").set_index("tag")
    table = pd.DataFrame({"beta": first["beta"], "h": first["h"], "regime": first["regime"],
                          "t_bf": first["t_bf"]})
    for name in names:
        rows = rates[rates["coordinate"] == name].set_index("tag")
        table[f"lag_{name}"] = rows["lag"]
        table[f"lag_over_t_bf_{name}"] = rows["lag"] / rows["t_bf"]
    return table.reset_index(drop=True)


def write_latex(table, names, path):
    """Median (maximum) tau / t_BF of each coordinate (rows) in each regime (columns)."""
    regimes = [r for r in conditions.REGIMES if (table["regime"] == r).any()]
    lines = [r"\begin{ruledtabular}", r"\begin{tabular}{l" + "c" * len(regimes) + "}",
             r"Coordinate & " + " & ".join(regimes) + r" \\", r"\hline"]
    for name in names:
        x = [table.loc[table["regime"] == r, f"lag_over_t_bf_{name}"] for r in regimes]
        lines.append(" & ".join([plotting.STYLES[name]["label"]]
                                + [f"{v.median():.4f} ({v.max():.4f})" for v in x]) + r" \\")
    lines += [r"\end{tabular}", r"\end{ruledtabular}"]
    path.write_text("\n".join(lines) + "\n")


def main():
    argparse.ArgumentParser(description=__doc__,
                            formatter_class=argparse.RawDescriptionHelpFormatter).parse_args()
    rates = plotting.load_rates()
    names = plotting.coordinates_in(rates)
    table = wide_table(rates, names)
    out = paths.OUTPUT / "tables"
    out.mkdir(parents=True, exist_ok=True)
    table.to_csv(out / "lag_table.csv", index=False, float_format="%.6g")
    write_latex(table, names, out / "lag_table.tex")
    for name in names:
        x = table[f"lag_over_t_bf_{name}"]
        print(f"  {name:14s} tau/t_BF max {x.max():.3f}, median {x.median():.4f}")
    print(out / "lag_table.csv")
    print(out / "lag_table.tex")


if __name__ == "__main__":
    main()
