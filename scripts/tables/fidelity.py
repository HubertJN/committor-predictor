"""Table fidelity: how much committor information each coordinate keeps.

For every condition and coordinate, on the held-out test set of the CNN:
eta^2, the bin-corrected omega^2 with its 95% bootstrap interval, and the
residual committor scatter sqrt(E[Var(p_B | q)]) (see committor.fidelity).
Writes output/tables/fidelity.csv and prints the median of each coordinate over
the conditions.

Example:
    python scripts/tables/fidelity.py
"""

import argparse

from committor import conditions, fidelity, paths


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--n-bins", type=int, default=fidelity.N_BINS)
    p.add_argument("--n-boot", type=int, default=fidelity.N_BOOT)
    args = p.parse_args()

    table = fidelity.summary(conditions.load_conditions(), n_bins=args.n_bins, n_boot=args.n_boot)
    out = paths.fidelity_file()
    out.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(out, index=False)

    medians = table.groupby("coordinate", sort=False)[["omega2", "rms_residual"]].median()
    print(f"medians over {table.groupby(['beta', 'h']).ngroups} conditions, {args.n_bins} bins:")
    print(medians.to_string(float_format=lambda v: f"{v:.3f}"))
    print(out)


if __name__ == "__main__":
    main()
