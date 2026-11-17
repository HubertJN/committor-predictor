"""Table fidelity: how much committor information each coordinate keeps.

For every condition and coordinate, on the held-out test set of the CNN: the
residual committor scatter sqrt(E[Var(p_B | q)]), the residual over the CNN's,
and eta^2 (see committor.fidelity). Writes output/tables/fidelity.csv and
prints the median of each coordinate over the conditions.

Example:
    python scripts/tables/fidelity.py
"""

import argparse

from committor import conditions, fidelity, paths


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--n-bins", type=int, default=fidelity.N_BINS)
    args = p.parse_args()

    table = fidelity.summary(conditions.load_conditions(), n_bins=args.n_bins)
    out = paths.fidelity_file()
    out.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(out, index=False)

    medians = table.groupby("coordinate", sort=False)[
        ["rms_residual", "ratio_to_cnn", "eta2"]].median()
    print(f"medians over {table.groupby(['beta', 'h']).ngroups} conditions, {args.n_bins} bins:")
    print(medians.to_string(float_format=lambda v: f"{v:.3f}"))
    print(out)


if __name__ == "__main__":
    main()
