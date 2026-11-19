"""Supplementary figure data_size: CNN committor fidelity against the number of training labels.

The test and validation residuals sqrt(E Var[p_B | z]) of the chosen CNN trained
on each number of labelled configurations per p_B bin, every size for the same
number of optimizer steps (output/tables/data_size.csv, scripts/data_size.py).

Example:
    python scripts/figures/data_size.py
"""

import argparse

import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.ticker import FuncFormatter

from committor import paths, plotting


def plot(table):
    fig, ax = plt.subplots(figsize=(6.4, 4.4))
    n = table["n_train"]
    style = plotting.STYLES["cnn"]
    ax.plot(n, table["test_rms_residual"], marker=style["marker"], color=style["color"],
            label="test")
    ax.plot(n, table["val_rms_residual"], marker=style["marker"], color=style["color"], ls=":",
            mfc="none", label="validation")
    ax.set_xscale("log")
    ax.set_yscale("log")
    plain = FuncFormatter(lambda v, _: f"{v:g}")
    ax.yaxis.set_major_formatter(plain)
    ax.yaxis.set_minor_formatter(plain)
    ax.set_xlabel("labelled training configurations")
    ax.set_ylabel(r"residual $\sqrt{E\,\mathrm{Var}[p_B|q]}$")
    ax.grid(alpha=0.2, which="both")
    ax.legend(frameon=False, fontsize=plotting.FONT_SIZE * 0.75)
    fig.tight_layout()
    return fig


def main():
    argparse.ArgumentParser(description=__doc__,
                            formatter_class=argparse.RawDescriptionHelpFormatter).parse_args()
    plotting.set_style()
    table = pd.read_csv(paths.data_size_file())
    table = table[table["steps"] == paths.cnn_config()["steps"]].sort_values("n_train")
    print(table[["train_per_bin", "n_train", "val_rms_residual", "test_rms_residual"]]
          .to_string(index=False))
    plotting.save(plot(table), "data_size")


if __name__ == "__main__":
    main()
