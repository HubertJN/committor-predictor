"""Supplementary figure data_size: CNN committor fidelity against the number of training labels.

The test-set residual sqrt(E Var[p_B | z]) of the chosen CNN trained on each
number of labelled configurations per p_B bin, every size for the same number of
optimizer steps (output/tables/data_size.csv, scripts/data_size.py), with the
validation residual for comparison. Dashed lines: the test-set residual of the
other coordinates at the same condition (output/tables/fidelity.csv). The size
in config/cnn.json (scripts/select_cnn.py), used for every condition, is marked.

Example:
    python scripts/figures/data_size.py
"""

import argparse

import matplotlib.pyplot as plt
import pandas as pd

from committor import paths, plotting

TAG = "0.550_0.070"


def plot(table, others, chosen):
    fig, ax = plt.subplots(figsize=(6.4, 4.4))
    n = table["n_train"]
    style = plotting.STYLES["cnn"]
    ax.plot(n, table["test_rms_residual"], marker=style["marker"], color=style["color"],
            label=f"{style['label']}, test")
    ax.plot(n, table["val_rms_residual"], marker=style["marker"], color=style["color"], ls=":",
            mfc="none", label=f"{style['label']}, validation")
    picked = table[table["train_per_bin"] == chosen]
    ax.plot(picked["n_train"], picked["test_rms_residual"], "o", ms=13, mfc="none",
            mec="firebrick", mew=2, label="size used for every condition")
    for name, value in others.items():
        ax.axhline(value, color=plotting.STYLES[name]["color"], ls="--", lw=1.2,
                   label=plotting.STYLES[name]["label"])
    ax.set_xscale("log")
    ax.set_yscale("log")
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
    config = paths.cnn_config()
    table = pd.read_csv(paths.data_size_file())
    table = table[table["steps"] == config["steps"]].sort_values("n_train")
    fidelity = plotting.load_fidelity()
    fidelity = fidelity[fidelity["tag"] == TAG]
    others = {name: float(fidelity.loc[fidelity["coordinate"] == name, "rms_residual"].iloc[0])
              for name in plotting.coordinates_in(fidelity) if name != "cnn"}
    print(table[["train_per_bin", "n_train", "test_rms_residual", "test_omega2"]].to_string(index=False))
    plotting.save(plot(table, others, config["train_per_bin"]), "data_size")


if __name__ == "__main__":
    main()
