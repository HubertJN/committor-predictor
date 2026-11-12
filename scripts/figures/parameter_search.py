"""Supplementary figure parameter_search: validation residual over the CNN architecture grid.

One heatmap per channel count of the validation residual sqrt(E Var[p_B | z])
against the number of convolution blocks and dense layers, on a shared colour
scale, from output/tables/parameter_search.csv (scripts/parameter_search.py).
The architecture in config/cnn.json (the smallest within the tolerance of the
best, scripts/select_cnn.py) is outlined.

Example:
    python scripts/figures/parameter_search.py
"""

import argparse

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Rectangle

from committor import paths, plotting


def plot(search, chosen):
    channels = sorted(search["channels"].unique())
    cnn = sorted(search["cnn_layers"].unique())
    fc = sorted(search["fc_layers"].unique())
    vmin, vmax = search["val_rms_residual"].min(), search["val_rms_residual"].max()
    fig, axes = plt.subplots(2, -(-len(channels) // 2), figsize=(3.4 * -(-len(channels) // 2), 6),
                             squeeze=False)
    for ax, ch in zip(axes.flat, channels):
        grid = np.full((len(cnn), len(fc)), np.nan)
        for _, r in search[search["channels"] == ch].iterrows():
            grid[cnn.index(r.cnn_layers), fc.index(r.fc_layers)] = r.val_rms_residual
        im = ax.imshow(grid, cmap="viridis_r", vmin=vmin, vmax=vmax, origin="lower",
                       aspect="auto")
        if chosen["channels"] == ch:
            i, j = cnn.index(chosen["cnn_layers"]), fc.index(chosen["fc_layers"])
            ax.add_patch(Rectangle((j - 0.5, i - 0.5), 1, 1, linewidth=2, edgecolor="firebrick",
                                   facecolor="none"))
        ax.set_title(f"{ch} channels", fontsize=plotting.FONT_SIZE)
        ax.set_xlabel("dense layers")
        ax.set_ylabel("convolution blocks")
        ax.set_xticks(range(len(fc)), fc)
        ax.set_yticks(range(len(cnn)), cnn)
    for ax in axes.flat[len(channels):]:
        ax.set_visible(False)
    fig.tight_layout(rect=[0, 0, 0.9, 1])
    fig.colorbar(im, cax=fig.add_axes([0.92, 0.15, 0.02, 0.7]),
                 label=r"validation residual $\sqrt{E\,\mathrm{Var}[p_B|z]}$")
    return fig


def main():
    argparse.ArgumentParser(description=__doc__,
                            formatter_class=argparse.RawDescriptionHelpFormatter).parse_args()
    plotting.set_style()
    search = pd.read_csv(paths.parameter_search_file())
    chosen = paths.cnn_config()
    print(f"{len(search)} architectures, validation residual {search.val_rms_residual.min():.4f} "
          f"to {search.val_rms_residual.max():.4f}; chosen CNN({chosen['channels']}, "
          f"{chosen['cnn_layers']}, {chosen['fc_layers']})")
    plotting.save(plot(search, chosen), "parameter_search")


if __name__ == "__main__":
    main()
