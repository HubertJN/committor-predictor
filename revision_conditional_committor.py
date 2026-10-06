#!/usr/bin/env python
"""Reparametrisation-free committor fidelity: E[p_B|q], Var[p_B|q], histogram test.

The tolerance-band metric in the main text depends on a fitted sigmoid, so it
conflates genuine scatter with misfit of that functional form. This script
instead estimates the conditional mean and variance of the ground-truth
committor given each coordinate, non-parametrically, and reduces them to the
correlation ratio

    eta^2 = Var(E[p_B|q]) / Var(p_B),

which is invariant under any monotonic reparametrisation of q. The conditional
mean is what controls the rate; the conditional variance is what controls
pointwise accuracy.
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")

import matplotlib.pyplot as plt
import numpy as np
import torch

from plot_diff_metric import _load_model_from_checkpoint, _predict_on_dataset
from revision_rate_table import load_conditions
from utils.clusters import fk_largest_cluster_sizes_up
from utils.config import load_config
from utils.dataset import prepare_datasets, prepare_subset

FONT_SIZE = 13
plt.rcParams.update(
    {
        "font.size": FONT_SIZE,
        "axes.titlesize": FONT_SIZE,
        "axes.labelsize": FONT_SIZE,
        "xtick.labelsize": FONT_SIZE * 0.85,
        "ytick.labelsize": FONT_SIZE * 0.85,
        "legend.fontsize": FONT_SIZE * 0.8,
        "font.family": "serif",
        # plot_diff_metric enables usetex at import time; mathtext keeps this
        # script runnable where no LaTeX installation is available.
        "text.usetex": False,
    }
)

CV_LABELS = {"cnn": r"$p_B$-NN", "lcs": "LGCS", "fk": "FK"}
CV_COLORS = {"cnn": "#1F77B4", "lcs": "#2CA02C", "fk": "#9467BD"}


def quantile_bins(values: np.ndarray, n_bins: int) -> np.ndarray:
    """Bin assignment with roughly equal counts per bin, ties kept together."""
    values = np.asarray(values, dtype=float)
    edges = np.unique(np.quantile(values, np.linspace(0.0, 1.0, n_bins + 1)))
    if edges.size < 2:
        return np.zeros(values.size, dtype=int)
    return np.clip(np.digitize(values, edges[1:-1], right=False), 0, edges.size - 2)


def conditional_stats(cv: np.ndarray, y: np.ndarray, n_bins: int) -> dict:
    """Non-parametric E[p_B|q], Var[p_B|q] and the correlation ratio."""
    cv = np.asarray(cv, dtype=float)
    y = np.asarray(y, dtype=float)
    labels = quantile_bins(cv, n_bins)

    centres, means, variances, counts = [], [], [], []
    for b in np.unique(labels):
        mask = labels == b
        if mask.sum() < 2:
            continue
        centres.append(float(np.mean(cv[mask])))
        means.append(float(np.mean(y[mask])))
        variances.append(float(np.var(y[mask], ddof=1)))
        counts.append(int(mask.sum()))

    centres = np.asarray(centres)
    means = np.asarray(means)
    variances = np.asarray(variances)
    counts = np.asarray(counts)

    grand_mean = float(np.mean(y))
    ss_total = float(np.sum((y - grand_mean) ** 2))
    ss_between = float(np.sum(counts * (means - grand_mean) ** 2))
    ss_within = ss_total - ss_between

    k = counts.size
    n = int(counts.sum())
    eta2 = ss_between / ss_total if ss_total > 0 else np.nan

    # Omega-squared removes the upward bias that comes from using k bins.
    if ss_total > 0 and n > k > 1:
        ms_within = ss_within / (n - k)
        omega2 = (ss_between - (k - 1) * ms_within) / (ss_total + ms_within)
    else:
        omega2 = np.nan

    return {
        "centres": centres,
        "mean": means,
        "var": variances,
        "counts": counts,
        "eta2": float(eta2),
        "omega2": float(omega2),
        "rms_residual": float(np.sqrt(ss_within / n)) if n else np.nan,
    }


def bootstrap_fidelity(cv: np.ndarray, y: np.ndarray, n_bins: int, n_boot: int, rng) -> tuple:
    if n_boot <= 0:
        return np.nan, np.nan
    n = y.size
    values = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        values.append(conditional_stats(cv[idx], y[idx], n_bins)["omega2"])
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]
    if values.size == 0:
        return np.nan, np.nan
    return tuple(float(v) for v in np.quantile(values, [0.025, 0.975]))


def load_condition(beta: float, h: float, config, device: str, fk_draws: int, fk_seed: int) -> dict:
    """Coordinates and ground-truth labels, on the held-out test split."""
    h5path = f"../data/gridstates_training_{beta:.3f}_{h:.3f}.hdf5"
    grids, attrs, train_idx, valid_idx, test_idx = prepare_subset(
        h5path, test_size=config.dataset.test_size
    )
    _, _, _, _, _, test_ds = prepare_datasets(
        grids, attrs, train_idx, valid_idx, test_idx, device,
        config.dataset.batch_size, augment=False,
    )

    checkpoint_path = (
        f"{config.paths.save_dir}/{config.model.type}_ch{config.model.channels}_"
        f"cn{config.model.num_cnn_layers}_fc{config.model.num_fc_layers}_{beta:.3f}_{h:.3f}.pth"
    )
    model = _load_model_from_checkpoint(checkpoint_path, device=device)

    y_true = np.asarray(attrs[test_idx, 2], dtype=float)
    cvs = {
        "cnn": _predict_on_dataset(model, test_ds, device=device),
        "lcs": np.asarray(attrs[test_idx, 1], dtype=float),
        "fk": fk_largest_cluster_sizes_up(
            grids[test_idx], beta=beta, h=h, seed=fk_seed,
            indices=test_idx, n_draws=fk_draws,
        ),
    }
    del model
    if device == "cuda":
        torch.cuda.empty_cache()

    return {
        "y_true": y_true,
        "cvs": cvs,
        "lcs_full": np.asarray(attrs[:, 1], dtype=float),
        "y_full": np.asarray(attrs[:, 2], dtype=float),
    }


def build_cache(conditions, config, device, args) -> dict:
    rng = np.random.default_rng(args.seed)
    payload: dict[str, np.ndarray] = {}
    keys = []

    for beta, h, regime in conditions:
        print(f"  beta={beta:.3f} h={h:.3f}")
        data = load_condition(beta, h, config, device, args.fk_draws, args.fk_seed)
        stem = f"{beta:.3f}_{h:.3f}"
        keys.append((beta, h, regime))

        payload[f"{stem}__y_true"] = data["y_true"]
        payload[f"{stem}__lcs_full"] = data["lcs_full"]
        payload[f"{stem}__y_full"] = data["y_full"]
        for name, cv in data["cvs"].items():
            payload[f"{stem}__cv_{name}"] = cv
            stats = conditional_stats(cv, data["y_true"], args.n_bins)
            low, high = bootstrap_fidelity(
                cv, data["y_true"], args.n_bins, args.n_boot, rng
            )
            payload[f"{stem}__{name}_centres"] = stats["centres"]
            payload[f"{stem}__{name}_mean"] = stats["mean"]
            payload[f"{stem}__{name}_var"] = stats["var"]
            payload[f"{stem}__{name}_counts"] = stats["counts"]
            payload[f"{stem}__{name}_scalars"] = np.array(
                [stats["eta2"], stats["omega2"], stats["rms_residual"], low, high]
            )

    payload["keys_beta"] = np.array([k[0] for k in keys], dtype=float)
    payload["keys_h"] = np.array([k[1] for k in keys], dtype=float)
    payload["keys_regime"] = np.array([k[2] for k in keys], dtype="<U12")
    payload["n_bins"] = np.array([args.n_bins])
    return payload


def iter_conditions(cache):
    for beta, h, regime in zip(cache["keys_beta"], cache["keys_h"], cache["keys_regime"]):
        yield float(beta), float(h), str(regime)


def plot_conditional_curves(cache, beta: float, h: float, out_path: Path) -> None:
    """Conditional mean and spread against each coordinate, at one condition."""
    stem = f"{beta:.3f}_{h:.3f}"
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.2))

    for ax, name in zip(axes, ("cnn", "lcs", "fk")):
        centres = cache[f"{stem}__{name}_centres"]
        mean = cache[f"{stem}__{name}_mean"]
        sd = np.sqrt(cache[f"{stem}__{name}_var"])
        eta2, omega2 = cache[f"{stem}__{name}_scalars"][:2]

        # Plot against the coordinate's own quantile rank so the three panels
        # share an x-axis despite living on completely different scales.
        rank = np.linspace(0.0, 1.0, centres.size)
        ax.fill_between(rank, np.clip(mean - sd, 0, 1), np.clip(mean + sd, 0, 1),
                        color=CV_COLORS[name], alpha=0.25, lw=0)
        ax.plot(rank, mean, "-o", ms=4, color=CV_COLORS[name])
        ax.set_title(rf"{CV_LABELS[name]}  ($\omega^2={omega2:.3f}$)")
        ax.set_xlabel("quantile rank of coordinate")
        ax.set_ylim(-0.02, 1.02)
        ax.grid(alpha=0.2)

    axes[0].set_ylabel(r"$E[p_B\,|\,q]\ \pm\ \mathrm{SD}[p_B\,|\,q]$")
    fig.suptitle(rf"$\beta={beta:.3f}$, $h={h:.3f}$")
    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    print(f"Wrote {out_path}")


def plot_fidelity_summary(cache, out_path: Path, excluded) -> None:
    fig, ax = plt.subplots(figsize=(7.2, 4.4))
    for name in ("cnn", "lcs", "fk"):
        xs, ys, los, his = [], [], [], []
        for beta, h, regime in iter_conditions(cache):
            if (round(beta, 3), round(h, 3)) in excluded:
                continue
            scalars = cache[f"{beta:.3f}_{h:.3f}__{name}_scalars"]
            xs.append(beta)
            ys.append(scalars[1])
            los.append(scalars[1] - scalars[3])
            his.append(scalars[4] - scalars[1])
        order = np.argsort(xs)
        ax.errorbar(
            np.asarray(xs)[order], np.asarray(ys)[order],
            yerr=[np.asarray(los)[order], np.asarray(his)[order]],
            marker="o", ms=5, lw=0, elinewidth=1.2, capsize=2,
            color=CV_COLORS[name], label=CV_LABELS[name],
        )
    ax.set_xlabel(r"$\beta$")
    ax.set_ylabel(r"committor fidelity $\omega^2$")
    ax.grid(alpha=0.2)
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    print(f"Wrote {out_path}")


def plot_histogram_test(cache, beta: float, h: float, sizes, out_path: Path, width: float) -> None:
    """P(p_B | LGCS = n) at a ladder of cluster sizes, on the full labelled set."""
    stem = f"{beta:.3f}_{h:.3f}"
    lcs = cache[f"{stem}__lcs_full"]
    y = cache[f"{stem}__y_full"]

    fig, axes = plt.subplots(1, len(sizes), figsize=(3.0 * len(sizes), 3.2), sharey=True)
    axes = np.atleast_1d(axes)
    edges = np.linspace(0.0, 1.0, 21)

    for ax, size in zip(axes, sizes):
        mask = np.abs(lcs - size) <= width * size
        sample = y[mask]
        ax.hist(sample, bins=edges, color="#2CA02C", edgecolor="black", alpha=0.75)
        mean = float(np.mean(sample)) if sample.size else np.nan
        ax.axvline(mean, color="#D62728", lw=1.8, ls="--")
        ax.set_title(rf"LGCS $\approx {size:g}$" + "\n" +
                     rf"$n={sample.size}$, $\bar p_B={mean:.2f}$")
        ax.set_xlabel(r"$p_B$")
        ax.grid(alpha=0.2)

    axes[0].set_ylabel("count")
    fig.suptitle(rf"Histogram test, $\beta={beta:.3f}$, $h={h:.3f}$")
    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    print(f"Wrote {out_path}")


def summarise(cache, out_path: Path, excluded) -> None:
    columns = ["beta", "h", "regime"]
    for name in ("cnn", "lcs", "fk"):
        columns += [f"eta2_{name}", f"omega2_{name}", f"rms_resid_{name}",
                    f"omega2_lo_{name}", f"omega2_hi_{name}"]
    rows = [columns]
    store: dict[str, list[float]] = {name: [] for name in ("cnn", "lcs", "fk")}
    resid: dict[str, list[float]] = {name: [] for name in ("cnn", "lcs", "fk")}

    for beta, h, regime in iter_conditions(cache):
        row = [f"{beta:.3f}", f"{h:.3f}", regime]
        for name in ("cnn", "lcs", "fk"):
            scalars = cache[f"{beta:.3f}_{h:.3f}__{name}_scalars"]
            row += [f"{v:.6g}" for v in scalars[:3]] + [f"{scalars[3]:.6g}", f"{scalars[4]:.6g}"]
            if (round(beta, 3), round(h, 3)) not in excluded:
                store[name].append(float(scalars[1]))
                resid[name].append(float(scalars[2]))
        rows.append(row)

    out_path.write_text("\n".join(",".join(r) for r in rows) + "\n")
    print(f"Wrote {out_path}")

    print("\nCommittor fidelity (omega^2, 1 = coordinate determines p_B exactly)")
    print("and the RMS committor residual it leaves:")
    for name in ("cnn", "lcs", "fk"):
        values = np.asarray(store[name])
        residuals = np.asarray(resid[name])
        print(
            f"  {CV_LABELS[name]:10s} omega^2 median {np.median(values):.3f}"
            f"  range [{values.min():.3f}, {values.max():.3f}]"
            f"  | RMS residual median {np.median(residuals):.3f}"
        )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", default="figures")
    parser.add_argument("--regime-csv", default="h_beta_dn_up.csv")
    parser.add_argument("--n-bins", type=int, default=20)
    parser.add_argument("--n-boot", type=int, default=200)
    parser.add_argument("--fk-draws", type=int, default=32)
    parser.add_argument("--fk-seed", type=int, default=20240513)
    parser.add_argument("--seed", type=int, default=12345)
    parser.add_argument("--rebuild", action="store_true")
    parser.add_argument("--exclude", nargs="*", default=["0.511,0.028"])
    parser.add_argument("--example", default="0.550,0.070",
                        help="beta,h used for the per-condition example figures")
    parser.add_argument("--ladder", type=float, nargs="+", default=None,
                        help="LGCS values for the histogram test (default: spread around the median)")
    parser.add_argument("--ladder-width", type=float, default=0.1,
                        help="Fractional half-width of each LGCS window")
    args = parser.parse_args()

    excluded = set()
    for item in args.exclude:
        beta_str, h_str = item.split(",")
        excluded.add((round(float(beta_str), 3), round(float(h_str), 3)))

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    cache_path = out_dir / "revision_conditional_data.npz"

    if args.rebuild or not cache_path.exists():
        config = load_config("config.yaml")
        device = "cuda" if torch.cuda.is_available() else "cpu"
        print(f"Rebuilding conditional-committor cache on {device}...")
        conditions = load_conditions(Path(args.regime_csv))
        payload = build_cache(conditions, config, device, args)
        np.savez(str(cache_path), **payload)
        print(f"Wrote {cache_path}")

    cache = dict(np.load(str(cache_path), allow_pickle=True))

    beta_ex, h_ex = (float(v) for v in args.example.split(","))
    plot_conditional_curves(cache, beta_ex, h_ex, out_dir / "revision_conditional_curves.svg")
    plot_fidelity_summary(cache, out_dir / "revision_fidelity_vs_beta.svg", excluded)

    ladder = args.ladder
    if ladder is None:
        lcs = cache[f"{beta_ex:.3f}_{h_ex:.3f}__lcs_full"]
        ladder = list(np.quantile(lcs[lcs > 0], [0.3, 0.5, 0.7, 0.9]))
    plot_histogram_test(
        cache, beta_ex, h_ex, ladder,
        out_dir / "revision_histogram_test.svg", args.ladder_width,
    )
    summarise(cache, out_dir / "revision_fidelity_summary.csv", excluded)


if __name__ == "__main__":
    main()
