"""Merge GASP MSM trajectory files of one condition into one file.

Two kinds of addition to a --base file (GASP tools/generate_msm_trajectories.py):

--lags-from FILE...   the same seeds and run seeds, frames at other lags. GASP's
    random numbers do not depend on which sweeps are written out, so these are
    the same trajectories at other times. A lag present in more than one file
    must have bit-identical frames there (generate the extra lags together with
    one existing lag to prove the trajectories are the same).
--seeds-from FILE...  the same settings and the merged lag set, new seeds and run
    seeds (another --rng-seed): independent trajectories appended after the
    base seeds. Their basin_frames are not kept: the parent-basin reference
    (q_A) stays that of the base file.

The output has GASP's layout (committor.trajectories) with the merged lags, the
seeds of all files in order, and

    attrs["base_lags"], attrs["base_n_seeds"]   lags and seed count of --base,
        so that frames already in the base keep their FK seeding index
        (committor.database)
    attrs["rng_seeds"]     --rng-seed of the base and of each --seeds-from file
    attrs["merged_from"]   the input paths
    seed_batch (n_seeds,)  0 for the base seeds, i for the i-th --seeds-from file

The output is written to OUT.tmp, every frame and seed array is checked against
its input, and only then renamed to OUT.

Example:
    python scripts/merge_trajectories.py --base old/trajectories_0.550_0.093.hdf5 \\
        --lags-from short/trajectories_0.550_0.093.hdf5 --out merged/trajectories_0.550_0.093.hdf5
"""

import argparse
import datetime
import os
from pathlib import Path

import h5py
import numpy as np

SETTINGS = ("L", "beta", "h", "replicas", "nsms", "strata", "uniform_fraction", "exp_scale",
            "source")
SEED_ARRAYS = ("seed_index", "seed_attrs", "seed_weight", "seed_grids")


def require(condition, message):
    if not condition:
        raise SystemExit(f"cannot merge: {message}")


def same_settings(a, b, keys=SETTINGS):
    for key in keys:
        require(a.attrs[key] == b.attrs[key], f"{b.filename}: {key} differs from the base")


def check_inputs(base, lag_files, seed_files):
    """Validate the inputs; return the merged lags."""
    require(base["run_done"][()].all(), f"{base.filename} is incomplete")
    lags = set(base["lags"][()].tolist())
    for f in lag_files:
        require(f["run_done"][()].all(), f"{f.filename} is incomplete")
        same_settings(base, f, SETTINGS + ("rng_seed",))
        for key in ("seed_index", "seed_grids", "run_seed", "basin_seed"):
            require(np.array_equal(base[key][()], f[key][()]),
                    f"{f.filename}: {key} differs, so these are not the same trajectories")
        lags |= set(f["lags"][()].tolist())
    lags = np.array(sorted(lags), dtype=np.int64)
    used = {int(base.attrs["rng_seed"])}
    for f in seed_files:
        require(f["run_done"][()].all(), f"{f.filename} is incomplete")
        same_settings(base, f)
        require(np.array_equal(f["lags"][()], lags),
                f"{f.filename}: lags {f['lags'][()].tolist()} are not the merged lags {lags.tolist()}")
        require(int(f.attrs["rng_seed"]) not in used,
                f"{f.filename}: rng_seed {f.attrs['rng_seed']} already used")
        used.add(int(f.attrs["rng_seed"]))
    return lags


def merge_lags(sources, dataset, block, lags):
    """Frames of `block` from every lag source, on the merged lags.

    Where several sources have a lag, their frames must be identical.
    """
    out = None
    filled = np.zeros(len(lags), dtype=bool)
    for f in sources:
        frames = f[dataset][block]
        if out is None:
            out = np.empty(frames.shape[:2] + (len(lags),) + frames.shape[3:], dtype=np.uint8)
        for j, lag in enumerate(f["lags"][()]):
            k = int(np.searchsorted(lags, lag))
            if filled[k]:
                require(np.array_equal(out[:, :, k], frames[:, :, j]),
                        f"{f.filename}: frames at lag {lag} differ from another file's")
            else:
                out[:, :, k] = frames[:, :, j]
                filled[k] = True
    require(filled.all(), "some merged lag has no frames")
    return out


def write(out_path, base, lag_files, seed_files, lags):
    nsms, replicas = int(base.attrs["nsms"]), int(base.attrs["replicas"])
    nbytes = base["frames"].shape[-1]
    batches = [base] + seed_files
    n_seeds = sum(f["frames"].shape[0] for f in batches)
    with h5py.File(out_path, "w") as out:
        out.attrs.update(dict(base.attrs))
        out.attrs.update({
            "base_lags": base["lags"][()], "base_n_seeds": base["frames"].shape[0],
            "rng_seeds": np.array([int(f.attrs["rng_seed"]) for f in batches]),
            "merged_from": [str(Path(f.filename).resolve()) for f in [base] + lag_files + seed_files],
            "merged": datetime.datetime.now(tz=datetime.timezone.utc).isoformat(timespec="seconds"),
        })
        out["lags"] = lags
        for key in SEED_ARRAYS + ("run_seed", "run_done"):
            out[key] = np.concatenate([f[key][()] for f in batches])
        out["seed_batch"] = np.concatenate([np.full(f["frames"].shape[0], i)
                                            for i, f in enumerate(batches)])
        out["basin_seed"] = base["basin_seed"][()]
        out["basin_frames"] = merge_lags([base] + lag_files, "basin_frames", slice(None), lags)
        frames = out.create_dataset("frames", shape=(n_seeds, replicas, len(lags), nbytes),
                                    dtype=np.uint8, chunks=(1, replicas, len(lags), nbytes))
        n_base = base["frames"].shape[0]
        for start in range(0, n_base, nsms):
            block = slice(start, min(start + nsms, n_base))
            frames[block] = merge_lags([base] + lag_files, "frames", block, lags)
        offset = n_base
        for f in seed_files:
            n = f["frames"].shape[0]
            for start in range(0, n, nsms):
                stop = min(start + nsms, n)
                frames[offset + start:offset + stop] = f["frames"][start:stop]
            offset += n


def verify(out_path, base, lag_files, seed_files):
    """Every input frame and seed array is in the output, bit for bit."""
    with h5py.File(out_path, "r") as out:
        lags = out["lags"][()]
        nsms = int(base.attrs["nsms"])
        for f in [base] + lag_files:
            pos = np.searchsorted(lags, f["lags"][()])
            require(np.array_equal(out["basin_frames"][:, :, pos], f["basin_frames"][()]),
                    f"verify: basin frames of {f.filename}")
            for start in range(0, f["frames"].shape[0], nsms):
                block = slice(start, min(start + nsms, f["frames"].shape[0]))
                require(np.array_equal(out["frames"][block][:, :, pos], f["frames"][block]),
                        f"verify: frames of {f.filename}, seeds {block}")
        first = first_run = 0  # this batch's first seed and first GASP run in the output
        for i, f in enumerate([base] + seed_files):
            n, n_runs = f["frames"].shape[0], f["run_seed"].shape[0]
            for key in SEED_ARRAYS:
                require(np.array_equal(out[key][first:first + n], f[key][()]),
                        f"verify: {key} of {f.filename}")
            for key in ("run_seed", "run_done"):
                require(np.array_equal(out[key][first_run:first_run + n_runs], f[key][()]),
                        f"verify: {key} of {f.filename}")
            require((out["seed_batch"][first:first + n] == i).all(),
                    f"verify: seed_batch of {f.filename}")
            if i > 0:
                for start in range(0, n, nsms):
                    stop = min(start + nsms, n)
                    require(np.array_equal(out["frames"][first + start:first + stop],
                                           f["frames"][start:stop]),
                            f"verify: frames of {f.filename}, seeds {start}:{stop}")
            first += n
            first_run += n_runs
        require(first == out["frames"].shape[0] and first_run == out["run_seed"].shape[0],
                "verify: seed or run count")
        print(f"verified: {out['frames'].shape[0]} seeds x {out['frames'].shape[1]} replicas, "
              f"lags {lags.tolist()}")


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--base", type=Path, required=True)
    p.add_argument("--lags-from", type=Path, nargs="*", default=[])
    p.add_argument("--seeds-from", type=Path, nargs="*", default=[])
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    require(args.out.resolve() not in {x.resolve() for x in
                                       [args.base] + args.lags_from + args.seeds_from},
            "--out is one of the inputs")
    require(not args.out.exists(), f"{args.out} exists")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    tmp = args.out.with_name(args.out.name + ".tmp")
    base = h5py.File(args.base, "r")
    lag_files = [h5py.File(x, "r") for x in args.lags_from]
    seed_files = [h5py.File(x, "r") for x in args.seeds_from]
    lags = check_inputs(base, lag_files, seed_files)
    write(tmp, base, lag_files, seed_files, lags)
    verify(tmp, base, lag_files, seed_files)
    os.replace(tmp, args.out)
    print(args.out)


if __name__ == "__main__":
    main()
