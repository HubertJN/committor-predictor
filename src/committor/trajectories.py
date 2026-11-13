"""Read MSM trajectory files written by GASP (tools/generate_msm_trajectories.py).

File layout (trajectories_{tag}.hdf5)
-------------------------------------
attrs         L, beta, h, replicas, nsms (seeds per GASP run), rng_seed, ...
lags          (n_lags,) sweeps at which frames were kept
seed_index    (n_seeds,) row of each seed in the training file
seed_attrs    (n_seeds, 4) training attrs of each seed
seed_weight   (n_seeds,) not read: the MSM counts are unweighted
seed_grids    (n_seeds, L*L/8) packed seed configurations
frames        (n_seeds, replicas, n_lags, L*L/8) packed frames
run_done      (n_runs,) bool
basin_frames  (nsms, replicas, n_lags, L*L/8) frames from all-down starts

Frame [s, r, k] is replica r of seed s after lags[k] sweeps. Replicas of one
seed are independent trajectories from the same starting configuration.
"""

import h5py

from committor import grids as gridlib


def read_info(path):
    """Return attrs, lags and seed metadata of a trajectory file.

    Raises
    ------
    ValueError
        If any GASP run in the file is unfinished.
    """
    with h5py.File(path, "r") as f:
        if not f["run_done"][()].all():
            raise ValueError(f"{path} is incomplete: rerun the GASP generator to finish it")
        return {
            "attrs": dict(f.attrs),
            "lags": f["lags"][()],
            "seed_index": f["seed_index"][()],
            "seed_attrs": f["seed_attrs"][()],
            "n_seeds": f["frames"].shape[0],
            "replicas": f["frames"].shape[1],
            "n_basin": f["basin_frames"].shape[0],
        }


def read_seeds(path):
    """Return the seed configurations, shape (n_seeds, L, L) int8."""
    with h5py.File(path, "r") as f:
        return gridlib.unpack(f["seed_grids"][()], int(f.attrs["L"]))


def iter_frames(path, block=None, dataset="frames"):
    """Yield (seed_slice, frames) in blocks of seeds.

    Parameters
    ----------
    path : str or Path
    block : int, optional
        Seeds per block. Default the file's nsms attribute, one GASP run.
    dataset : {"frames", "basin_frames"}

    Yields
    ------
    seed_slice : slice
    frames : numpy.ndarray of int8, shape (n_block, replicas, n_lags, L, L)
    """
    with h5py.File(path, "r") as f:
        L = int(f.attrs["L"])
        block = block or int(f.attrs["nsms"])
        d = f[dataset]
        for start in range(0, d.shape[0], block):
            s = slice(start, min(start + block, d.shape[0]))
            yield s, gridlib.unpack(d[s], L)
