"""The CV database: every CV evaluated on every stored configuration.

One file per condition (cvs_{tag}.hdf5) and a master file (database.hdf5)
that links them and holds a table of conditions. Grids themselves are not
copied; they stay in the GASP training and trajectory files, and each CV file
records which ones it was built from.

File layout (cvs_{tag}.hdf5)
----------------------------
attrs              beta, h, L, trajectory_file, training_file, fk_seed, fk_draws
lags               (n_lags,) as in the trajectory file
seed_index         (n_seeds,) row of each seed in the training file
{cv}/seeds         (n_seeds,) CV of each seed configuration
{cv}/frames        (n_seeds, replicas, n_lags) CV of each trajectory frame
{cv}/basin         (nsms, replicas, n_lags) CV of the basin reference frames
pb/seeds           (n_seeds,) true committor of each seed (from training attrs)
pb_err/seeds       (n_seeds,)

CVs
---
cnn        predicted committor of the CNN for this condition
lgcs       largest geometric cluster, periodic boundaries (as GASP)
lgcs_open  largest geometric cluster, open boundaries (as the original MSM
           scripts computed for trajectory end frames)
fk         mean largest FK cluster, FK_DRAWS draws (open boundaries)

FK values are seeded by a global frame index so they never depend on how the
work was split: frame [s, r, k] has index (s * replicas + r) * n_lags + k,
seeds have FK_SEED_OFFSET + training row, and basin frames have
FK_BASIN_OFFSET + their flat index.
"""

import h5py
import numpy as np

from committor import clusters, conditions, paths, trajectories
from committor import model as modellib

CVS = ("cnn", "lgcs", "lgcs_open", "fk")
FK_SEED_OFFSET = 10**9
FK_BASIN_OFFSET = 2 * 10**9


def _evaluate(cv, grids, beta, h, fk_indices, net, workers):
    """CV of each grid in a flat (n, L, L) batch."""
    if cv == "cnn":
        return modellib.predict(net, grids)
    if cv == "lgcs":
        return clusters.lgcs(grids, periodic=True)
    if cv == "lgcs_open":
        return clusters.lgcs(grids, periodic=False)
    if cv == "fk":
        return clusters.fk_parallel(grids, beta, h, indices=fk_indices, workers=workers)
    raise ValueError(f"unknown CV {cv!r}; expected one of {CVS}")


def build(tag, cvs=CVS, workers=10, log=print):
    """Evaluate `cvs` on the trajectory file of `tag` and write cvs_{tag}.hdf5.

    CVs already present in the file are skipped, so an interrupted build
    resumes and a new CV can be added to an existing file.

    Parameters
    ----------
    tag : str
    cvs : sequence of str
    workers : int
        Processes used for FK.
    log : callable

    Returns
    -------
    Path of the CV file.
    """
    traj_path = paths.trajectory_file(tag)
    info = trajectories.read_info(traj_path)
    beta, h = float(info["attrs"]["beta"]), float(info["attrs"]["h"])
    n_lags, replicas = len(info["lags"]), info["replicas"]
    out = paths.cv_file(tag)
    out.parent.mkdir(parents=True, exist_ok=True)

    with h5py.File(out, "a") as f:
        if "lags" not in f:
            f.attrs.update(
                beta=beta, h=h, L=int(info["attrs"]["L"]),
                trajectory_file=str(traj_path), training_file=str(paths.training_file(tag)),
                fk_seed=clusters.FK_SEED, fk_draws=clusters.FK_DRAWS,
            )
            f["lags"] = info["lags"]
            f["seed_index"] = info["seed_index"]
            f["pb/seeds"] = info["seed_attrs"][:, 2]
            f["pb_err/seeds"] = info["seed_attrs"][:, 3]

        for cv in cvs:
            if cv in f and f[cv].attrs.get("complete", False):
                log(f"[{tag}] {cv}: already built")
                continue
            net = modellib.load_model(paths.model_file(tag)) if cv == "cnn" else None
            g = f.require_group(cv)
            g.attrs["complete"] = False

            seeds = trajectories.read_seeds(traj_path)
            seed_idx = FK_SEED_OFFSET + info["seed_index"]
            if "seeds" in g:
                del g["seeds"]
            g["seeds"] = _evaluate(cv, seeds, beta, h, seed_idx, net, workers)

            for name, dataset, offset in (("frames", "frames", 0), ("basin", "basin_frames", FK_BASIN_OFFSET)):
                with h5py.File(traj_path, "r") as t:
                    shape = t[dataset].shape[:3]
                d = g.require_dataset(name, shape=shape, dtype="f8")
                done = g.require_dataset(f"{name}_done", shape=(shape[0],), dtype=bool)
                for s, frames in trajectories.iter_frames(traj_path, dataset=dataset):
                    if done[s].all():
                        continue
                    n = frames.shape[0] * replicas * n_lags
                    flat = frames.reshape(n, *frames.shape[-2:])
                    idx = offset + (s.start * replicas * n_lags) + np.arange(n)
                    d[s] = _evaluate(cv, flat, beta, h, idx, net, workers).reshape(-1, replicas, n_lags)
                    done[s] = True
                log(f"[{tag}] {cv}: {name} done")
            g.attrs["complete"] = True
    return out


def update_master(log=print):
    """Rewrite database.hdf5: a conditions table and a link to each existing CV file."""
    master = paths.master_file()
    master.parent.mkdir(parents=True, exist_ok=True)
    rows = []
    with h5py.File(master, "w") as f:
        for c in conditions.load_conditions():
            p = paths.cv_file(c.tag)
            if not p.exists():
                continue
            f[c.tag] = h5py.ExternalLink(p.name, "/")
            with h5py.File(p, "r") as cvf:
                built = [cv for cv in CVS if cv in cvf and cvf[cv].attrs.get("complete", False)]
            rows.append((c.beta, c.h, c.lgcs_qB, c.fk_qB, ",".join(built)))
        table = np.array(
            [(b, h, ql, qf, cv.encode()) for b, h, ql, qf, cv in rows],
            dtype=[("beta", "f8"), ("h", "f8"), ("lgcs_qB", "f8"), ("fk_qB", "f8"), ("cvs", "S64")],
        )
        f["conditions"] = table
    log(f"master file lists {len(rows)} conditions: {master}")
    return master


def read_attrs(tag):
    """Return the attrs of cvs_{tag}.hdf5 (beta, h, L, source files, FK settings)."""
    with h5py.File(paths.cv_file(tag), "r") as f:
        return dict(f.attrs)


def read_cv(tag, cv):
    """Return lags and the seed, frame and basin values of one CV.

    Returns
    -------
    dict with lags (n_lags,), seeds (n_seeds,), frames (n_seeds, replicas, n_lags)
    and basin (nsms, replicas, n_lags); basin is absent for pb and pb_err.
    """
    with h5py.File(paths.cv_file(tag), "r") as f:
        g = f[cv]
        if "frames" in g and not g.attrs.get("complete", False):
            raise ValueError(f"CV {cv!r} of {tag} is incomplete: rerun the database build")
        out = {"lags": f["lags"][()]}
        for name in ("seeds", "frames", "basin"):
            if name in g:
                out[name] = g[name][()]
        return out
