"""The two datasets built from GASP's files, which everything downstream reads.

Grids stay in HDF5. Numbers go in tables with one row per configuration and one
column per coordinate (committor.coordinates.NAMES).

Labelled set (output/labelled/)
-------------------------------
The configurations with a brute-force committor, from GASP's training file:
    grids_{tag}.hdf5     dataset grids, int8 +-1, shape (n, L, L); attrs L, beta, h
    labelled_{tag}.csv   row, pb, pb_err, then one column per coordinate
Row i of the table is grid i of the HDF5 file and row i of the GASP file. Only
the grids, pb and pb_err are taken from GASP. The train/validation/test split is
not stored: it is committor.training_data.split_labels(pb).

Building the size_perimeter column fits its coefficients on the training rows
and writes them, one row per condition, to output/tables/size_perimeter_fit.csv
(beta, h, a, b, c, the mean negative log-likelihood nll and the number of
training rows n_train); the trajectory table reads them from there.

Trajectory table (output/coordinates/trajectories_{tag}.parquet)
----------------------------------------------------------------
The coordinates of every configuration of GASP's trajectory file, whose grids
stay there:
    beta, h   the condition, the same on every row
    traj      trajectory id. Replica r of seed s is s * replicas + r. Replica r
              of basin run b, started from the all-down grid, is -(b * replicas + r) - 1.
    lag       sweeps since the start. Lag 0 is the starting configuration: the
              seed, copied onto each of its replicas, or the all-down grid.
    then one column per coordinate (float32)
Rows are sorted by (traj, lag) and every trajectory has every lag, so a column
reshapes to (n_trajectories, n_lags + 1); see read_trajectories.

If the trajectory file gains lags or seeds (scripts/merge_trajectories.py), the
build keeps the values of the rows the table already has and computes only the
new rows.

FK draws are seeded by a global index of the configuration (see
committor.coordinates.fk): the row for the labelled set (and so for the seeds,
which are rows of it), FRAME_OFFSET + the flat index [s, r, k] for the frames
and BASIN_OFFSET + the flat index for the basin frames, where k and the flat
index count the lags of the file as GASP first wrote it (attrs base_lags and
base_n_seeds of a merged file). Frames a merge added (new lags or new seeds)
take EXTRA_FRAME_OFFSET or EXTRA_BASIN_OFFSET + their flat index in the merged
file. The values therefore do not depend on how the work is split, and merging
does not change any value already computed.
"""

import logging

import h5py
import numpy as np
import pandas as pd

from committor import coordinates, paths, training_data, trajectories
from committor import model as modellib

logger = logging.getLogger(__name__)

FRAME_OFFSET = 10**9
BASIN_OFFSET = 3 * 10**9
EXTRA_FRAME_OFFSET = 5 * 10**9
EXTRA_BASIN_OFFSET = 7 * 10**9


def frame_indices(info, n_trajectories, basin=False):
    """FK seeding index of every frame, shape (n_trajectories, n_lags); see the module docstring.

    Parameters
    ----------
    info : dict
        From committor.trajectories.read_info.
    n_trajectories : int
        Seeds (or basin runs) times replicas.
    basin : bool
        Basin frames instead of seeded frames.
    """
    lags = np.asarray(info["lags"])
    base_lags = np.asarray(info["attrs"].get("base_lags", lags))
    base_n = int(info["attrs"].get("base_n_seeds", info["n_seeds"])) * info["replicas"]
    traj = np.arange(n_trajectories)[:, None]
    k_base = np.searchsorted(base_lags, lags)
    in_base = np.isin(lags, base_lags)[None, :] & (basin | (traj < base_n))
    original = (BASIN_OFFSET if basin else FRAME_OFFSET) + traj * len(base_lags) + k_base[None, :]
    extra = ((EXTRA_BASIN_OFFSET if basin else EXTRA_FRAME_OFFSET)
             + traj * len(lags) + np.arange(len(lags))[None, :])
    return np.where(in_base, original, extra)


def _net(tag, name):
    return modellib.load_model(paths.model_file(tag)) if name == "cnn" else None


def size_perimeter_fits():
    """output/tables/size_perimeter_fit.csv, one row per condition (empty if not yet written)."""
    path = paths.size_perimeter_fit_file()
    return pd.read_csv(path) if path.exists() else pd.DataFrame(
        columns=["beta", "h", "a", "b", "c", "nll", "n_train"])


def _coefficients(beta, h, name):
    """The fitted size_perimeter coefficients of the condition (beta, h); None for other names."""
    if name != "size_perimeter":
        return None
    fits = size_perimeter_fits()
    row = fits[np.isclose(fits["beta"], beta) & np.isclose(fits["h"], h)]
    if row.empty:
        raise ValueError(f"no size_perimeter fit for beta={beta}, h={h}; build the labelled set first")
    return row.iloc[0][["a", "b", "c"]].to_dict()


def _fit_size_perimeter(table, grids, beta, h):
    """Fit size_perimeter on the training rows and record the coefficients."""
    train = (training_data.split_labels(table["pb"]) == "train").to_numpy()
    fit = coordinates.fit_size_perimeter(coordinates.size_and_perimeter(grids[train]),
                                         table["pb"].to_numpy()[train])
    fits = size_perimeter_fits()
    fits = fits[~(np.isclose(fits["beta"], beta) & np.isclose(fits["h"], h))]
    row = pd.DataFrame([{"beta": beta, "h": h, **fit, "n_train": int(train.sum())}])
    fits = pd.concat([fits, row]) if len(fits) else row
    path = paths.size_perimeter_fit_file()
    path.parent.mkdir(parents=True, exist_ok=True)
    fits.sort_values(["beta", "h"]).to_csv(path, index=False)


# ---------------------------------------------------------------- labelled set

def build_labelled(tag, names=coordinates.NAMES, workers=1, rebuild=False):
    """Write the labelled pair of `tag`, adding the coordinates in `names` not yet in the table.

    Parameters
    ----------
    tag : str
    names : sequence of str
        Coordinates to add. "cnn" needs the trained model of the condition.
    workers : int
        Processes used for FK.
    rebuild : bool
        Recompute the coordinates in `names` even if the table has them (e.g.
        cnn after retraining); other columns are kept.

    Returns
    -------
    Path of the table.
    """
    source = paths.training_file(tag)
    header = training_data.read_header(source)
    beta, h = float(header["beta"]), float(header["h"])
    grids_path, table_path = paths.labelled_grids_file(tag), paths.labelled_file(tag)
    table_path.parent.mkdir(parents=True, exist_ok=True)

    grids = training_data.read_grids(source)
    if not grids_path.exists():
        with h5py.File(grids_path, "w") as f:
            f.create_dataset("grids", data=grids, compression="gzip", shuffle=True)
            f.attrs.update(L=int(header["L"]), beta=beta, h=h)

    if table_path.exists():
        table = pd.read_csv(table_path)
    else:
        attrs = training_data.read_attrs(source)
        table = pd.DataFrame({
            "row": np.arange(len(attrs)),
            "pb": attrs["pb"].to_numpy(),
            "pb_err": attrs["pb_err"].to_numpy(),
        })
    if rebuild:
        table = table.drop(columns=[name for name in names if name in table])
    for name in names:
        if name in table:
            continue
        if name == "size_perimeter":
            _fit_size_perimeter(table, grids, beta, h)
        table[name] = coordinates.evaluate(
            name, grids, beta=beta, indices=table["row"].to_numpy(),
            net=_net(tag, name), coefficients=_coefficients(beta, h, name), workers=workers,
        )
        table.to_csv(table_path, index=False)
        logger.info("[%s] labelled: %s done", tag, name)
    return table_path


def read_labelled(tag):
    """The labelled table of `tag`, one row per labelled configuration."""
    return pd.read_csv(paths.labelled_file(tag))


def read_labelled_grids(tag, rows=None):
    """Labelled grids of `tag` as int8 +-1, shape (n, L, L).

    Parameters
    ----------
    tag : str
    rows : array of int, optional
        Rows to return, in the order given. Default all.
    """
    with h5py.File(paths.labelled_grids_file(tag), "r") as f:
        grids = f["grids"][()]
    return grids if rows is None else grids[np.asarray(rows)]


def lattice_size(tag):
    """L of the grids of `tag`."""
    with h5py.File(paths.labelled_grids_file(tag), "r") as f:
        return int(f.attrs["L"])


def test_set(tag):
    """The held-out test configurations of the CNN of `tag`.

    Returns
    -------
    grids : numpy.ndarray of int8, shape (n, L, L)
    table : pandas.DataFrame
        The rows of the labelled table whose split is "test", in row order.
    """
    table = read_labelled(tag)
    table = table[training_data.split_labels(table["pb"]) == "test"]
    return read_labelled_grids(tag, table["row"].to_numpy()), table


# ---------------------------------------------------------------- trajectory table

def _trajectory_index(n_seeds, n_basin, replicas, lags):
    """traj and lag of every row, sorted by (traj, lag): basin runs first, then the seeds."""
    traj = np.concatenate((
        -np.arange(n_basin * replicas, 0, -1),
        np.arange(n_seeds * replicas),
    )).astype(np.int32)
    lag = np.concatenate(([0], lags)).astype(np.int16)
    return np.repeat(traj, lag.size), np.tile(lag, traj.size)


def _trajectory_column(tag, name, source, info, workers, needed=None):
    """One coordinate on the rows of the trajectory table, in table order.

    needed : numpy.ndarray of bool, optional
        Rows to compute (default all); the others are NaN. Only the frames of
        needed rows are evaluated; start values are evaluated whole (one per seed).
    """
    beta, h = float(info["attrs"]["beta"]), float(info["attrs"]["h"])
    replicas, n_lags = info["replicas"], len(info["lags"])
    net = _net(tag, name)
    coefficients = _coefficients(beta, h, name)
    n_basin = info["n_basin"] * replicas

    def evaluate(grids, indices):
        return coordinates.evaluate(name, grids, beta=beta, indices=indices, net=net,
                                    coefficients=coefficients, workers=workers)

    if needed is None:
        needed = np.ones((n_basin + info["n_seeds"] * replicas) * (n_lags + 1), dtype=bool)
    needed = needed.reshape(-1, n_lags + 1)
    # basin trajectory j has id -(j + 1), so ascending id is descending j
    need_basin, need_seeded = needed[:n_basin][::-1, 1:], needed[n_basin:, 1:]

    def frames(dataset, need, basin):
        """Values of the needed frames of `dataset`, shape (n * replicas, n_lags), NaN elsewhere."""
        values = np.full(need.shape, np.nan, dtype=np.float32)
        indices = frame_indices(info, need.shape[0], basin=basin)
        for s, block in trajectories.iter_frames(source, dataset=dataset):
            rows = slice(s.start * replicas, s.stop * replicas)
            mask = need[rows]
            if mask.any():
                flat = block.reshape(-1, n_lags, *block.shape[-2:])[mask]
                values[rows][mask] = evaluate(flat, indices[rows][mask])
        return values

    def with_start(start, later):
        """Rows (trajectory, lag): the start value of each trajectory, then its frames."""
        return np.column_stack((np.repeat(start, later.shape[0] // start.size), later))

    seeds = evaluate(trajectories.read_seeds(source), info["seed_index"])
    all_down = -np.ones((1, *trajectories.read_seeds(source).shape[1:]), dtype=np.int8)
    basin = with_start(evaluate(all_down, np.array([BASIN_OFFSET - 1])),
                       frames("basin_frames", need_basin, basin=True))
    seeded = with_start(seeds, frames("frames", need_seeded, basin=False))
    column = np.concatenate((basin[::-1], seeded)).astype(np.float32).ravel()
    return np.where(needed.ravel(), column, np.nan).astype(np.float32)


def build_trajectories(tag, names=coordinates.NAMES, workers=10, rebuild=False):
    """Write the trajectory table of `tag`, adding the coordinates in `names` not yet in it.

    A coordinate is computed on every configuration before the file is
    rewritten, so an interrupted build resumes at the first missing column.

    Parameters
    ----------
    tag : str
    names : sequence of str
    workers : int
        Processes used for FK.
    rebuild : bool
        Recompute the coordinates in `names` even if the table has them (e.g.
        cnn after retraining); other columns are kept.

    Returns
    -------
    Path of the table.
    """
    source = paths.trajectory_file(tag)
    info = trajectories.read_info(source)
    out = paths.coordinates_file(tag)
    out.parent.mkdir(parents=True, exist_ok=True)

    traj, lag = _trajectory_index(info["n_seeds"], info["n_basin"], info["replicas"], info["lags"])
    table = pd.DataFrame({
        "beta": np.float32(info["attrs"]["beta"]),
        "h": np.float32(info["attrs"]["h"]),
        "traj": traj,
        "lag": lag,
    })
    if out.exists():
        old = pd.read_parquet(out)
        same = (len(old) == len(table) and np.array_equal(old["traj"], table["traj"])
                and np.array_equal(old["lag"], table["lag"]))
        if same:
            table = old
        else:
            # the file gained lags or seeds: keep the rows the table has, NaN on the new ones
            columns = [c for c in old.columns if c not in table.columns]
            table = table.merge(old[["traj", "lag"] + columns], on=["traj", "lag"], how="left",
                                validate="one_to_one")
            missing = len(old) - (table[columns[0]].notna().sum() if columns else len(old))
            if columns and missing:
                raise ValueError(f"{out} has {missing} rows that {source} does not")
            logger.info("[%s] trajectories: %d rows kept, %d new", tag, len(old),
                        len(table) - len(old))
    if rebuild:
        table = table.drop(columns=[name for name in names if name in table])
    for name in names:
        if name in table and table[name].notna().all():
            continue
        needed = table[name].isna().to_numpy() if name in table else None
        values = _trajectory_column(tag, name, source, info, workers, needed=needed)
        table[name] = values if name not in table else table[name].fillna(
            pd.Series(values, index=table.index)).astype(np.float32)
        table.to_parquet(out, index=False)
        logger.info("[%s] trajectories: %s done (%d rows computed)", tag, name,
                    len(table) if needed is None else int(needed.sum()))
    return out


def read_trajectories(tag, name):
    """One coordinate along every trajectory of `tag`.

    Returns
    -------
    lags : numpy.ndarray of int, shape (n_lags + 1,), starting with 0
    seeded : numpy.ndarray, shape (n_seeds * replicas, n_lags + 1)
        Trajectories started from the seeds, in order of traj.
    basin : numpy.ndarray, shape (n_basin * replicas, n_lags + 1)
        Trajectories started from the all-down grid.
    """
    table = pd.read_parquet(paths.coordinates_file(tag), columns=["traj", "lag", name])
    n_lags = int((table["traj"] == table["traj"].iloc[0]).sum())
    values = table[name].to_numpy().reshape(-1, n_lags)
    is_basin = table["traj"].to_numpy().reshape(-1, n_lags)[:, 0] < 0
    return table["lag"].to_numpy()[:n_lags].astype(int), values[~is_basin], values[is_basin]
