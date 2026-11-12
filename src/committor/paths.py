"""Where inputs and outputs live.

Inputs are read from {data} and never written to:
    {data}/training/gridstates_training_{tag}.hdf5   labelled configurations from GASP
    {data}/trajectories/trajectories_{tag}.hdf5      MSM trajectories from GASP
    {data}/nucleation/nucleation_{tag}.npz           brute-force nucleated fractions from GASP
    {data}/transition_paths.npz                      brute-force transition path times
Trained models live in
    models/cnn_ch64_cn3_fc2_{tag}.pth
and every output goes under output/.

{data} is the data directory of this repository; COMMITTOR_DATA overrides it.
"""

import os
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]

DATA = Path(os.environ.get("COMMITTOR_DATA", REPO / "data"))
MODELS = REPO / "models"
OUTPUT = REPO / "output"
CONFIG = REPO / "config"


def training_file(tag):
    return DATA / "training" / f"gridstates_training_{tag}.hdf5"


def trajectory_file(tag):
    return DATA / "trajectories" / f"trajectories_{tag}.hdf5"


def nucleation_file(tag):
    return DATA / "nucleation" / f"nucleation_{tag}.npz"


def transition_paths_file():
    return DATA / "transition_paths.npz"


def model_file(tag, channels=64, num_cnn_layers=3, num_fc_layers=2):
    return MODELS / f"cnn_ch{channels}_cn{num_cnn_layers}_fc{num_fc_layers}_{tag}.pth"


def parameter_search_file():
    return CONFIG / "parameter_search.csv"


def parameter_search_results_file():
    """The stage 10B search (scripts/parameter_search.py); replaces parameter_search_file."""
    return OUTPUT / "tables" / "parameter_search.csv"


def labelled_grids_file(tag):
    return OUTPUT / "labelled" / f"grids_{tag}.hdf5"


def labelled_file(tag):
    return OUTPUT / "labelled" / f"labelled_{tag}.csv"


def coordinates_file(tag):
    return OUTPUT / "coordinates" / f"trajectories_{tag}.parquet"


def count_matrix_file(tag, cv):
    return OUTPUT / "msm" / f"counts_{tag}_{cv}.npz"


def msm_file(tag, cv):
    return OUTPUT / "msm" / f"msm_{tag}_{cv}.npz"


def rates_file():
    return OUTPUT / "msm" / "rates.csv"


def fidelity_file():
    return OUTPUT / "tables" / "fidelity.csv"


def size_perimeter_fit_file():
    return OUTPUT / "tables" / "size_perimeter_fit.csv"


def figure_dir():
    return OUTPUT / "figures"
