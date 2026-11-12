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

import json
import os
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]

DATA = Path(os.environ.get("COMMITTOR_DATA", REPO / "data"))
MODELS = REPO / "models"
OUTPUT = REPO / "output"
CONFIG = REPO / "config"

# the CNN used for the cnn coordinate until config/cnn.json chooses another (PLAN stage 10)
PROVISIONAL_CNN = {"channels": 64, "cnn_layers": 3, "fc_layers": 2,
                   "train_per_bin": None, "steps": None}


def training_file(tag):
    return DATA / "training" / f"gridstates_training_{tag}.hdf5"


def trajectory_file(tag):
    return DATA / "trajectories" / f"trajectories_{tag}.hdf5"


def nucleation_file(tag):
    return DATA / "nucleation" / f"nucleation_{tag}.npz"


def transition_paths_file():
    return DATA / "transition_paths.npz"


def cnn_config_file():
    return CONFIG / "cnn.json"


def cnn_config():
    """The CNN in use: channels, cnn_layers, fc_layers, train_per_bin and steps.

    Read from config/cnn.json (written by scripts/select_cnn.py), falling back to
    PROVISIONAL_CNN for keys it does not set.
    """
    config = dict(PROVISIONAL_CNN)
    if cnn_config_file().exists():
        config.update(json.loads(cnn_config_file().read_text()))
    return config


def model_file(tag, channels=None, num_cnn_layers=None, num_fc_layers=None):
    """Checkpoint of the CNN of `tag`; the architecture defaults to cnn_config()."""
    config = cnn_config()
    channels = config["channels"] if channels is None else channels
    num_cnn_layers = config["cnn_layers"] if num_cnn_layers is None else num_cnn_layers
    num_fc_layers = config["fc_layers"] if num_fc_layers is None else num_fc_layers
    return MODELS / f"cnn_ch{channels}_cn{num_cnn_layers}_fc{num_fc_layers}_{tag}.pth"


def parameter_search_file():
    """The architecture search (scripts/parameter_search.py)."""
    return OUTPUT / "tables" / "parameter_search.csv"


def data_size_file():
    """The data-size study (scripts/data_size.py)."""
    return OUTPUT / "tables" / "data_size.csv"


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
