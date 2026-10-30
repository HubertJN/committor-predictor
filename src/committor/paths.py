"""Where inputs and outputs live.

Inputs come from GASP and are never written to:
    {training_data}/gridstates_training_{tag}.hdf5   labelled training configurations
    {gasp_data}/trajectories/trajectories_{tag}.hdf5   MSM trajectories
    {gasp_data}/nucleation/nucleation_{tag}.npz  brute-force nucleated fractions
Trained models (scripts/train.py) live in
    {models}/cnn_ch64_cn3_fc2_{tag}.pth
and every other output goes under {results}: database/, msm/, figures/, tables/.

{training_data} defaults to data/training in this repo, {gasp_data} to the data
directory of a GPU_2DIsing checkout next to it. The roots can be overridden with
COMMITTOR_TRAINING_DATA, COMMITTOR_GASP_DATA, COMMITTOR_MODELS and
COMMITTOR_RESULTS.
"""

import os
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]

TRAINING_DATA = Path(os.environ.get("COMMITTOR_TRAINING_DATA", REPO / "data" / "training"))
GASP_DATA = Path(os.environ.get("COMMITTOR_GASP_DATA", REPO.parent / "GPU_2DIsing" / "data"))
MODELS = Path(os.environ.get("COMMITTOR_MODELS", REPO / "models"))
RESULTS = Path(os.environ.get("COMMITTOR_RESULTS", REPO / "results"))


def training_file(tag):
    return TRAINING_DATA / f"gridstates_training_{tag}.hdf5"


def trajectory_file(tag):
    return GASP_DATA / "trajectories" / f"trajectories_{tag}.hdf5"


def nucleation_file(tag):
    return GASP_DATA / "nucleation" / f"nucleation_{tag}.npz"


def model_file(tag, channels=64, num_cnn_layers=3, num_fc_layers=2):
    return MODELS / f"cnn_ch{channels}_cn{num_cnn_layers}_fc{num_fc_layers}_{tag}.pth"


def cv_file(tag):
    return RESULTS / "database" / f"cvs_{tag}.hdf5"


def master_file():
    return RESULTS / "database" / "database.hdf5"


def count_matrix_file(tag, cv):
    return RESULTS / "msm" / f"counts_{tag}_{cv}.npz"


def msm_file(tag, cv):
    return RESULTS / "msm" / f"msm_{tag}_{cv}.npz"


def figure_dir():
    return RESULTS / "figures"
