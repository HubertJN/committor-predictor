# committor-predictor

Learned committors as reaction coordinates for Markov state model (MSM) nucleation
rates in the 2D Ising model. The package reads data generated with GASP (training
grids with committors, MSM trajectory files, brute-force nucleation swarms) and
never calls GASP itself.

## Setup

```
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
```

## Layout

- `src/committor/` - the library
  - `conditions` - the (beta, h) table in `config/conditions.csv` and the LGCS/FK q_B bounds
  - `paths` - where GASP data, models and results live
  - `grids`, `training_data`, `trajectories` - readers for GASP output (`training_data` also
    holds the uniform-in-p_B subset and the 60/20/20 train/validation/test split)
  - `model` - the CNN committor and its predictions
  - `training` - CNN training: symmetry augmentation, AdamW + SmoothL1, best-validation checkpoint
  - `clusters` - LGCS and FK cluster sizes (both periodic boundaries)
  - `database` - every CV evaluated on every stored configuration, one HDF5 file per condition
  - `msm` - states, count matrices, lag selection, rates and bootstrap intervals
  - `analysis` - from the database to MSM rates for one condition and CV
  - `brute_force` - maximum-likelihood rates from nucleation swarms
  - `sigmoid` - the fitted map from cluster size to committor
  - `fidelity` - nonparametric committor statistics (eta^2, omega^2, residual scatter)
- `scripts/` - programs you run: `train.py`, `parameter_search.py`, `build_database.py`,
  `run_msm.py`, `fk_basin_bounds.py`, `figures/*.py`, `tables/*.py`
- `config/` - `conditions.csv`, and `published_lags.csv` (the lag of each published rate)
- `data/training/` - the GASP training files (not in git)
- `models/` - trained CNN weights and `parameter_search.csv` (not in git)
- `legacy/` - the original scripts, kept for reference (see `legacy/README.md`)

## Data locations

Set with environment variables, defaulting to paths next to this repository:

| variable              | default                  | contents                                          |
|-----------------------|--------------------------|---------------------------------------------------|
| `COMMITTOR_TRAINING_DATA` | `data/training`      | `gridstates_training_{tag}.hdf5` from GASP        |
| `COMMITTOR_GASP_DATA` | `../GPU_2DIsing/data`    | `trajectories/`, `nucleation/`                    |
| `COMMITTOR_MODELS`    | `models`                 | CNN weights                                       |
| `COMMITTOR_RESULTS`   | `results`                | `database/`, `msm/`, `figures/`, `tables/`        |

## Pipeline

1. GASP (outside this repo) writes the training file and the MSM trajectory file for a
   condition (`GPU_2DIsing/tools/generate_msm_trajectories.py`). Copy the training file
   into `data/training/`.
2. `python scripts/train.py --tags 0.550_0.070` trains the CNN committor (about 3 h for
   128 epochs on an RTX A2000).
3. `python scripts/build_database.py --tags 0.550_0.070` evaluates the CVs (cnn, lgcs,
   fk) on every seed and trajectory frame.
4. `python scripts/run_msm.py --tags 0.550_0.070` builds the MSMs and prints rates
   relative to brute force.
5. `python scripts/figures/<name>.py` draws a paper figure into `results/figures/`.
