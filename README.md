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
pytest
```

## Layout

- `src/committor/` - the library
  - `conditions` - the (beta, h) table in `config/conditions.csv` and the LGCS/FK q_B bounds
  - `paths` - where GASP data, models and results live
  - `grids`, `training_data`, `trajectories` - readers for GASP output (`training_data` also rebuilds the CNN test split)
  - `model` - the CNN committor and its predictions
  - `clusters` - LGCS (periodic or open boundaries) and FK cluster sizes
  - `database` - every CV evaluated on every stored configuration, one HDF5 file per condition
  - `msm` - states, count matrices, lag selection, rates and bootstrap intervals
  - `analysis` - from the database to MSM rates for one condition and CV
  - `brute_force` - maximum-likelihood rates from nucleation swarms
  - `sigmoid` - the fitted map from cluster size to committor
- `scripts/` - programs you run: `build_database.py`, `run_msm.py`, `figures/*.py`
- `config/` - `conditions.csv`, and `published_lags.csv` (the lag of each published rate)
- `tests/` - pytest tests, one file per module
- `models/` - trained CNN weights
- `legacy/` - the original scripts, kept for reference (see `legacy/README.md`)

## Data locations

Set with environment variables, defaulting to paths next to this repository:

| variable              | default                  | contents                                          |
|-----------------------|--------------------------|---------------------------------------------------|
| `COMMITTOR_GASP_DATA` | `../GPU_2DIsing/data`    | `gridstates_training_*`, `trajectories/`, `nucleation/` |
| `COMMITTOR_MODELS`    | `models`                 | CNN weights                                       |
| `COMMITTOR_RESULTS`   | `results`                | `database/`, `msm/`, `figures/`                   |

## Pipeline

1. GASP (outside this repo) writes the training file and the MSM trajectory file for a
   condition (`GPU_2DIsing/tools/generate_msm_trajectories.py`).
2. `python scripts/build_database.py --tags 0.550_0.070` evaluates the CVs (cnn, lgcs,
   lgcs_open, fk) on every seed and trajectory frame.
3. `python scripts/run_msm.py --tags 0.550_0.070` builds the MSMs and prints rates
   relative to brute force.
4. `python scripts/figures/<name>.py` draws a paper figure into `results/figures/`.
