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
  - `paths` - where GASP data, models and output live
  - `grids`, `training_data`, `trajectories` - readers for GASP output (`training_data` also
    holds the uniform-in-p_B subset and the 60/20/20 train/validation/test split)
  - `model` - the CNN committor and its predictions
  - `training` - CNN training: symmetry augmentation, AdamW + SmoothL1, best-validation checkpoint
  - `coordinates` - the coordinates computed from grids: `cnn`, `lgcs`, `fk`, `magnetisation`,
    `neg_energy`
  - `database` - the labelled set (grids in HDF5, a CSV of p_B and every coordinate) and the
    trajectory table (a Parquet file of every coordinate on every trajectory frame)
  - `msm` - states, count matrices, lag selection, rates and bootstrap intervals
  - `analysis` - from the database to MSM rates for one condition and CV
  - `brute_force` - maximum-likelihood rates from nucleation swarms
  - `fidelity` - nonparametric committor statistics (eta^2, omega^2, residual scatter)
- `scripts/` - programs you run: `train.py`, `parameter_search.py`, `build_database.py`,
  `run_msm.py`, `fk_basin_bounds.py`, `figures/*.py`, `tables/*.py`
- `config/` - `conditions.csv`, and `parameter_search.csv` (the result of the architecture scan)
- `models/` - trained CNN weights (not in git)

## Data locations

Inputs are read from `data/` (`COMMITTOR_DATA` overrides it) and are not in git:

| path                              | contents                                       |
|-----------------------------------|------------------------------------------------|
| `data/training/`                  | `gridstates_training_{tag}.hdf5` from GASP     |
| `data/trajectories/`              | `trajectories_{tag}.hdf5` from GASP            |
| `data/nucleation/`                | `nucleation_{tag}.npz` from GASP               |
| `data/transition_paths.npz`       | brute-force transition path times              |
| `models/`                         | CNN weights                                    |

Outputs go under `output/`.

Temporary: `data/training`, `data/trajectories`, `data/nucleation`,
`data/transition_paths.npz` and `models` are currently symlinks to other directories on this
machine. They are to be replaced by the files themselves (PLAN.md, stage 9).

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
5. `python scripts/figures/<name>.py` draws a paper figure into `output/figures/`.
