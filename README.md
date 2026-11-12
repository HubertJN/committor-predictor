# committor-predictor

A fidelity ladder of reaction coordinates for nucleation in the 2D Ising model. Each
coordinate is scored on how much of the committor it keeps, and used to build a Markov
state model (MSM) whose nucleation rate is compared with brute force.

| coordinate       | what it is                                              |
|------------------|---------------------------------------------------------|
| `cnn`            | committor predicted by a convolutional network (p_B-NN) |
| `size_perimeter` | a n + b P + c, from the size n and perimeter P of the largest geometric cluster; (a, b, c) of a logistic model of p_B fitted by maximum likelihood per condition |
| `size_perimeter_its` | n + λ P, with λ chosen per condition without p_B: the value that maximises the MSM's slowest implied timescale |
| `lgcs`           | largest geometric cluster of up spins                   |
| `fk`             | mean largest Fortuin-Kasteleyn cluster (8 bond draws)   |
| `magnetisation`  | mean spin                                               |

The package reads data generated with GASP (labelled configurations with committors, MSM
trajectories, brute-force nucleation swarms) and never runs GASP itself.

## Setup

```
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
```

## Inputs

Read from `data/` (`COMMITTOR_DATA` overrides it); not in git.

| path                        | contents                                                    |
|-----------------------------|-------------------------------------------------------------|
| `data/training/`            | `gridstates_training_{tag}.hdf5`: grids with p_B, from GASP |
| `data/trajectories/`        | `trajectories_{tag}.hdf5`: MSM trajectories, from GASP      |
| `data/nucleation/`          | `nucleation_{tag}.npz`: brute-force nucleated fractions     |
| `data/transition_paths.npz` | brute-force transition path times                           |
| `models/`                   | CNN weights, one per condition                              |

A condition is a (beta, h) pair listed in `config/conditions.csv`; its tag is
`{beta:.3f}_{h:.3f}`, for example `0.550_0.070`.

Temporary: `data/training`, `data/trajectories`, `data/nucleation`,
`data/transition_paths.npz` and `models` are currently symlinks to other directories on
this machine. They are to be replaced by the files themselves (PLAN.md, stage 9).

## Pipeline

Everything is written under `output/` (not in git).

| step | command | writes |
|------|---------|--------|
| 1 | `python scripts/build_database.py --all --only labelled --coordinates size_perimeter lgcs fk magnetisation perimeter` | `output/labelled/`: `grids_{tag}.hdf5` and `labelled_{tag}.csv` (p_B and the coordinates of every labelled configuration); `output/tables/size_perimeter_fit.csv` (the fitted coefficients) |
| 2 | `python scripts/train.py --all` | `models/`: the CNN of each condition (about 3 h each; skipped where a model exists) |
| 3 | `python scripts/build_database.py --all` | the `cnn` column of the labelled tables, and `output/coordinates/trajectories_{tag}.parquet` (every coordinate on every trajectory frame; about 30 min per condition) |
| 4 | `python scripts/scan_size_perimeter.py --all` | `output/tables/size_perimeter_its_scan.csv` (the slowest implied timescale for every λ) and the `size_perimeter_its` column of both tables |
| 5 | `python scripts/run_msm.py --all` | `output/msm/`: count matrices, per-lag analysis, and `rates.csv` |
| 6 | `python scripts/tables/fidelity.py`, `python scripts/tables/rate_table.py` | `output/tables/` |
| 7 | `python scripts/figures/<name>.py` | `output/figures/<name>.svg` |

With trained models in place, `scripts/run_all.sh` runs steps 3 to 7.

## Figures

| script | shows |
|--------|-------|
| `nucleation.py` | MSM rate of every coordinate against brute force, all conditions |
| `fidelity_ladder.py` | rate error against committor fidelity; rate against selected lag |
| `conditional_committor.py` | mean and spread of p_B along each coordinate; omega^2; histogram test |
| `lagtime.py` | implied timescale and rate against lag |
| `its_diagnostic.py` | implied timescales of one condition, with the selected lag |
| `transition_path_time.py` | transition path times against the selected lags |
| `mle.py` | brute-force nucleated fraction with the fitted rate |
| `parameter_search.py` | CNN error over the architecture scan (`config/parameter_search.csv`) |
| `saliency.py` | what the CNN looks at, for two configurations with the same LGCS |
| `size_perimeter.py` | the two size and perimeter coordinates: p_B over (n, P) with the fitted isocommittor lines; the perimeter weight of each against the field; the timescale scan over λ |

## Layout

- `src/committor/`
  - `conditions`, `paths` - the conditions table and where files live
  - `grids`, `training_data`, `trajectories`, `brute_force` - readers for GASP output, the
    choice of the CNN's train/validation/test rows, and the brute-force rate fit
  - `coordinates` - the five coordinates, computed from grids
  - `model`, `training` - the CNN and how it is trained
  - `database` - builds and reads the labelled set and the trajectory table
  - `msm`, `analysis` - states, counts, lag selection and rates; the state bounds of each
    coordinate
  - `fidelity` - committor fidelity of a coordinate (eta^2, omega^2, residual scatter)
  - `plotting` - styles and result readers shared by the figure scripts
- `scripts/` - the programs of the pipeline table above, and `parameter_search.py`
- `config/` - `conditions.csv`, `parameter_search.csv`
