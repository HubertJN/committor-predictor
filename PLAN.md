# Cleanup plan

Aim: a small package that takes GASP output to a fidelity ladder of coordinates. Each
coordinate gets a committor-fidelity score and an MSM nucleation rate compared with brute
force. No legacy code, no backwards compatibility, one data source, one script per figure.
Acceptance is by looking at the figures; numbers may differ from the old manuscript.

## Decisions

| Topic | Decision |
|---|---|
| Branch | `rewrite-cleanup`, in `committor-predictor-cleanup` |
| Trajectories | The regenerated 2,600-seed set (100 runs, uniform fraction 0.7), all 21 conditions |
| Conditions | All 21 are analysed and plotted. No exclusion list |
| Coordinates | `cnn`, `size_perimeter`, `lgcs`, `fk`, `magnetisation` (`neg_energy` dropped and `size_perimeter` added on 2026-11-12, stage 8d) |
| CNN | The 21 existing checkpoints are kept. Model keys, data subset and split are frozen |
| Training subset | Uniform in p_B, drawn at random within each p_B bin. It is never stratified on LGCS, now or after retraining: that would bias the test-set fidelity of `lgcs` and `fk` |
| FK | Periodic boundaries, mean largest cluster over 8 bond draws |
| Energy | Not a coordinate (stage 8d): its committor fidelity was near zero and its MSM bounds could not be set consistently |
| Size + perimeter | `size_perimeter` = a n + b P + c of the largest geometric cluster, the linear predictor of a logistic model of p_B fitted per condition by maximum likelihood on the training rows (stage 8d) |
| MSM counts | Unweighted. `seed_weight` in the trajectory files is not read |
| Lag | Shortest lag on a plateau of the slowest implied timescale (threshold 0.1). No published-lag table |
| States | 20 equal-width states for every coordinate, in its MSM scale: its own units, except `cnn` in log-odds (stage 8e) |
| Output | Everything the package writes goes under git-ignored `output/`: `labelled/`, `coordinates/`, `msm/`, `tables/`, and `figures/` for every figure |
| Data | One git-ignored `data/` folder. Symlinks for now, real files at the end (stage 9) |
| Figures kept | nucleation rates, rate table, conditional committor, fidelity ladder, lag sensitivity, ITS and rate against lag, ITS diagnostic, transition path time, MLE fit, parameter search, saliency |
| Figures dropped | cluster percolation, committor scatter, diff fraction, rate differences (the rate table covers it) |
| Saliency examples | The two test configurations with nearly equal LGCS whose committors differ most |

Consequences for the manuscript: "32 FK cluster calculations" becomes 8; the black exclusion
box and Section S8 (percolation) go; the sigmoid mapping goes.

## Rules for every stage

- One commit per stage, after the stated check passes and the listed output has been looked at.
- A stage does not start until the previous one is approved.
- `ruff check` passes on every file a stage changes before its commit, and on the whole
  repository from the end of stage 8 (the files not yet rewritten carry older lint errors).
- Nothing is read from outside this directory except through the `data/` and `models/` symlinks.

## Stage 1: strip and set up

Everything here, and in every later stage, happens in
`/tmp/phunsc/ising/committor-predictor-cleanup` on the `rewrite-cleanup` branch. The old
`committor-predictor` directory is only read (through the symlinks below) and is never
edited, committed to or deleted from.

Remove: `legacy/`, `config/published_lags.csv`, `src/committor/sigmoid.py`,
`scripts/fk_basin_bounds.py`, `scripts/figures/cluster_check.py`,
`scripts/figures/committor_scatter.py`, `scripts/figures/diff_fraction.py`,
`scripts/figures/rate_differences.py`. Keep `legacy/parameter_search.csv` by moving it to
`config/parameter_search.csv` (the result of the architecture scan, which is not rerun).

`paths.py`: one root for inputs, `data/` (`COMMITTOR_DATA` overrides it), with
`data/training/`, `data/trajectories/`, `data/nucleation/`, `data/transition_paths.npz`.
`models/` and `output/` stay in the repo. Drop the four separate environment variables.

Symlinks (temporary, removed in stage 9):

| Link | Target |
|---|---|
| `data/training` | `../committor-predictor/data/training` |
| `data/trajectories` | `../msm_f07_r100/trajectories` |
| `data/nucleation` | `../GPU_2DIsing/data/nucleation` |
| `data/transition_paths.npz` | `../GPU_2DIsing/committor-predictor/figures/revision_tpt_data.npz` |
| `models` | `../committor-predictor/models` |

`config/conditions.csv`: columns `beta, h, regime, lgcs_qB` only. The other stable-basin
bounds are derived (stage 6). `pyproject.toml`: add `pandas`, `pyarrow`; remove `pyyaml`,
`scikit-learn`.

The Python environment is `.venv/` in this directory (Python 3.11.5 from easybuild,
`pip install -e ".[dev]"`), not in git.

Check: the package imports; a one-off listing shows all 21 training, trajectory, nucleation
and model files resolve.

## Stage 2: readers

- `grids.py`: remove `pack`. `unpack` uses `count=L*L`, converts in place, and raises
  `ValueError` if the packed width is not `ceil(L*L/8)`.
- `training_data.py`: `read_attrs` returns a `DataFrame`. `load_test_set` returns
  `(grids, table)`. `uniform_subset` and `split` are **not** changed: the frozen checkpoints
  were trained on this subset and split, and the fidelity scores need the same held-out test set.
- `trajectories.py`: block size from the file's `nsms` attribute. `seed_weight` is not read.
- `brute_force.py`: unchanged apart from the path.

Check: the test-set rows of every condition are identical to those from the `rewrite` branch.

## Stage 3: coordinates

`clusters.py` becomes `coordinates.py`.

- `lgcs` and `fk` share one numba kernel: the largest component of the up-up bonds, each kept
  with probability p (p = 1 for `lgcs`, p = 1 - exp(-2 beta) for `fk`). Periodic boundaries.
- `fk`: 8 draws; one generator per grid, `default_rng([seed, index])`, gives all its draws;
  the `h` argument goes.
- `magnetisation(grids)`: mean spin.
- `neg_energy(grids, h)`: -(bond energy - h * magnetisation) per site, bonds by `np.roll`
  (GASP: H = -sum s_i s_j - h sum s_i, J = 1).
- One entry point, `coordinates.evaluate(name, grids, ...)`, used by the table build.

Check: `lgcs` and `magnetisation` equal the columns GASP stored in the training attrs, exactly,
for one condition. Timing of each coordinate on 10,000 grids is reported.

## Stage 4: CNN

- `model.py`: architecture and state-dict keys unchanged. Add docstrings and
  `from_checkpoint`. `weights_only=True` was tried and does not work: the checkpoints hold
  a numpy scalar (`val_loss`), so they are still unpickled in full.
- `training.py`, `scripts/train.py`: tidy without changing what is computed: `logging` in
  place of `log=print`, history as a `DataFrame` written to CSV on every run, `augment`
  returns the labels too, the B023 fix. The batching, optimiser and loss stay as they are.
- `scripts/parameter_search.py` uses `from_checkpoint`.

Check: all 21 checkpoints load, and a table of test-set RMSE per condition is printed
(expected about 0.01 to 0.02). Two epochs of training give the same losses as the `rewrite` branch.

## Stage 4b: model format and split (done after stage 8, ahead of retraining)

Brought forward from "Later" on 2026-11-11; the models are provisional (see "Later").

- `model.ResidualCNNLayer`: `block1` and `block2` merged into one `block`. The 21 checkpoints
  were converted outside the repo (keys `block1.1.*` to `block.1.*`, `block2.1.*` to
  `block.3.*`; `epoch` and `val_loss` as plain Python numbers) and written over the
  originals in `committor-predictor/models/`, where the untracked `models` link points. The
  old-format files are gone, so the old `committor-predictor` code no longer loads them.
  Checkpoints load with `weights_only=True`.
- `training_data.split_labels(pb, per_bin=None)` replaces `uniform_subset`, `split` and the
  old `split_labels`: 10 equal p_B bins; `per_bin` rows drawn per bin (default the smallest
  bin, the most that stays uniform; larger is allowed and takes every row of smaller bins);
  sklearn `train_test_split` stratified on the bin, test then validation, 60/20/20.
  `scripts/train.py --per-bin` replaces `--max-samples`; the old 10,000-row cap is gone.

Check: the converted models give exactly the predictions of the originals (21 models, random
grids; and the stored `cnn` column of the labelled set). Overlap check (old split vs new
test set, `cnn` column only, about 2 s): 58% of new test rows were in the old train or
validation sets, yet within each p_B bin their RMSE equals that of unseen rows (bin-balanced,
21 conditions pooled: 0.0098 seen vs 0.0099 unseen), and the median new-test RMSE is the old
one's to 0.4%. The overlap does not measurably inflate the `cnn` fidelity.

## Stage 5: labelled set and coordinate tables

This stage turns GASP's files into the two datasets everything downstream reads. Grids stay
in HDF5; numbers go in tables with one row per configuration and one column per coordinate.
`database.py` is rewritten around them, and `scripts/build_database.py` builds them.

### 5a. Labelled set (the configurations with a brute-force committor)

GASP's training file holds the grids and four attributes (magnetisation, LGCS, p_B, its
error) in one HDF5 file. It is converted, once per condition, into a pair in `output/labelled/`:

- `grids_{tag}.hdf5`: dataset `grids`, int8 +-1, shape (n, L, L), gzip-compressed, with
  attributes `L`, `beta`, `h`. Every row of the GASP file, in the same order. Nothing else.
- `labelled_{tag}.csv`: one row per grid, row-aligned with the HDF5 file. Columns `row`
  (position in both files), `pb`, `pb_err` (the target and its error), then one column per
  coordinate: `cnn`, `lgcs`, `fk`, `magnetisation`, `neg_energy`. Only the grids, `pb` and
  `pb_err` are taken from GASP; every other column is computed here.

The train/valid/test split is not stored. It is a function of `pb` alone (fixed seed; see
stage 4b), so `training_data.split_labels(pb)` returns it as a Series (train, valid, test, or
empty) whenever a reader needs it.

About 11,200 rows per condition, so CSV is small and opens anywhere. The table alone is
enough to train a model on tabulated data (coordinates in, `pb` out), and `split_labels`
gives it the same train/valid/test rows as the CNN; the grids file is only needed by models that see the spins.

Steps: read the GASP file; write the grids file; evaluate each coordinate on every grid (`cnn` from the
condition's checkpoint); write the CSV. A coordinate already in the CSV is not recomputed.

From here on, `training.load_labelled`, `training_data.load_test_set`, fidelity (stage 7),
the stable-basin bounds (stage 6) and the saliency selection (stage 8c) read this pair and
take their rows from `split_labels`. The GASP training file is read only by this conversion.

### 5b. Trajectory table (the configurations the MSM counts)

GASP's trajectory file holds, for each of 2,600 seeds, 128 replicas saved at 11 lags, plus
the all-down basin runs: about 3.7 million grids per condition. The grids stay there. The
coordinates of every one of them go in `output/coordinates/trajectories_{tag}.parquet`
(Parquet because of the size):

- Columns `beta`, `h`, `traj`, `lag`, then one per coordinate (float32).
- `traj = seed * replicas + replica`; the basin runs have negative ids (-1, -2, ...).
- `lag` in sweeps. Lag 0 is the starting configuration: its coordinates are computed once
  per seed and copied onto each replica (basin runs: the all-down grid).
- Sorted by `(traj, lag)` with every lag present, so a column reshapes to
  `(n_traj, n_lags + 1)`, which is what the MSM count needs.
- No p_B here: the seeds' committors are in the labelled table.

Steps: read the trajectory file's header; build the `(beta, h, traj, lag)` frame; for each
requested coordinate not yet a column, read the grids in blocks of `nsms` seeds, evaluate,
and add the column; write the file. A coordinate is computed in full before it is written,
so an interrupted build resumes at the next missing column. FK draws are seeded by a global
frame index, so the values do not depend on how the work was split.

### Removed

The per-condition `cvs_{tag}.hdf5` files, `database.hdf5` and `update_master`, the
`complete` and `*_done` flags, `read_cv`, `read_attrs`.

### Check

For one condition: `lgcs` in both tables equals the existing values exactly (GASP's stored
column; the existing 2,600-seed HDF5 database), `cnn` agrees to float32, and the grids file round-trips against the GASP file. You look at the head of
both tables. Then the full build for 21 conditions runs in the background (about 8 hours,
mostly FK on the trajectory frames).

## Stage 6: bounds, MSM and rates

- Parent bound q_A: the 0.85 quantile of the coordinate 8 sweeps after an all-down start
  (floor 0.01 for `cnn`), as now.
- Stable bound q_B: `cnn` 0.995; `lgcs` from `conditions.csv`; `fk` and `magnetisation` the
  mean of the coordinate over the labelled table's configurations with LGCS within 10% of `lgcs_qB`
  (straight-line fit when fewer than 20); `neg_energy` the 0.15 quantile over trajectory
  frames with LGCS above 0.5 L^2. The bounds are written, with the selected lag and the
  rate, to `output/msm/rates.csv` (one row per condition and coordinate).
- `msm.py`: `counts_from_values` takes the `(n_traj, n_lags + 1)` array. Remove `pi_first`,
  `pi_last` and the published-lag notes.
- `analysis.py`, `scripts/run_msm.py`: read the Parquet table; L from the training header.

Expected: `neg_energy` puts near-critical configurations inside the parent state, so its rate
should be poor. That is the bottom rung, not a bug.

Check: a rate table for five coordinates and 21 conditions. `cnn` and `lgcs` should be close
to the 3 November table (geometric means about 1.04 and 1.01).

## Stage 7: fidelity

`fidelity.py` reads the test rows (`split_labels`) of `labelled_{tag}.csv` and gives, for each coordinate,
the conditional mean and standard deviation of p_B in 20 equal-occupancy bins, eta^2, omega^2
and the residual scatter. One summary CSV, `output/tables/fidelity.csv`.

Check: `cnn` and `lgcs` medians close to 0.996 / 0.018 and 0.993 / 0.026 (same test set and models).

## Stage 8: figures and tables

One script per output, no `--source`, no imports between scripts. Shared styles and loaders
(markers, regime colours, reading rates and fidelity) go in `src/committor/plotting.py`.
Three commits, each after you have looked at the figures:

- 8a, ladder: `nucleation.py`, `rate_table.py`, `conditional_committor.py`, `fidelity_ladder.py`
  (rate error against residual scatter, and rate against selected lag).
- 8b, lag: `lagtime.py` (ITS and rate against lag), `its_diagnostic.py`, `transition_path_time.py`.
- 8c, supplement: `mle.py`, `parameter_search.py`, `saliency.py` (same-LGCS pair; reports the
  true and predicted committor only).

## Stage 8d: drop the energy, add size and perimeter (2026-11-12)

Reviewer request: a coordinate combining cluster size and perimeter, between LGCS and pB-NN.

- `neg_energy` is removed everywhere: the coordinate, its MSM bound rule, its plot style, and
  its columns, MSM files and rows in `output/`.
- `coordinates.size_and_perimeter`: size n and perimeter P (bonds from the cluster to down
  spins, holes included) of the largest geometric cluster. `fit_size_perimeter`: (a, b, c)
  of p_B = sigma(a n + b P + c) by maximum binomial likelihood on the training rows of the
  split. The coordinate is a n + b P + c (not the probability, so it does not saturate); its
  states and bounds follow the rules for `fk` and `magnetisation` (20 states, q_B tied to
  `lgcs_qB`). The coefficients are written to `output/tables/size_perimeter_fit.csv` when the
  labelled column is built, and read by the trajectory build.
- `scripts/figures/size_perimeter.py`: `size_perimeter_map` (labelled configurations in the
  (n, P) plane coloured by p_B, with the fitted isocommittor lines) and
  `size_perimeter_weights` (b / a for every condition).

- Tried and dropped (2026-11-12, the user's decision: use the fitted version only):
  `size_perimeter_its` = n + lambda P with lambda chosen without p_B, as the value that
  maximised the MSM's slowest implied timescale (lambda from -1 to 3; timescale averaged over
  the reference lag and its neighbours, then a running mean over lambda). Lambda came out
  positive at 19 of 21 conditions but was poorly fixed (0.1 to 1.7) because the timescale was
  nearly flat for lambda > 0 (gain over LGCS 0-9%); penalising P shortened it by up to 75%.
  Its fidelity was lower than the fitted one (median omega^2 0.984 against 0.992), its rate
  ratio geometric mean 1.002, median |ln r| 0.052. The code was removed (in git history at
  `40d4af3`).
- Results of the fitted coordinate (provisional CNN, full run): median omega^2 0.992 and
  residual 0.027, the same as LGCS (0.992, 0.026): the perimeter adds almost nothing about
  the committor beyond the size. b / a is small and positive at every condition (0.03 to
  0.18), the opposite sign to the nucleation energy 2P - 2hn (-1/h). Rate ratio geometric
  mean 1.017; median |ln r| 0.091 against 0.046 for LGCS, mostly from shorter selected lags
  (e.g. 128 against 512 at 0.550_0.070).
- Without the energy, the correlation of ln rate error with ln residual over the ladder is
  r = 0.11 (it was 0.61 with the energy, which drove it).

Check: n equals the stored `lgcs` on every labelled grid; P is right on hand-made grids (a
lone spin, a square, a stripe across the boundary, a cluster with a hole).

**To read (user's note, 2026-11-12): how choosing lambda by the implied timescale works** (for the dropped `size_perimeter_its`; kept in case it comes back).
- The variational principle for Markov processes: the slowest timescale of an MSM on any
  coordinate is at most the true one, so a longer one means a better coordinate. Noé and
  Nüske, Multiscale Model. Simul. 11, 635 (2013); Nüske et al., J. Chem. Theory Comput. 10,
  1739 (2014). For non-reversible or non-equilibrium data, VAMP: Wu and Noé, J. Nonlinear
  Sci. 30, 23 (2020). TICA, the linear-combination version: Pérez-Hernández et al., J. Chem.
  Phys. 139, 015102 (2013).
- Caveats for this use: the bound is proved for reversible equilibrium dynamics, and our
  data are short runs from chosen seeds with B made absorbing, so here it is a heuristic.
  With B absorbing, the slowest timescale is close to the mean time to leave A, so
  maximising it is close to choosing the lambda with the slowest MSM rate. That is only the
  right direction when the MSM overestimates the rate (as for `cnn` and `lgcs`, J/J_BF just
  above 1, but not `magnetisation` in the fast regime).
- For the fitted coordinate: likelihood maximisation of reaction coordinates, Peters and
  Trout, J. Chem. Phys. 125, 054108 (2006).
- The references are from memory: check them before citing.

## Stage 8e: one MSM construction for every coordinate (2026-11-12)

Prompted by reviewer 1, point 2. With the old setup pB-NN's short-lag timescale shortfall
(t_BF / t_1 at 8 sweeps) was larger than LGCS's in 18 of 21 conditions, the reverse of old
Fig. S2. Checks in the scratchpad showed the shortfall moves 5-10x with how the states are
cut, so it says little about coordinate quality; the literature treats short-lag timescales
as discretisation error and picks the lag on the plateau (Prinz et al. 2011).

Now every coordinate gets the same construction, which is standard: `msm.N_BINS` = 20
equal-width states between q_A and q_B; q_A the 0.85 quantile 8 sweeps after an all-down start
(no floor); q_B tied to `lgcs_qB` (the mean of the coordinate over labelled configurations
near it; LGCS itself uses `lgcs_qB`); the usual lag rule. The brute-force rate counts a
nucleation by the largest cluster (up_threshold 2048), so tying B to the LGCS bound keeps
the MSM's B consistent with the reference; in committor terms it is mean p_B of about 0.998
for every coordinate. The only per-coordinate choice is the scale: `cnn` is used as its
log-odds (`analysis.msm_scale`), the argument of the sigmoid as in likelihood-maximised
reaction coordinates (Peters and Trout); `size_perimeter` is already one. Removed:
`CNN_BINS` (40), `CNN_QB` (0.995), `CNN_QA_FLOOR` (0.01). The tables keep p.

Tested before the change (all coordinates; scratchpad):
- `cnn` in p with 20 equal states and no floor: J/J_BF 1.19 (1.64 slow), because equal
  states in p put the pre-barrier region into one state. In log-odds: 1.013, median |ln r|
  0.023, 95% within the 95% uncertainty; shortfall 4.3x / 20x (intermediate / slow), against
  LGCS 3.9x / 13x. Its q_A lands at p_B of about 0.0067, the committor level of LGCS's q_A.
- q_B from each coordinate's own stable mode (0.15 quantile of the flipped mode at the
  longest lag): rates 3.5-4.6x off for every coordinate, because that edge is the fully
  flipped lattice and the barrier falls into one or two of 20 states. B has to be the
  committed edge, not the stable phase.

## Stage 9: full run, README, data

- `README.md`: layout and the pipeline, start to finish.
- A clean run from the tables to every figure.
- Replace the symlinks with the real files (about 40 GB moved into `data/` and `models/`),
  after confirming with you.
- Reduce this file to the "Later" section below.

## Later: training changes and retraining

**Current models are provisional (decided 2026-11-11).** The 21 checkpoints were trained on
the old split (legacy `RandomState` subset and permutation, seed 42). They were converted to
the merged `ResidualCNNLayer` format (stage 4b) and are used for all analysis for now, with
the new split. 58% of the new test rows were in their training or validation sets; the stage
4b check found no measurable effect on the `cnn` fidelity, but all 21 models must still be
retrained on the new split before the paper. The `cnn` MSM rates (stage 6) do not use the
split.

Not part of stages 1 to 9. Retraining all 21 models takes about 3 h each on the RTX A2000
(83 s per epoch at 0.550_0.070, 128 epochs), about 63 GPU-hours in total; either left
running locally or sent to the GPU cluster. `scripts/train.py --all` is the only command the
cluster needs, with `data/training` copied over (the training files, not the trajectories).
The default `--per-bin` uses every row the uniform subset allows (about 8,100 per condition
at 0.550_0.070, close to the old 10,000 cap).

Training changes, done 2026-11-11 (the split and the merged layer in stage 4b):

- `training.py`: a `DataLoader` with `shuffle=True`, `drop_last=True` and a seeded
  `torch.Generator` for the training batches; a second, unshuffled loader for validation;
  `SmoothL1Loss(reduction="sum")`, with the batch mean back-propagated and the epoch losses
  exact means over all grids; one AdamW parameter group with a single weight decay (biases
  and the BatchNorm parameters are now decayed too). The `batches` and `optimizer` helpers
  are gone.
- Memory: grids stay int8 on the device, augmented, and each batch is converted to float32
  (peak GPU memory 2.5 GB for a full epoch).
- Check: the same seed gives identical losses, a different seed different ones (2 epochs,
  deterministic cuDNN); the checkpoint reloads with `weights_only=True`.

Superseded by stage 10 (2026-11-12): of the efficiency items, the cosine schedule and mixed
precision are adopted; `channels_last`, `cudnn.benchmark`, `torch.compile` and the random
symmetry per batch are dropped, to keep the training simple enough to write up. A
group-equivariant CNN stays a possible extension, not planned.

## Stage 10: CNN revamp and parameter search (agreed 2026-11-12)

Tests on 0.550_0.070 (scratchpad) showed a much smaller network is enough: CNN(16, 2, 2),
10,033 parameters against 230,721, trained 60 epochs with cross-entropy, matches the large
SmoothL1 model in fidelity on test configurations neither saw (omega^2 0.9971 against 0.9973,
residual 0.0185 against 0.0180; RMSE in p 0.0095 against 0.0076). Trained on 60 labelled
configurations it still reached omega^2 0.988 on the other 11,100.

Fixed for every stage:
- Output and loss: the network outputs the log-odds z (no final sigmoid; `model.predict`
  applies it, so p_B = sigmoid(z)); `BCEWithLogitsLoss`, summed per batch with the batch mean
  back-propagated. Targets smoothed to (k + 1/2) / (N + 1), with N = 4480 shots per labelled
  configuration (from the labels: the smallest non-zero p_B is 1/4480 and pb_err matches
  sqrt(p(1-p)/4480); the manuscript says 4096 and needs correcting). Smoothing bounds the
  targets at log-odds +-9.1, so the loss has a finite optimum and long training cannot drift.
  A 2,000-epoch run on 100 configurations stayed stable (largest |log-odds| 13-17, no NaN).
- Learning rate: AdamW from 1e-3, cosine-annealed to 1e-5 over the run.
- The model kept is the final one, not the best by validation: the validation loss is logged
  as a diagnostic only. (On small subsets the validation set is tiny, e.g. 20 configurations,
  and the best-by-validation epoch was noise: in the 2,000-epoch run it was slightly worse on
  the holdout than the final model.)
- Mixed precision (bf16 autocast) in training. Nothing else for speed.
- Metrics on the test set: omega^2 and residual (fidelity, as stage 7), RMSE in p
  (calibration), log-odds error for 0.01 < p_B < 0.99, and the spread of log-odds over the
  basin frames 8 sweeps after an all-down start. Also the cross-entropy against its floor,
  the mean entropy of the targets (about 0.48).

Stage A, training code (`model.py`, `training.py`, `scripts/train.py`): the loss, smoothing,
schedule, final-model rule and mixed precision above; the architecture as arguments. Check:
the provisional checkpoints give identical predictions through the new `predict`; a short
smoke run, then one full-data run of CNN(16, 2, 2) in bf16 against fp32 (same results within
noise, and the speed gain), and the final against the best-by-validation model.

Stage B, architecture search at 0.550_0.070, full data: channels 4, 8, 12, 16, 24, 32;
convolution blocks 1, 2, 3, 4 (receptive field 7, 11, 15, 19 sites); dense layers 0, 1, 2.
72 settings, one pass: one seed, 40 epochs (no refinement with more seeds; decided
2026-11-12). Chosen: the smallest network (fewest parameters) whose validation residual is
within 0.001 of the best validation residual; test-set numbers are for reporting only.
`scripts/parameter_search.py` is rewritten to run it, writing
`output/tables/parameter_search.csv`; `scripts/figures/parameter_search.py` redrawn from it;
`config/parameter_search.csv` (the old 256-architecture SmoothL1 scan) removed.

Stage C, data-size curve with the chosen network at 0.550_0.070 (`scripts/data_size.py`):
10, 25, 50, 100, 148, 250 and 488 (the most this condition offers) **training**
configurations per p_B bin. Only the training set shrinks (`load_labelled(train_per_bin=)`):
the validation and test sets stay those of the full split, so every size is scored on the
same configurations and no model's training rows are in the test set used for fidelity.
Every size trains for the same number of optimizer steps: 40 epochs of the full training
set at 0.550_0.070 (12,200 steps; ~2,000 epochs at 10 per bin), with the validation loss
computed about every 1% of the run. Chosen (`scripts/select_cnn.py --data-size`): the
smallest size whose validation residual is within 0.001 of the best, capped at 148, the
most every condition offers (set by 0.526_0.050, whose smallest p_B bin has 248 rows).

Stage D, retraining: every condition with the chosen architecture, the chosen number of
training configurations per bin and the same 12,200 steps (`scripts/train.py --all`, all
read from `config/cnn.json`); new files in `models/` (named by architecture, so the
provisional models are not overwritten). Then `build_database.py --all --coordinates cnn
--rebuild`, the `cnn` MSMs, fidelity, tables and every figure, including the redrawn
`parameter_search` and the new `data_size`.

The whole of B to D runs as one chain, `logs/run_cnn_chain.sh` (agreed 2026-11-12): it waits
for the search, then select architecture, smoke run, stage C, select size, smoke run,
retrain, rebuild, MSMs, tables, figures, stopping at the first failure; log in
`logs/cnn_chain.log`. After it, the rewrite and the referee response are complete: no
further scope.

Every stage starts with a short smoke run, reported before any long run; GPU runs one at a
time.

After retraining, in order: rebuild the `cnn` column of both tables for every condition
(stage 5), rerun the MSMs for `cnn` (stage 6),
recompute fidelity for every coordinate because the test set has changed (stage 7), and
redraw the figures (stage 8). The other coordinate columns and their MSMs are unaffected.

## Stage 11: lags 1, 2, 4 and more slow-regime trajectories (agreed 2026-11-13)

Asked for after stage 10, for the rate-against-lag figure (`scripts/figures/rate_lag.py`,
committed 8e4719f). Two additions to the GASP trajectory files, ending in one merged file per
condition:

- **Lags 1, 2 and 4 for all 21 conditions.** GASP's random numbers do not depend on which
  sweeps are written out: rerunning a batch with frames at 1, 2, 4, 8 gave lag-8 frames
  bit-identical to the stored ones (3328 of 3328 trajectories). So the unchanged generator,
  run again with `--lags 1 2 4 8` and the same defaults, gives the missing early frames of
  the same trajectories (9 s per condition). Lag 8 is generated too, as a per-condition proof:
  the merge requires its frames to be identical.
- **100 more GASP runs (2600 seeds x 128 replicas) for each of the 7 slow conditions**, with
  `--rng-seed 1`: independent seeds and trajectories, the same seed stratification. Seeds may
  coincide with batch 0 (drawn independently); the MSM counts condition on the start state,
  so this is harmless. Generated as lags 8 to 8192 plus a short run at 1, 2, 4, 8 and merged,
  like batch 0 (writing every sweep from lag 1 makes GASP twice as slow: 25 s per run
  against 13 s). Their basin frames are not kept: q_A stays that of batch 0.

Code: `scripts/merge_trajectories.py` (checks seeds, run seeds and settings, writes to a
`.tmp`, verifies every input frame and seed array bit for bit, then renames).
`committor.database`: frames already in the original file keep their FK seeding index,
frames a merge adds take `EXTRA_FRAME_OFFSET` / `EXTRA_BASIN_OFFSET`; an existing trajectory
table is extended (rows it has are kept, only new rows computed). GASP's own `.venv` was
damaged by the /tmp cleanup; generation runs from a fresh `/tmp/phunsc/ising/gasp-env`
(numpy 2.4.2, h5py 3.15.1, pyyaml) with the same `gasp-msm-build` module.

Smoke test (0.550_0.093): merged file verified; extended table: 4,033,536 old rows identical
in all five columns, 1,008,384 new rows, 407 s; FK recomputed from the merged file matches
the stored values; MSM on lags 1 to 8192: the rates at the 11 old lags unchanged, selected
lags unchanged for this condition.

Run as one chain (`logs/run_lags_chain.sh`, log `logs/lags_chain.log`): generate, merge and
delete the intermediate files per condition; point `data/trajectories` at
`msm_f07_r100/trajectories_merged` (the old `trajectories` folder, 38 GB, stays until you
say it can go); `build_database.py --all --only trajectories`; MSMs for every coordinate;
tables; every figure. About 2.6 h of GPU generation and 6-7 h of coordinate evaluation.

Expected changes: the lag selection may now pick lags below 8 (any rate in the rate table
can move); the short-lag numbers of the text are now at 1 sweep; the slow-regime error bars
should shrink by about 1/sqrt(2).

**Done 2026-11-13** (chain finished 22:39, no failures; 21 merged files, 63 GB). Lags 1-4
broke the lag selection: below 8 sweeps the slowest implied timescale is an intra-basin
relaxation (~10^3 sweeps), flat over 1, 2, 4, which the plateau test took for convergence
(5 of 105 selections, J/J_BF up to 173). Fixed by `msm.MIN_SELECTED_LAG = 8` (c1d1a7a): only
lags >= 8 are candidates, so the selection rule is the one used before, on the new data.
Results (geo mean J/J_BF, median |ln r|, outside the 95% interval): cnn 1.033, 0.050, 8;
size+perimeter 1.033, 0.047, 8; lgcs 1.025, 0.042, 7; fk 1.015, 0.027, 5; magnetisation
0.927, 0.074, 15. ln rate error vs ln residual r = 0.131. rate_lag: r = 0.82, mean
within-condition Spearman 0.86; median tau_min (sweeps, cnn/sp/lgcs/fk/mag) fast 2/8/8/32/256,
intermediate 32/128/128/256/1024, slow 256/256/256/512/2048. At 1 sweep the CNN's rate
overestimate is the smallest (3.6x against ~10x) but its ITS deficit is not (21x against
15-16x for lgcs and size+perimeter). `config/cnn.json` (stage 10 choice) committed with this
stage. This ends the work for the revision.

## Later: sliding-window counting (noted 2026-11-13, not planned)

Our counts use one pair per trajectory per lag: the start (a seed) and the frame tau
sweeps later. A count at lag tau therefore costs tau sweeps of simulation. The standard
alternative counts every pair of frames tau apart along a trajectory (a sliding window),
so one long trajectory gives many counts per lag; they are correlated, so errors come from
resampling whole trajectories, not counts (deeptime's estimators support both; its
"effective" count mode corrects for the correlation). Ways we could use it:

- **With the frames we have.** Frames sit at powers of 2 (1 to 8192 after stage 11), so the
  pair (2^a, 2^(a+1)) gives a second count at lag 2^a per trajectory, and (2^a, 2^b) gives
  lags 2^b - 2^a. At most about twice the counts, no new simulation; the extra pairs start
  from the evolved distribution, not the seeds, which an MSM allows.
- **Dense frames in new runs.** Frames every few sweeps (e.g. every 8) make every lag
  available from every trajectory, and counts at long lags become cheap: this attacks the
  slow-regime noise directly. Storing grids is the obstacle (8192 / 8 = 1024 frames of 512 B
  per trajectory, ~170 GB per condition at our trajectory count), so the coordinates would
  have to be evaluated as the frames come out (generate, evaluate, discard) and only their
  values stored.
- **Longer trajectories from the barrier region.** With sliding windows, a few long
  trajectories seeded near the transition state sample the barrier states repeatedly, which
  is what the slow-regime rate needs; the standard adaptive-sampling setup.
- **A standard-estimator check.** Sliding-window counts with deeptime's MSM estimator are
  the textbook construction; rates from it against ours would show the start-pair counting
  is not what sets our numbers.
- **The brute-force swarm.** If the nucleation runs record a magnetisation time series, a
  sliding-window magnetisation MSM could be built from them at no simulation cost.
