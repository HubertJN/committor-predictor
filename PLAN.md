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

Still open:

- Training efficiency (agreed 2026-11-11), to try after the full run frees the GPU and before
  retraining. Every current model reached its best validation loss in the last 20 of 128
  epochs (105 to 127), so with a constant learning rate they were still improving.
  1. Learning-rate schedule (cosine or OneCycle) in place of the constant 1e-3, aiming for an
     equal or lower validation loss in fewer epochs.
  2. Mixed precision in training (`torch.autocast`, bf16 or fp16 with a `GradScaler`);
     inference already uses it. With it, `channels_last` memory format for the network and
     each batch (each site's channels contiguous, which tensor-core convolutions want), and
     `torch.backends.cudnn.benchmark = True` (cuDNN times its convolution algorithms once for
     the fixed batch shape that `drop_last` guarantees and keeps the fastest). Neither changes
     what is computed, but `benchmark` makes runs not bit-for-bit reproducible, so it stays off
     for the same-seed determinism check and on for real training (a flag in `train()`).
  3. `torch.compile` of the network, to fuse the circular padding, SiLU and residual adds
     around each convolution. Check it works on this torch version and what it gains.
  4. A random lattice symmetry per grid per batch in place of the 8 stored copies; an epoch
     becomes one pass over the unique grids (8x fewer steps), so the epoch count and the
     schedule (item 1) are set together.
  Check on one condition (0.550_0.070): epoch time and peak memory, the loss curves and the
  best validation loss against the current training, and the test-set fidelity. Items 1 and 4
  change the results, so they are decided before the 21 models are retrained. Items 2 and 3
  should change them only within noise.
- Consider a group-equivariant CNN for the 8 lattice symmetries in place of the 8x augmentation.

After retraining, in order: rebuild the `cnn` column of both tables for every condition
(stage 5), rerun the MSMs for `cnn` (stage 6),
recompute fidelity for every coordinate because the test set has changed (stage 7), and
redraw the figures (stage 8). The other coordinate columns and their MSMs are unaffected.
