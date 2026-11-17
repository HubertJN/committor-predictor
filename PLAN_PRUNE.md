# PLAN_PRUNE: removing redundant features

Second plan file, separate from `PLAN.md` (which is implemented). Branch `rewrite-cleanup`.
Aim: rip out what is left over from the transition. Entries are added as they are agreed.

**Implemented 2026-11-17.** Choices taken: refit size_perimeter on demand (open question 3),
`nll` dropped from `fit_size_perimeter`, `select_cnn.write_config` requires the config file,
a table that does not match its file raises. Checks (scratch, one GASP run of 0.550_0.093,
99,840 rows): magnetisation, lgcs, cnn bit-identical to the existing table; size_perimeter
within 1.4e-4 (refit coefficients agree with the old CSV to ~1e-5 relative); fk identical at
lag 0, frames differ by noise only (mean difference 0.005 +- 0.015); a second build computes
nothing. `fit_lambda` gave NaN on every condition (zero-length first interval, 0 log 0);
fixed by dropping zero-length intervals; it then matches the old Fisher-scoring lambda and
se to 7e-8 on all 21 files, converged. Open question 2: yes, `output/` comes from the 16/4/1
models (logs/cnn_chain.log).

## `src/committor/paths.py`

### `PROVISIONAL_CNN` and the fallback in `cnn_config`

Why it is redundant: `PROVISIONAL_CNN` (64 channels, 3 CNN layers, 2 FC layers, full data,
no step count) was the stand-in for the CNN until stage 10 chose one. `config/cnn.json` is
now committed and sets every key (16, 4, 1, steps 12200, train_per_bin 50), so the
fallback never fires.

Changes:
- Delete `PROVISIONAL_CNN` and its comment (lines 26-28).
- `cnn_config()` returns the contents of `config/cnn.json` and nothing else
  (`json.loads(cnn_config_file().read_text())`). Update its docstring.
- A missing file or missing key now raises (`FileNotFoundError` / `KeyError`) instead of
  silently using a different network. No extra check is added.
- Module docstring: replace the stale checkpoint name `cnn_ch64_cn3_fc2_{tag}.pth` with
  the pattern `cnn_ch{channels}_cn{cnn_layers}_fc{fc_layers}_{tag}.pth`.

### `model_file` (same file)

- Keep the optional architecture arguments, since `train.py` and `select_cnn.py` use them.
- It now relies on the file being complete; nothing else changes.

## Callers to check

- `scripts/select_cnn.py`
  - `write_config` has `... if exists() else {}`. Decide: keep it (the file can be
    recreated from nothing) or require the committed file. Default: require it, and drop the branch.
  - Check the two-stage workflow (`--architecture` then data size) still runs in order with
    a complete starting file. `choose_data_size` reads `config["steps"]`, which stage one
    writes, so it should.
- `scripts/train.py`, `scripts/data_size.py`, `scripts/figures/data_size.py`,
  `scripts/figures/parameter_search.py`, `src/committor/database.py` (`_net`): they
  only read `cnn_config()` / `model_file()`, so no edits are expected. Confirm by search.
- Text that calls the CNN provisional: only `paths.py` (the constant, its comment and the
  `cnn_config` docstring, all covered above). The `scripts/train.py` docstring and
  `README.md` already describe `config/cnn.json`. The `PLAN.md` mentions are history; leave them.

## Open questions

1. The old 64/3/2 checkpoints in `models/` (not in this checkout): delete them once the
   16/4/1 models are trained, or leave them? They are never read after this change.
2. Do the numbers in `output/` (`fidelity.csv`, `rates.csv`, the `cnn` MSMs) come from the
   new models? `PLAN.md` does not say that retraining finished, so check before removing
   the old files.

## Verification (when implemented)

- `grep -rn -i provisional src scripts README.md` returns nothing.
- `python -c "from committor import paths; print(paths.cnn_config())"` prints the
  five keys of `config/cnn.json`.
- `paths.model_file("0.550_0.070")` gives `models/cnn_ch16_cn4_fc1_0.550_0.070.pth`.
- `scripts/train.py --help` shows the defaults from the config.
- `ruff check src scripts`.

## Size + perimeter fit: `size_perimeter_fit.csv` and its machinery

What exists now: building the `size_perimeter` column fits (a, b, c) on the training rows
(`coordinates.fit_size_perimeter`), writes them with `nll` and `n_train` to
`output/tables/size_perimeter_fit.csv` (`database._fit_size_perimeter`), and later reads
them back (`database.size_perimeter_fits`, `database._coefficients`) to evaluate the
coordinate on trajectories. `scripts/figures/size_perimeter.py` also reads the table.
The `size_perimeter` coordinate itself stays (it is in the ladder and the figures).

Why the file is redundant: the coefficients are a three-number function of the labelled
table, which is already on disk, so the CSV is a second copy of derived data that can
go stale (for example after a rebuild of the labelled set).

Proposed changes (recommended, to be confirmed):
- `paths.py`: delete `size_perimeter_fit_file`.
- `database.py`: delete `size_perimeter_fits` and `_fit_size_perimeter`, and drop the
  fitting step from `build_labelled` (lines 171-172). Replace `_coefficients` with a
  function that fits on the training rows when asked: it reads the labelled table and
  grids, takes the rows `split_labels` marks "train", and calls
  `coordinates.size_and_perimeter` and `fit_size_perimeter`. It returns only a, b, c.
  Update the module docstring (lines 15-16).
- `coordinates.py`: **`fit_size_perimeter` was rewritten by the user (uncommitted, 2026-11-16)
  and is not to be touched beyond the one edit below.** The new version minimises the
  soft-label cross-entropy `loss(w)` with `log_expit` and BFGS without an analytic
  gradient, standardising n and P and mapping the coefficients back. Work around it:
  take its signature `(features, pb)` and its return dict `{a, b, c, nll}` as they are.
  The only permitted edit is dropping `nll` from the returned dict and the docstring's
  Returns line. Its readers are the CSV and the printout of
  `scripts/figures/size_perimeter.py` (below), both changed here. If that edit is not
  wanted, leave the dict as it is; the new `_coefficients` in `database.py` can ignore the
  extra key. Do not reimplement the fit, and do not rewrite its docstring.
- `scripts/figures/size_perimeter.py`: take the fits from the new function instead of the
  CSV (`main`, line 88). The printed table (lines 89-90) lists `nll` and `n_train`, which
  the new function does not return: print tag, regime, a, b, c and b/a only. Plots stay as
  they are, since you are changing those yourself.
- `README.md`: remove the CSV from the step-1 outputs (line 51).
- Check that no script or table reads `size_perimeter_fit.csv` apart from the above
  (the search shows only `database.py` and the figure).

Open questions:
3. Is it enough to delete the file and refit on demand (cost: one extra fit per
   condition, a few seconds), or should the coefficients be dropped entirely by storing
   `size` and `perimeter` as columns in the labelled table and trajectory table, with the
   linear combination made at read time? The second removes the fit from the build but
   adds two columns and a second path to the figures.
4. Refit on demand needs the labelled grids, so building trajectory coordinates reads
   them. They are already read for the labelled step; does that matter for the trajectory
   step?

## `src/committor/brute_force.py`: `fit_lambda` now uses an existing minimiser

Done by the user (uncommitted, 2026-11-16); the function is not to be reworked.
`fit_lambda(n, times, K)` replaces the hand-written Fisher-scoring loop (initial guess,
halving step, tolerance, `max_iter`) with `scipy.optimize.minimize_scalar` on the
negative log-likelihood in `log(lambda)`, which keeps lambda positive. The standard error
is still `1 / sqrt(I)` with the Fisher information, now written
`I = sum remaining dt^2 exp(-lambda dt) / p`. It returns `(lam, se, converged)` as before.

Differences to work around:
- The signature lost `max_iter` and `tol`. The search found no caller of `fit_lambda`
  outside `brute_force.py` (only `rate_from_fraction`), so nothing else changes.
- It now raises `ValueError` when `K[-1] == 0`. `rate_from_fraction` already returns
  early when nothing nucleated, so it never gets there. Check that no other path
  calls `fit_lambda` with an all-zero count.
- `converged` is now `result.success` of the minimiser, not a tolerance test.

To do around it:
- The module docstring still describes the old method (my rewrite of 2026-11-16: the
  "Fisher scoring" section, the update rule, the halving step, the relative `tol`). Replace
  the "Likelihood", "Fisher scoring" and "Uncertainty" sections by a short description
  of the new method: the binomial likelihood, maximised over log(lambda) with
  `minimize_scalar`, and the Fisher information for the error. Keep the same formulas as
  the `fit_lambda` docstring and do not edit that docstring.
- Verify (when implemented): `rate_from_fraction` on every `nucleation_{tag}.npz` gives
  the old lambda and se to several digits, and `converged` is True for each. Take the old
  numbers from `git stash` or from `git show HEAD:src/committor/brute_force.py`.
- Check the all-nucleated case (`K[-1] == n`) and a case with only one nucleation, the
  edges of the old special handling.

## Merging of trajectory files and the extendable trajectory table

What exists now (stage 11 of `PLAN.md`): `scripts/merge_trajectories.py` merges GASP
trajectory files of one condition (extra lags of the same seeds, or extra seeds), and
`committor.database` is built so that a merge never changes a value already computed: two
sets of FK seeding offsets, and a trajectory table that is extended in place instead of
rebuilt. The 21 merged files already exist, are in GASP's layout and are read by
`committor.trajectories` as any other file, so the data does not change.

Why it is redundant: the merge was a way to add lags 1, 2, 4 and a second batch of slow-regime
seeds to files that had been generated and evaluated already. Once the merged files are the
inputs, nothing needs to extend them. Anything added later is generated in a single GASP run.

Changes:
- Delete `scripts/merge_trajectories.py`.
- `database.py`, FK seeding index:
  - delete `EXTRA_FRAME_OFFSET` and `EXTRA_BASIN_OFFSET`;
  - `frame_indices` becomes `OFFSET + traj * n_lags + k` with `n_lags` and `k` those of the
    file itself (`FRAME_OFFSET` for the seeded frames, `BASIN_OFFSET` for the basin frames),
    and the `base_lags`, `base_n_seeds`, `in_base` and `np.where` logic goes;
  - keep `FRAME_OFFSET` and `BASIN_OFFSET` (the labelled rows and the all-down start still
    use them).
- `database.py`, table extension:
  - drop the `else` branch of `build_trajectories` that merges the old table onto the new
    index (the `table.merge(old[...])` block and its "rows kept" log);
  - drop the `needed` argument and the NaN-masked evaluation from `_trajectory_column`;
  - drop the `fillna` in `build_trajectories`;
  - keep the column-level resume: an existing table with the same `traj` and `lag` is
    reused, and a column that is not complete is computed whole; `rebuild` stays.
  - If an existing table's rows do not match the file, raise an error that says to rebuild,
    instead of extending it.
- Module docstring of `database.py`: delete the paragraph about merging and the
  `base_lags` / `EXTRA_*` explanation of the FK seeding; say instead that the index is the
  flat index in the file.
- Not touched: `committor.trajectories` (it reads GASP's layout), and the extra attributes of
  the merged files (`base_lags`, `base_n_seeds`, `rng_seeds`, `merged_from`, `seed_batch`),
  which nothing reads once `frame_indices` is simplified.
- `PLAN.md` stage 11 stays as history.

Consequences to decide:
- **FK values change if the table is rebuilt.** The seeding index of every frame changes
  (it counted the lags of the file as GASP first wrote it), so a rebuilt `fk` column
  has different bond draws. The values agree statistically, and bit-reproducibility is not
  a goal, but the FK rates and fidelity move at the noise level. Rebuilding is 6-7 hours
  of coordinate evaluation for all conditions.
- **The existing `output/coordinates/*.parquet` are kept as they are** (decided
  2026-11-17). The code that computes the missing rows is gone, but a complete table is read
  as it stands.
- **Adding lags or seeds later** means regenerating the file with GASP and rebuilding the
  table. There is no cheap increment any more.

Decided (2026-11-17):
- The existing `output/coordinates/*.parquet` tables are kept as they are; nothing is
  rebuilt for this change. The `fk` column of those tables keeps the old seeding. Since the
  column is complete, the simplified code never recomputes it, so no condition mixes the
  two seedings. A new coordinate column added later gets the new index, which only matters
  if it is FK; use `rebuild` for a whole condition, never for part of one.
- Default for a table that does not match its file: raise an error saying to rebuild (not
  yet confirmed; the alternative is an automatic rebuild).

Verification (when implemented):
- `grep -rn "EXTRA_\|base_lags\|base_n_seeds\|merge_trajectories" src scripts README.md`
  returns nothing.
- On one small condition, in a scratch directory and not on `output/`: build the table
  with the new code and compare it with the existing one. `traj` and `lag` should match, the
  deterministic columns (`magnetisation`, `lgcs`, `size_perimeter`, and `cnn` with the
  same model) should be identical, and `fk` should agree in mean to the noise. This is a
  check of the code; no table in `output/` is replaced.
- `build_database.py --only trajectories` on a complete table computes nothing.
- `ruff check src scripts`.
