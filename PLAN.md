# src/committor/training_data.py

## read_attrs

Return a `pandas.DataFrame` (columns `ATTR_COLUMNS`) instead of a dict of 1D arrays.

## uniform_subset

Rewrite with pandas: `pd.cut` the p_B values into bins (last bin closed at 1.0), then
`groupby("bin").sample(n=k, random_state=rng)` with `k` capped at the smallest group.
Bit-for-bit reproducibility with the old row selection is not required, only the same
behaviour: equal counts per p_B bin, bins smaller than `k` give all their rows.

Within each p_B bin, stratify on `lgcs` instead of drawing at random: sort the bin's rows by
`lgcs` and take `k` evenly spaced ranks (`np.linspace` over the sorted positions), so the
selection spreads over the whole cluster-size range. This replaces the random draw, so the
subset is deterministic and no random seed is needed.

## split

Replace the hand-written permutation with two sklearn `train_test_split` calls (test first,
then validation out of the rest), stratified on the p_B bin. `split` takes the subset's p_B
values and does its own binning (`pd.cut`, same bins as `uniform_subset`), so each of the
60/20/20 parts has equal counts per bin. The signature changes from `split(n)` to take p_B.
Drop the `math` import. `load_test_set` keeps using the test positions as `pos`.

## load_test_set

Return pandas for the labels, but not for the grids. The scalar columns (`pb`, `pb_exact`,
`pb_err`, `lgcs`, `pos`) go in a `DataFrame`, one row per test grid. The grids (64x64 spins,
512 bytes packed each) stay a separate `numpy` array of shape (n, L, L), row-aligned with the
DataFrame, because a DataFrame cell holding a 2D array is slow and awkward and torch and
numba need a stacked array anyway. Return them as a pair, `(grids, table)`. Update the
callers that index the old dict: `scripts/figures/committor_scatter.py`,
`scripts/figures/diff_fraction.py`, `scripts/figures/conditional_committor.py`.

# src/committor/grids.py

## pack

Remove. Nothing in `src/` or `scripts/` calls it (GASP does the packing).

## unpack

Avoid the temporaries: `np.unpackbits(packed, axis=-1, count=L * L, bitorder="little")`, then
`view(np.int8)` and convert to +-1 in place (`*= 2`, `-= 1`), then reshape. `count=` replaces
the `[..., : L * L]` slice.

Check `packed.shape[-1] == ceil(L * L / 8)` and raise a `ValueError` on mismatch, instead of a
confusing reshape error or silently wrong grids.

Update the module docstring: it no longer describes `pack`.

# src/committor/model.py

Backwards compatibility with existing checkpoints is dropped on the `rewrite-cleanup` branch.
Trained models must be retrained (about 3 h per condition) once the architecture keys change.

## ResidualCNNLayer

Replace `block1` and `block2` (the same `Sequential(SiLU, Conv2d)` twice) with a single
`nn.Sequential(SiLU, conv, SiLU, conv)`. This changes the state-dict keys. Add a one-line
docstring (what it computes, shapes in and out).

## ResidualLinearLayer, CNN

Add a one-line docstring to each. Drop the module docstring's warning that attribute names
must not change, since checkpoints are no longer kept compatible. Attributes can be renamed
freely.

## load_model

Split into `from_checkpoint(checkpoint, device)`, which builds the `CNN` from the saved sizes,
loads the weights and sets eval mode, and `load_model(path, device)`, which loads the file and
calls it. Use `from_checkpoint` in `scripts/parameter_search.py:57-60`, which rebuilds a model
by hand.

Try `torch.load(..., weights_only=True)`. The checkpoints are plain dicts of tensors and
numbers. Test on one real checkpoint before switching.

# src/committor/training.py

## load_labelled

Use the pandas `read_attrs` DataFrame. Pass `attrs["pb"].to_numpy()` to `uniform_subset`,
select rows with `.iloc[rows]` / `.to_numpy()` instead of `attrs["pb"][rows]`, and call `split`
with the p_B of the subset (its signature changes, see training_data.py). Grids stay a separate
int8 `numpy` array.

Open: keep the `dict` return, or return `(grids, table)` to match `load_test_set`.

## augment

Take and return the labels too: `augment(x, y)` returns `(x8, y8)` with the labels repeated in
the same order as the grids, so the layout is defined in one place. Remove the separate
`y_train.repeat(8, 1)` in `train`.

## batches

Remove the function and use a `torch.utils.data.DataLoader(TensorDataset(x_train, y_train),
batch_size=batch_size, shuffle=True)` inline in `train`, in place of the `batches(...)` loop.
Seed it with a `torch.Generator` from `seed` so the batch order stays tied to `seed`, and drop
the `np.random.default_rng` that only fed `batches`. Use `drop_last=True`, so no epoch ends on a
small batch that gives a noisy step; the dropped rows differ each epoch because of the shuffle.
Divide the epoch's training loss by the number of rows actually used, not `len(x_train)`.

## optimizer

Remove the function and build the optimiser inline in `train`:
`torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=weight_decay)`. One parameter group,
one decay. The split into decayed and non-decayed parameters is dropped: its `"bn"` test never
matched this model's names, and it was never tested whether the split helps. Remove the "bn" /
"bias" wording from the module docstring.

## _mean_loss

Remove the function. Evaluate the validation set with a second `DataLoader`
(`TensorDataset(x_valid, y_valid)`, `batch_size=batch_size`, `shuffle=False`) under
`torch.no_grad()`, with a summed loss, `nn.SmoothL1Loss(reduction="sum")`, and divide the total
by `len(x_valid)`. Do not use `drop_last` here, so every validation row is counted.

Use the same summed loss for training. Call `.backward()` on `loss / len(xb)`, the batch mean,
so the gradients keep their scale and the learning rate is unchanged. Add the unscaled summed
loss to the epoch total and divide by the rows used that epoch (this is what the `batches`
entry needs for `drop_last`).

## train

- `history`: build a list of row dicts (`{"epoch": ..., "train_loss": ..., "val_loss": ...}`)
  and return `pd.DataFrame(history)`, one row per epoch. This replaces the dict of arrays and
  the `zip(history, (...))` loop. Update the docstring and the callers of `train`
  (`scripts/train.py`, `scripts/parameter_search.py`).
- Epoch loss: accumulate the loss as a tensor (`total += loss.detach()`) and call `.item()`
  once per epoch, not on every step.
- Logging: replace the `log=print` parameter with the `logging` module (a module logger in
  `training.py`, `logger.info(...)` for the epoch lines). No tag handling inside `training.py`.
- `checkpoint` is left as it is for now.

# scripts/train.py

- Fix B023 by binding the loop variable with a default argument:
  `def save_periodic(epoch, net, val_loss, best, checkpoints=checkpoints):`.
- Logging: call `logging.basicConfig` once in `main`. Log a header line with the tag before each
  `train` call (conditions run one after another, so the lines after it belong to that tag), and
  drop the `log=lambda ...` argument. The epoch lines carry no tag. Convert the script's other
  `print(f"[{tag}] ...")` messages to `logging` the same way, keeping the tag in the text.
- `np.savez(checkpoints / "loss_history.npz", **history)` no longer works once `history` is a
  DataFrame. Use `history.to_csv(checkpoints / "loss_history.csv", index=False)`. Check that
  nothing else reads `loss_history.npz`.

# Notes for later

Consider dtypes for PyTorch. The grids are effectively binary (+-1), so int8 in memory, a
`dtype` argument on `unpack` / `read_grids`, or a smaller or packed representation up to the
model input could all save memory. Check where `training.py` and `model.py` convert to float.

Look into the memory of the augmented training set. 8 x 60% of the grids as float32 on the GPU
is about 790 MB. Keeping them as int8 and converting each batch would use a quarter of that.

Consider an equivariant CNN (for example a group-equivariant network for the square lattice's
8 symmetries, with the translations kept by circular padding) in place of the 8x augmentation.
That would put the symmetry in the model, remove the augmented copies and `augment`, and need
retraining and probably a new dependency.
