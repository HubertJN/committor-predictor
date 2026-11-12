"""Choose the CNN architecture and training size, and write them to config/cnn.json.

--architecture: from output/tables/parameter_search.csv (scripts/parameter_search.py),
    the architecture with the fewest parameters whose validation residual is within
    --tolerance of the best. Also sets steps, the number of optimizer steps every
    later training uses: the search's epochs times the batches per epoch of the
    full training set of --tag.
--data-size: from output/tables/data_size.csv (scripts/data_size.py, at the current
    steps), the smallest train_per_bin whose validation residual is within
    --tolerance of the best, capped at the most every condition can offer, so all
    conditions train on the same amount of data.

Both print the candidates and the choice. The test-set columns are not used.

Example:
    python scripts/select_cnn.py --architecture
    python scripts/select_cnn.py --data-size
"""

import argparse
import json

import pandas as pd

from committor import conditions, database, paths, training

TOLERANCE = 0.001


def write_config(update):
    config = json.loads(paths.cnn_config_file().read_text()) if paths.cnn_config_file().exists() else {}
    config.update(update)
    paths.cnn_config_file().write_text(json.dumps(config, indent=2) + "\n")
    print(f"wrote {paths.cnn_config_file()}: {config}")


def within(table, tolerance):
    best = table["val_rms_residual"].min()
    return table[table["val_rms_residual"] <= best + tolerance], best


def choose_architecture(tag, tolerance):
    search = pd.read_csv(paths.parameter_search_file())
    near, best = within(search, tolerance)
    print(f"{len(search)} architectures; best validation residual {best:.4f}; "
          f"{len(near)} within {tolerance}:")
    print(near.sort_values(["params", "train_s"])[
        ["channels", "cnn_layers", "fc_layers", "params", "val_rms_residual", "val_omega2",
         "train_s"]].to_string(index=False))
    chosen = near.sort_values(["params", "train_s"]).iloc[0].to_dict()
    chosen = {k: int(chosen[k]) for k in ("channels", "cnn_layers", "fc_layers", "params")}
    n_train = len(training.load_labelled(tag)["train"])
    epochs = int(search["epochs"].iloc[0])
    steps = epochs * (8 * n_train // training.BATCH_SIZE)
    print(f"chosen: CNN({chosen['channels']}, {chosen['cnn_layers']}, {chosen['fc_layers']}), "
          f"{chosen['params']} parameters; steps = {epochs} epochs x "
          f"{8 * n_train // training.BATCH_SIZE} batches = {steps}")
    write_config({"channels": chosen["channels"], "cnn_layers": chosen["cnn_layers"],
                  "fc_layers": chosen["fc_layers"], "steps": int(steps)})


def choose_data_size(tolerance):
    config = paths.cnn_config()
    table = pd.read_csv(paths.data_size_file())
    table = table[table["steps"] == config["steps"]]
    near, best = within(table, tolerance)
    print(table[["train_per_bin", "n_train", "epochs", "val_rms_residual", "val_omega2"]]
          .to_string(index=False))
    smallest = int(near["train_per_bin"].min())
    cap = min(training.train_per_bin_available(database.read_labelled(c.tag)["pb"])
              for c in conditions.load_conditions())
    chosen = min(smallest, cap)
    print(f"best validation residual {best:.4f}; smallest size within {tolerance}: "
          f"{smallest} per bin; the most every condition offers: {cap}; chosen: {chosen}")
    write_config({"train_per_bin": chosen})


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    which = p.add_mutually_exclusive_group(required=True)
    which.add_argument("--architecture", action="store_true")
    which.add_argument("--data-size", action="store_true")
    p.add_argument("--tag", default="0.550_0.070")
    p.add_argument("--tolerance", type=float, default=TOLERANCE)
    args = p.parse_args()
    if args.architecture:
        choose_architecture(args.tag, args.tolerance)
    else:
        choose_data_size(args.tolerance)


if __name__ == "__main__":
    main()
