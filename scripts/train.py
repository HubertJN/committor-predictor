"""Train the CNN committor for one or more conditions.

The final checkpoint (after the last epoch; see committor.training) is written to
models/cnn_ch{channels}_cn{cnn_layers}_fc{fc_layers}_{tag}.pth; an existing
model is never overwritten unless --overwrite is given. The loss history of
every run is written to models/{tag}/loss_history.csv. With --save-interval N
the current checkpoint is also written there every N epochs.

The architecture, training size (--train-per-bin) and length (--steps) default
to config/cnn.json (scripts/select_cnn.py), so `--all` alone retrains every
condition the same way.

Example:
    python scripts/train.py --tags 0.550_0.070
    python scripts/train.py --all
"""

import argparse
import logging
from pathlib import Path

import torch

from committor import conditions, paths, training

logger = logging.getLogger("train")


def main():
    config = paths.cnn_config()
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    which = p.add_mutually_exclusive_group(required=True)
    which.add_argument("--tags", nargs="+", help="conditions, e.g. 0.550_0.070")
    which.add_argument("--all", action="store_true", help="every condition in conditions.csv")
    p.add_argument("--channels", type=int, default=config["channels"])
    p.add_argument("--cnn-layers", type=int, default=config["cnn_layers"])
    p.add_argument("--fc-layers", type=int, default=config["fc_layers"])
    p.add_argument("--train-per-bin", type=int, default=config["train_per_bin"],
                   help="training rows kept per p_B bin (validation and test unchanged)")
    p.add_argument("--steps", type=int, default=config["steps"],
                   help="optimizer steps (sets the epochs); default from config/cnn.json")
    p.add_argument("--epochs", type=int, default=training.EPOCHS, help="used without --steps")
    p.add_argument("--batch-size", type=int, default=training.BATCH_SIZE)
    p.add_argument("--lr", type=float, default=training.LR)
    p.add_argument("--weight-decay", type=float, default=training.WEIGHT_DECAY)
    p.add_argument("--per-bin", type=int, default=None,
                   help="rows drawn per p_B bin (default: the smallest bin's size, the most "
                        "that keeps the subset uniform; larger is allowed but not uniform)")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--save-interval", type=int, default=0, help="0: no periodic checkpoints")
    p.add_argument("--device", default=None)
    p.add_argument("--models-dir", type=Path, default=paths.MODELS)
    p.add_argument("--overwrite", action="store_true")
    args = p.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")

    tags = args.tags or [c.tag for c in conditions.load_conditions()]
    for tag in tags:
        out = args.models_dir / paths.model_file(tag, args.channels, args.cnn_layers,
                                                 args.fc_layers).name
        if out.exists() and not args.overwrite:
            logger.info("[%s] %s exists; skipping (use --overwrite)", tag, out)
            continue
        data = training.load_labelled(tag, args.per_bin, args.train_per_bin)
        logger.info("[%s] training: %d train (%d augmented), %d valid, %d test", tag,
                    len(data["train"]), 8 * len(data["train"]), len(data["valid"]),
                    len(data["test"]))
        checkpoints = args.models_dir / tag
        checkpoints.mkdir(parents=True, exist_ok=True)

        def save_periodic(epoch, net, val_loss, checkpoints=checkpoints):
            if args.save_interval and (epoch == 1 or epoch % args.save_interval == 0):
                torch.save(training.checkpoint(net, epoch, val_loss),
                           checkpoints / f"model_{epoch:04d}.pth")

        final, history = training.train(
            data, args.channels, args.cnn_layers, args.fc_layers, args.epochs,
            args.batch_size, args.lr, args.weight_decay, args.device, args.seed,
            steps=args.steps, on_epoch=save_periodic,
        )
        out.parent.mkdir(parents=True, exist_ok=True)
        torch.save(final, out)
        history.to_csv(checkpoints / "loss_history.csv", index=False)
        logger.info("[%s] %d epochs, final valid loss %.5f (floor %.5f): %s", tag,
                    final["epoch"], final["val_loss"], history["val_floor"].iloc[-1], out)


if __name__ == "__main__":
    main()
