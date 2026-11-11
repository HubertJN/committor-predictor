"""Train the CNN committor for one or more conditions.

The best checkpoint (lowest validation loss) is written to
models/cnn_ch{channels}_cn{cnn_layers}_fc{fc_layers}_{tag}.pth; an existing
model is never overwritten unless --overwrite is given. The loss history of
every run is written to models/{tag}/loss_history.csv. With --save-interval N
the current and best checkpoints are also written there every N epochs.

Example:
    python scripts/train.py --tags 0.550_0.070
    python scripts/train.py --all --epochs 128
"""

import argparse
import logging

import torch

from committor import conditions, paths, training

logger = logging.getLogger("train")


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    which = p.add_mutually_exclusive_group(required=True)
    which.add_argument("--tags", nargs="+", help="conditions, e.g. 0.550_0.070")
    which.add_argument("--all", action="store_true", help="every condition in conditions.csv")
    p.add_argument("--channels", type=int, default=64)
    p.add_argument("--cnn-layers", type=int, default=3)
    p.add_argument("--fc-layers", type=int, default=2)
    p.add_argument("--epochs", type=int, default=training.EPOCHS)
    p.add_argument("--batch-size", type=int, default=training.BATCH_SIZE)
    p.add_argument("--lr", type=float, default=training.LR)
    p.add_argument("--weight-decay", type=float, default=training.WEIGHT_DECAY)
    p.add_argument("--per-bin", type=int, default=None,
                   help="rows drawn per p_B bin (default: the smallest bin's size, the most "
                        "that keeps the subset uniform; larger is allowed but not uniform)")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--save-interval", type=int, default=0, help="0: no periodic checkpoints")
    p.add_argument("--device", default=None)
    p.add_argument("--overwrite", action="store_true")
    args = p.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")

    tags = args.tags or [c.tag for c in conditions.load_conditions()]
    for tag in tags:
        out = paths.model_file(tag, args.channels, args.cnn_layers, args.fc_layers)
        if out.exists() and not args.overwrite:
            logger.info("[%s] %s exists; skipping (use --overwrite)", tag, out)
            continue
        data = training.load_labelled(tag, args.per_bin)
        logger.info("[%s] training: %d train (%d augmented), %d valid, %d test", tag,
                    len(data["train"]), 8 * len(data["train"]), len(data["valid"]),
                    len(data["test"]))
        checkpoints = paths.MODELS / tag
        checkpoints.mkdir(parents=True, exist_ok=True)

        def save_periodic(epoch, net, val_loss, best, checkpoints=checkpoints):
            if args.save_interval and (epoch == 1 or epoch % args.save_interval == 0):
                torch.save(training.checkpoint(net, epoch, val_loss),
                           checkpoints / f"model_{epoch:04d}.pth")
                torch.save(best, checkpoints / f"model_{epoch:04d}_best_{best['epoch']:04d}.pth")

        best, history = training.train(
            data, args.channels, args.cnn_layers, args.fc_layers, args.epochs,
            args.batch_size, args.lr, args.weight_decay, args.device, args.seed,
            on_epoch=save_periodic,
        )
        out.parent.mkdir(parents=True, exist_ok=True)
        torch.save(best, out)
        history.to_csv(checkpoints / "loss_history.csv", index=False)
        logger.info("[%s] best epoch %d, valid loss %.5f: %s", tag, best["epoch"],
                    best["val_loss"], out)


if __name__ == "__main__":
    main()
