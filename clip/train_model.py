#!/usr/bin/env python3
"""
Train one of the 8 configurations.

    python3 train_model.py --model medgemma --dataset mimic
    python3 train_model.py --model clip     --dataset roco  --smoke

Two stages run in order — contrastive alignment, then retrieval-conditioned
generation — and each keeps its best epoch on the *validation* split. The
final checkpoint is promoted to `runs/<model>_<dataset>/best_model/`, the
same directory name for all 8, which is what `evaluate_model.py` loads.

The test split is not opened here.
"""
from __future__ import annotations

import argparse
import logging
import os
import sys
import traceback

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from medvision.cli import (add_config_arguments, config_from_args,  # noqa: E402
                           configure_logging, describe_run,
                           log_token_source)
from medvision.resume import (EXIT_INCOMPLETE,  # noqa: E402
                               deadline_from_environment)
from medvision.train import train  # noqa: E402

logger = logging.getLogger("train_model")


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Train one model on one dataset (two-stage LoRA).")
    add_config_arguments(parser)
    args = parser.parse_args()

    cfg = config_from_args(args)
    log_file = args.log_file or os.path.join(cfg.paths.log_dir, "train.log")
    cfg.paths.ensure()
    configure_logging(log_file, args.quiet)

    logger.info("=" * 72)
    logger.info(describe_run(cfg, "training"))
    for key, value in cfg.describe().items():
        logger.info(f"  {key}: {value}")
    logger.info("=" * 72)
    log_token_source(cfg)

    deadline = deadline_from_environment(args.time_budget)
    logger.info(deadline.describe())

    try:
        record = train(cfg, deadline=deadline)
    except Exception:
        # The traceback goes to the log file as well as the terminal: a
        # SLURM job's terminal output is not always what gets read first.
        logger.error(f"training failed for {cfg.name}\n{traceback.format_exc()}")
        return 1

    s1, s2 = record["stage1"], record["stage2"]
    logger.info(
        f"stage 1: {s1['epochs'] and len(s1['epochs']) or 0} epoch(s) done, "
        f"best {s1['best_epoch']} (val {s1['best_val_loss']:.4f})"
    )
    logger.info(
        f"stage 2: {s2['epochs'] and len(s2['epochs']) or 0} epoch(s) done, "
        f"best {s2['best_epoch']} (val {s2['best_val_loss']:.4f})"
    )

    if not record.get("complete", False):
        # Not a failure: the walltime ran out with state saved. The
        # orchestrator reads this code and submits the next link.
        logger.warning(
            f"INCOMPLETE after {record.get('chain_links', 1)} job(s): "
            f"{record.get('stopped_at', 'walltime exhausted')}"
        )
        logger.warning(
            "  resubmit this configuration to continue; nothing is lost.")
        return EXIT_INCOMPLETE

    logger.info(f"best model: {record['best_model_dir']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
