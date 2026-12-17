#!/usr/bin/env python3
"""
Evaluate one of the 8 configurations on its test split.

    python3 evaluate_model.py --model medgemma --dataset mimic --both
    python3 evaluate_model.py --model blip2    --dataset roco  --base

Three states, chosen by flag:

    (default)  the fine-tuned model, from best_model/
    --base     the published base weights, with their own index
    --both     both, plus the per-metric delta between them

`--both` is the base-versus-fine-tuned analysis: the same test split, the
same prompts, the same metrics, each model retrieving from an index built
by its own encoder. Per-sample predictions are written to CSV in either
case — `predictions_test.csv` and `predictions_test_base.csv`.

Asking for fine-tuned results without a checkpoint is an error rather
than a fallback. V1 fell back silently and reported base-model numbers in
a fine-tuned column.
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
from medvision.evaluate import evaluate, evaluate_both  # noqa: E402
from medvision.resume import (EXIT_INCOMPLETE,  # noqa: E402
                               TimeBudgetExceeded,
                               deadline_from_environment)

logger = logging.getLogger("evaluate_model")

HEADLINE = ("bleu_4", "rouge_l_f", "meteor", "cider", "bertscore_f",
            "clinical_f1", "hallucination_rate")


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Evaluate one model on one dataset's test split.")
    add_config_arguments(parser)
    state = parser.add_mutually_exclusive_group()
    state.add_argument("--base", action="store_true",
                       help="evaluate the published base weights")
    state.add_argument("--both", action="store_true",
                       help="evaluate base and fine-tuned, and report deltas")
    parser.add_argument("--mode", default="few_shot",
                        choices=["few_shot", "zero_shot"],
                        help="few_shot conditions on the top-3 retrieved "
                             "captions; zero_shot omits them")
    parser.add_argument("--rebuild-index", action="store_true",
                        help="rebuild the retrieval index even if one exists")
    args = parser.parse_args()

    cfg = config_from_args(args)
    which = "base+finetuned" if args.both else ("base" if args.base
                                                else "finetuned")
    log_file = args.log_file or os.path.join(cfg.paths.log_dir,
                                             f"eval_{which}.log")
    cfg.paths.ensure()
    configure_logging(log_file, args.quiet)

    logger.info("=" * 72)
    logger.info(describe_run(cfg, f"evaluating [{which}, {args.mode}]"))
    logger.info("=" * 72)
    log_token_source(cfg)

    deadline = deadline_from_environment(args.time_budget)
    logger.info(deadline.describe())

    try:
        if args.both:
            record = evaluate_both(cfg, mode=args.mode, deadline=deadline)
            logger.info("base vs fine-tuned:")
            logger.info(f"  {'metric':<22} {'base':>10} {'finetuned':>10} "
                        f"{'delta':>10}")
            for key in HEADLINE:
                base = record["base"].get(key)
                fine = record["finetuned"].get(key)
                if base is None or fine is None:
                    continue
                logger.info(f"  {key:<22} {base:>10.4f} {fine:>10.4f} "
                            f"{fine - base:>+10.4f}")
        else:
            record = evaluate(cfg, use_finetuned=not args.base,
                              mode=args.mode,
                              rebuild_index=args.rebuild_index,
                              deadline=deadline)
            logger.info(f"predictions: {record['predictions_csv']}")
    except TimeBudgetExceeded as stop:
        # Generated samples are journalled; the next link continues.
        logger.warning(f"INCOMPLETE: {stop}")
        logger.warning("  resubmit to continue; nothing is lost.")
        return EXIT_INCOMPLETE
    except Exception:
        logger.error(
            f"evaluation failed for {cfg.name}\n{traceback.format_exc()}")
        return 1

    return 0


if __name__ == "__main__":
    sys.exit(main())
