#!/usr/bin/env python3
"""
Paired cross-modal self-retrieval of the BASE encoder on the protocol
test sample — the before/after-fine-tuning retrieval comparison (RQ1).

"Base" is the identical architecture with its published backbone and
randomly initialised (untrained) projection heads, seeded by cfg.seed,
which is exactly the state stage-1 training starts from: the comparison
isolates what stage-1 fine-tuning bought. No generator is loaded, no
run directory is touched; results go to
<root>/results_base_retrieval/<config>_base_paired.json.

Usage (inside a GPU job, from a model folder):
    python3 tools/base_retrieval.py --model clip --dataset mimic
"""
import argparse
import json
import logging
import os
import sys

# The script lives in tools/; its package lives one level up. Python
# puts the script's own folder on sys.path, not the working directory,
# so add the parent explicitly (TCSC job 1503844 failed on this).
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

logging.basicConfig(level=logging.INFO,
                    format="%(asctime)s %(levelname)-7s %(name)s | %(message)s",
                    datefmt="%H:%M:%S")
logger = logging.getLogger("base_retrieval")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--root", default=".")
    args = parser.parse_args()

    from medvision.config import EVAL_SAMPLE_SEED, build_config
    from medvision.adapters import build_adapter
    from medvision.datasets import load_recordset, plan_splits
    from medvision.evaluate import paired_retrieval_metrics
    from medvision.train import set_seed

    cfg = build_config(args.model, args.dataset, root=args.root)
    hf_cache = os.environ.get("HF_HOME")
    if hf_cache:
        cfg.hf_cache_dir = hf_cache

    set_seed(cfg.seed)  # fixes the untrained projection initialisation
    plan = plan_splits(cfg.dataset.hf_name, cfg.hf_cache_dir)
    test_set = load_recordset(cfg, "test", plan, cfg.max_eval_samples,
                              sample_seed=EVAL_SAMPLE_SEED)
    if not len(test_set):
        logger.error(f"{cfg.name}: empty test split")
        return 2
    logger.info(f"{cfg.name}: {len(test_set)} test records "
                f"(seed {EVAL_SAMPLE_SEED})")

    adapter = build_adapter(cfg, use_finetuned=False)
    adapter.load(generator=False)
    if adapter.encoder_tag != "base":
        logger.error(f"expected a base encoder, got '{adapter.encoder_tag}'")
        return 2

    metrics = paired_retrieval_metrics(adapter, test_set)
    record = {
        "config": cfg.name,
        "model": args.model,
        "dataset": args.dataset,
        "encoder": adapter.encoder_tag,
        "n_test": len(test_set),
        "eval_sample_seed": EVAL_SAMPLE_SEED,
        "projection_seed": cfg.seed,
        "paired_retrieval": metrics,
    }
    out_dir = os.path.join(args.root, "results_base_retrieval")
    os.makedirs(out_dir, exist_ok=True)
    out = os.path.join(out_dir, f"{cfg.name}_base_paired.json")
    with open(out, "w") as fh:
        json.dump(record, fh, indent=1, sort_keys=True)
    logger.info(f"written: {out}")
    logger.info(json.dumps(metrics, sort_keys=True))
    return 0


if __name__ == "__main__":
    sys.exit(main())
