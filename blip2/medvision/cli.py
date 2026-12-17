# medvision/cli.py
"""
Shared command-line plumbing for the two entry points.

Both drivers take the same arguments to name a configuration, so they are
parsed in one place: a flag that means one thing in `train_model.py` and
another in `evaluate_model.py` is a class of confusion worth designing
out.
"""
from __future__ import annotations

import argparse
import logging
import os
import sys
from typing import Optional

from .config import (ALL_CONFIGS, DATASETS, MODELS, StudyConfig, build_config,
                     describe_token_source)

#: A smoke run touches every code path on a handful of examples.
SMOKE_TRAIN = 8
SMOKE_EVAL = 4
SMOKE_INDEX = 16


def add_config_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--model", required=True, choices=sorted(MODELS),
                        help="which of the four models")
    parser.add_argument("--dataset", required=True, choices=sorted(DATASETS),
                        help="which of the two datasets")
    parser.add_argument("--root", default=".",
                        help="study root; runs/ is created under it")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--hf-cache", default=os.environ.get("HF_HOME"),
                        help="HuggingFace cache directory "
                             "(defaults to $HF_HOME)")
    parser.add_argument("--max-train", type=int, default=0,
                        help="cap the training split; 0 means all of it")
    parser.add_argument("--max-eval", type=int, default=0,
                        help="cap the validation/test splits")
    parser.add_argument("--max-index", type=int, default=0,
                        help="cap the retrieval corpus")
    parser.add_argument("--smoke", action="store_true",
                        help=f"tiny run ({SMOKE_TRAIN} train / {SMOKE_EVAL} "
                             f"eval) to exercise every code path")
    parser.add_argument("--time-budget", type=float, default=0.0,
                        metavar="SECONDS",
                        help="stop cleanly with this much walltime used, "
                             "saving state to resume; 0 asks SLURM how long "
                             "the job has left")
    parser.add_argument("--log-file", default=None)
    parser.add_argument("--quiet", action="store_true")


def configure_logging(log_file: Optional[str] = None,
                      quiet: bool = False) -> None:
    handlers: list = [logging.StreamHandler(sys.stdout)]
    if log_file:
        os.makedirs(os.path.dirname(os.path.abspath(log_file)), exist_ok=True)
        handlers.append(logging.FileHandler(log_file))
    logging.basicConfig(
        level=logging.WARNING if quiet else logging.INFO,
        format="%(asctime)s %(levelname)-7s %(name)s | %(message)s",
        datefmt="%H:%M:%S",
        handlers=handlers,
        force=True,
    )
    # These are informative once and noisy thereafter.
    for noisy in ("urllib3", "filelock", "datasets", "fsspec",
                  "huggingface_hub"):
        logging.getLogger(noisy).setLevel(logging.WARNING)


def config_from_args(args: argparse.Namespace) -> StudyConfig:
    """Resolve the configuration named on the command line."""
    cfg = build_config(args.model, args.dataset, root=args.root)
    cfg.device = args.device
    cfg.hf_cache_dir = args.hf_cache
    # The protocol caps are the defaults (see StudyConfig). A flag left
    # at 0 keeps them; a positive value overrides; -1 lifts the cap.
    for attr, value in (("max_train_samples", args.max_train),
                        ("max_eval_samples", args.max_eval),
                        ("max_index_samples", args.max_index)):
        if value:
            setattr(cfg, attr, 0 if value < 0 else value)
    if args.smoke:
        cfg.paths.smoke = True
        cfg.max_train_samples = SMOKE_TRAIN
        cfg.max_eval_samples = SMOKE_EVAL
        cfg.max_index_samples = SMOKE_INDEX
    return cfg


def describe_run(cfg: StudyConfig, action: str) -> str:
    """One banner line per run, so a log says what it was."""
    caps = []
    if cfg.max_train_samples:
        caps.append(f"train≤{cfg.max_train_samples}")
    if cfg.max_eval_samples:
        caps.append(f"eval≤{cfg.max_eval_samples}")
    if cfg.max_index_samples:
        caps.append(f"index≤{cfg.max_index_samples}")
    suffix = f"  [{', '.join(caps)}]" if caps else ""
    return (f"{action}: {cfg.model.label} on {cfg.dataset.label} "
            f"({cfg.name}){suffix}")


def log_token_source(cfg: StudyConfig) -> None:
    """
    Record where the gated-repo token came from — never the token.

    Only for configurations that need one. A 401 against a repository the
    user does have access to is otherwise a guessing game about which of
    several tokens was picked up.
    """
    if not cfg.model.gated:
        return
    source = describe_token_source()
    log = logging.getLogger("medvision.cli")
    if source == "not found":
        log.warning(
            f"{cfg.model.label} is gated and no HuggingFace token was found. "
            f"Set HF_TOKEN, or HF_TOKEN_FILE=/path/to/hf_token."
        )
    else:
        log.info(f"HuggingFace token: from {source}")


def config_count() -> int:
    return len(ALL_CONFIGS)
