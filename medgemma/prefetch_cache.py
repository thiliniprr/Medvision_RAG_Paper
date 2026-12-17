#!/usr/bin/env python3
"""
Fill the caches on the login node, so the compute nodes can work offline.

Roihu's GPU nodes have no internet. The jobs therefore run with
`HF_HUB_OFFLINE=1`, and anything not already in `$HF_HOME` is a hard
failure several minutes into a job rather than a download. This puts
everything there first, from a node that can reach the network.

    python3 prefetch_cache.py --check       # what is missing, no download
    python3 prefetch_cache.py --models      # the four models (~30 GB)
    python3 prefetch_cache.py --extras      # BERTScore and METEOR data
    python3 prefetch_cache.py --datasets    # MIMIC-CXR and ROCOv2 (large)
    python3 prefetch_cache.py --all

Run `--models --extras` first: they are quick and are what the smoke
test needs. The datasets are much larger, so run them in the background
and watch the log.

Weights are fetched with `snapshot_download`, which copies files without
building the model — a 4B model loaded on a login node would be both
slow and antisocial.
"""
from __future__ import annotations

import argparse
import os
import shutil
import sys
import time
from typing import List, Tuple

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from medvision.config import (BERTSCORE_MODEL, CLIP_GENERATOR_HF_NAME,
                              DATASETS, MODELS,  # noqa: E402
                              describe_token_source, hf_token)

#: Needed by METEOR, and by the tokenisers BERTScore uses.
NLTK_PACKAGES = ["punkt", "punkt_tab", "wordnet", "omw-1.4"]

#: Repositories that moved under an organisation. The bare names still
#: resolve for most endpoints, but their Xet storage path 404s:
#:     HTTP 404 .../api/models/roberta-large/xet-read-token/...
#: Both spellings are tried so a cache filled under either one works.
CANONICAL_NAMES = {
    "roberta-large": "FacebookAI/roberta-large",
    "roberta-base": "FacebookAI/roberta-base",
    "bert-base-uncased": "google-bert/bert-base-uncased",
    "gpt2": "openai-community/gpt2",
}


def download_attempts(name: str) -> List[Tuple[str, bool]]:
    """
    (repository, disable_xet) pairs to try, in order.

    Three attempts, each for a failure seen in practice:
      1. as asked, with Xet
      2. with Xet disabled — its storage endpoint 404s for some
         repositories while the ordinary CDN serves them fine
      3. under the canonical organisation-qualified name
    """
    attempts = [(name, False), (name, True)]
    canonical = CANONICAL_NAMES.get(name)
    if canonical and canonical != name:
        attempts.append((canonical, True))
    return attempts

failures: List[str] = []


def human(n: float) -> str:
    for unit in ("B", "KiB", "MiB", "GiB", "TiB"):
        if abs(n) < 1024:
            return f"{n:.1f} {unit}"
        n /= 1024
    return f"{n:.1f} PiB"


def directory_size(path: str) -> int:
    total = 0
    for root, _, files in os.walk(path):
        for name in files:
            try:
                total += os.path.getsize(os.path.join(root, name))
            except OSError:
                pass
    return total


def repo_names() -> List[Tuple[str, bool]]:
    """Every HuggingFace repo the study loads, and whether it is gated."""
    seen: dict = {}
    for spec in MODELS.values():
        seen.setdefault(spec.hf_name, spec.gated)
        if spec.gated:
            seen[spec.hf_name] = True
    # CLIP+MedGemma generates with MedGemma even though its own encoder
    # is CLIP, so that repo is needed whether or not MedGemma itself is
    # in the selection. Taken from config, not from the adapter: this
    # script's job is to run on a login node and report what the
    # environment lacks, and importing an adapter for one string made it
    # crash on `import numpy` before it could report anything.
    seen.setdefault(CLIP_GENERATOR_HF_NAME, True)
    return sorted(seen.items())


# ════════════════════════════════════════════════════════════════════

def fetch_model(name: str, gated: bool, cache_dir: str, check: bool) -> None:
    # A missing library here is a finding, not a crash: this script runs
    # on a login node precisely to discover what the environment lacks.
    try:
        from huggingface_hub import snapshot_download
    except ImportError as exc:
        print(f"  ✗ {name}: huggingface_hub is not installed ({exc})")
        failures.append(name)
        return
    try:
        from huggingface_hub.errors import LocalEntryNotFoundError
    except ImportError:          # older hub versions
        LocalEntryNotFoundError = OSError

    token = hf_token() if gated else None
    if gated and not token:
        print(f"  ✗ {name}: gated and no token found")
        failures.append(name)
        return

    if check:
        try:
            path = snapshot_download(name, cache_dir=cache_dir, token=token,
                                     local_files_only=True)
            print(f"  ✓ {name}  ({human(directory_size(path))} cached)")
        except (LocalEntryNotFoundError, OSError, ValueError):
            print(f"  · {name}: not cached")
            failures.append(name)
        return

    print(f"  … {name}")
    started = time.time()

    attempts = download_attempts(name)
    last_message = ""
    for attempt, (repo, disable_xet) in enumerate(attempts, start=1):
        previous = os.environ.get("HF_HUB_DISABLE_XET")
        if disable_xet:
            os.environ["HF_HUB_DISABLE_XET"] = "1"
        try:
            path = snapshot_download(repo, cache_dir=cache_dir, token=token)
        except Exception as exc:  # noqa: BLE001
            last_message = str(exc).split("\n")[0][:200]
            if attempt < len(attempts):
                next_repo, next_no_xet = attempts[attempt]
                if next_repo != repo:
                    reason = f"retrying as {next_repo}"
                elif next_no_xet and not disable_xet:
                    reason = "retrying with Xet disabled"
                else:
                    reason = "retrying"
                print(f"     attempt {attempt} failed "
                      f"({last_message[:90]}); {reason}")
            continue
        finally:
            if previous is None:
                os.environ.pop("HF_HUB_DISABLE_XET", None)
            else:
                os.environ["HF_HUB_DISABLE_XET"] = previous

        label = repo if repo == name else f"{name} -> {repo}"
        print(f"  ✓ {label}  {human(directory_size(path))} in "
              f"{time.time() - started:.0f}s")
        return

    print(f"  ✗ {name}: {last_message}")
    if gated:
        print("     A 401/403 means the token is valid but this account "
              "has not been granted the repository.")
    failures.append(name)


def fetch_dataset(key: str, cache_dir: str, check: bool) -> None:
    spec = DATASETS[key]
    try:
        from datasets import load_dataset, load_dataset_builder
    except ImportError as exc:
        print(f"  ✗ {spec.hf_name}: the datasets library is not installed "
              f"({exc})")
        failures.append(spec.hf_name)
        return
    if check:
        try:
            builder = load_dataset_builder(spec.hf_name, cache_dir=cache_dir)
            splits = builder.info.splits or {}
            if builder.cache_dir and os.path.isdir(builder.cache_dir):
                size = directory_size(builder.cache_dir)
                print(f"  ✓ {spec.hf_name}  ({human(size)} cached; splits: "
                      f"{', '.join(sorted(splits))})")
            else:
                print(f"  · {spec.hf_name}: metadata only, rows not cached")
                failures.append(spec.hf_name)
        except Exception as exc:  # noqa: BLE001
            print(f"  · {spec.hf_name}: {str(exc).split(chr(10))[0][:120]}")
            failures.append(spec.hf_name)
        return

    print(f"  … {spec.hf_name} (large — this is the slow one)")
    started = time.time()
    try:
        ds = load_dataset(spec.hf_name, cache_dir=cache_dir)
    except Exception as exc:  # noqa: BLE001
        print(f"  ✗ {spec.hf_name}: {str(exc).split(chr(10))[0][:200]}")
        failures.append(spec.hf_name)
        return
    rows = {name: len(split) for name, split in ds.items()}
    print(f"  ✓ {spec.hf_name}  {rows}  in {time.time() - started:.0f}s")


def fetch_extras(cache_dir: str, check: bool) -> None:
    # BERTScore's model goes under <cache>/hub, NOT the cache root the
    # study's own models use: bert_score loads it through transformers
    # with no explicit cache path, and that lookup reads $HF_HOME/hub.
    # Prefetched to the root, it is invisible to an offline compute
    # node — on 2026-12-13 blip2_roco evaluated with BERTScore 0.0 for
    # exactly this reason.
    hub_dir = os.path.join(cache_dir, "hub") if cache_dir else cache_dir
    fetch_model(BERTSCORE_MODEL, False, hub_dir, check)

    nltk_dir = os.environ.get("NLTK_DATA")
    if not nltk_dir:
        print("  ! NLTK_DATA unset; METEOR data would land in $HOME")
    try:
        import nltk
    except ImportError:
        print("  ✗ nltk is not installed, so METEOR will fall back to a "
              "unigram-F approximation")
        failures.append("nltk")
        return

    for package in NLTK_PACKAGES:
        try:
            nltk.data.find(f"tokenizers/{package}")
            print(f"  ✓ nltk:{package}")
            continue
        except LookupError:
            pass
        try:
            nltk.data.find(f"corpora/{package}")
            print(f"  ✓ nltk:{package}")
            continue
        except LookupError:
            pass
        if check:
            print(f"  · nltk:{package}: not cached")
            failures.append(f"nltk:{package}")
            continue
        ok = nltk.download(package, download_dir=nltk_dir, quiet=True)
        print(f"  {'✓' if ok else '✗'} nltk:{package}")
        if not ok:
            failures.append(f"nltk:{package}")


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Fill the HuggingFace caches on a node with internet.")
    parser.add_argument("--models", action="store_true")
    parser.add_argument("--datasets", action="store_true")
    parser.add_argument("--extras", action="store_true",
                        help="BERTScore's model and the NLTK data for METEOR")
    parser.add_argument("--all", action="store_true")
    parser.add_argument("--check", action="store_true",
                        help="report what is missing; download nothing")
    parser.add_argument("--hf-cache", default=os.environ.get("HF_HOME"))
    args = parser.parse_args()

    want_models = args.models or args.all
    want_datasets = args.datasets or args.all
    want_extras = args.extras or args.all
    if args.check:
        want_models = want_datasets = want_extras = True
    if not (want_models or want_datasets or want_extras):
        parser.error("choose --models, --datasets, --extras, --all or --check")

    cache = args.hf_cache
    print("═" * 64)
    print(" MedVision V2 — cache prefill"
          + ("  [check only]" if args.check else ""))
    print("═" * 64)
    if not cache:
        print(" ! HF_HOME is unset, so the cache would go to $HOME, which is")
        print("   small and quota'd on CSC. Source the site environment or")
        print("   pass --hf-cache.")
    else:
        print(f" HF_HOME: {cache}")
        os.makedirs(cache, exist_ok=True)
        try:
            free = shutil.disk_usage(cache).free
            print(f" free:    {human(free)}")
        except OSError:
            pass
    print(f" token:   {describe_token_source()}")

    if os.environ.get("HF_HUB_OFFLINE") and not args.check:
        print()
        print(" ✗ HF_HUB_OFFLINE is set, so nothing can be downloaded.")
        print("   Run this on the login node, not inside a job.")
        return 1

    if want_models:
        print("\n── models ──")
        for name, gated in repo_names():
            fetch_model(name, gated, cache, args.check)

    if want_extras:
        print("\n── metrics ──")
        fetch_extras(cache, args.check)

    if want_datasets:
        print("\n── datasets ──")
        for key in sorted(DATASETS):
            fetch_dataset(key, cache, args.check)

    print()
    print("═" * 64)
    if failures:
        verb = "missing" if args.check else "failed"
        print(f" {len(failures)} {verb}:")
        for f in failures:
            print(f"   · {f}")
        if args.check:
            print("\n Run without --check to fetch them.")
        print("═" * 64)
        return 1
    print(" everything the compute nodes need is cached.")
    print("═" * 64)
    return 0


if __name__ == "__main__":
    sys.exit(main())
