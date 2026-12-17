#!/usr/bin/env python3
"""
Confirm this node can actually run the study, before a long job commits.

Run it inside a short GPU job — on Roihu that is `gputest`, 15 minutes —
via `bash submit_study.sh --check-env`. It answers the questions that
otherwise fail hours into training:

  * is this the architecture the environment was built for? An x86 conda
    env on an ARM GH200 node fails at the first `import torch`, and the
    error does not say "wrong architecture"
  * does torch see a GPU, and which one
  * are transformers, peft, faiss, datasets and the metric libraries
    importable at usable versions
  * is the gated MedGemma repository reachable with the token this node
    can see
  * is the HuggingFace cache writable, and on a filesystem with room

Exit status is 0 only if the study could run here. Nothing is downloaded
beyond a metadata check, and no model weights are loaded.
"""
from __future__ import annotations

import argparse
import os
import platform
import shutil
import sys
from typing import List, Tuple

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

problems: List[str] = []
warnings: List[str] = []


def ok(label: str, detail: str = "") -> None:
    print(f"  ✓ {label}" + (f": {detail}" if detail else ""))


def bad(label: str, detail: str = "") -> None:
    print(f"  ✗ {label}" + (f": {detail}" if detail else ""))
    problems.append(label)


def warn(label: str, detail: str = "") -> None:
    print(f"  ! {label}" + (f": {detail}" if detail else ""))
    warnings.append(label)


def section(title: str) -> None:
    print(f"\n── {title} ──")


# ════════════════════════════════════════════════════════════════════

def check_platform() -> None:
    section("machine")
    machine = platform.machine()
    ok("architecture", f"{machine} ({platform.system()})")
    if machine not in ("x86_64", "aarch64", "arm64"):
        warn("unfamiliar architecture", machine)
    ok("hostname", platform.node())
    ok("python", f"{platform.python_version()} at {sys.executable}")

    # An environment built for the wrong architecture is the failure mode
    # that moving to GH200 introduces, and it is worth naming explicitly.
    print("    (an environment built on x86 will not import here if this "
          "says aarch64)")

    for var in ("SLURM_JOB_ID", "SLURM_JOB_PARTITION", "SLURM_JOB_NODELIST",
                "SLURM_ARRAY_TASK_ID", "SLURM_CPUS_PER_TASK"):
        value = os.environ.get(var)
        if value:
            print(f"    {var}={value}")


def check_torch() -> None:
    section("torch and GPU")
    try:
        import torch
    except Exception as exc:  # noqa: BLE001
        bad("import torch", f"{type(exc).__name__}: {exc}")
        print("    If this is an ImportError about an ELF class or a missing")
        print("    shared object, the environment was built for a different")
        print("    architecture than this node.")
        return

    ok("torch", torch.__version__)
    if not torch.cuda.is_available():
        bad("torch.cuda.is_available()", "False — no GPU visible")
        print("    Check that the job requested --gres and landed on a GPU node.")
        return

    count = torch.cuda.device_count()
    ok("visible GPUs", str(count))
    for i in range(count):
        props = torch.cuda.get_device_properties(i)
        total = props.total_memory / (1024 ** 3)
        print(f"    [{i}] {props.name}  {total:.0f} GiB  "
              f"sm_{props.major}{props.minor}")

    if not torch.cuda.is_bf16_supported():
        warn("bfloat16 unsupported",
             "the study's torch_dtype is bfloat16 for three of four models")
    else:
        ok("bfloat16", "supported")

    # A tiny matmul proves the driver, runtime and kernels line up — an
    # import alone does not.
    try:
        a = torch.randn(64, 64, device="cuda", dtype=torch.bfloat16)
        result = (a @ a).float().sum().item()
        if result != result:  # NaN
            bad("GPU matmul", "produced NaN")
        else:
            ok("GPU matmul", "bfloat16 kernels run")
    except Exception as exc:  # noqa: BLE001
        bad("GPU matmul", f"{type(exc).__name__}: {exc}")


def check_libraries() -> None:
    section("libraries")
    required: List[Tuple[str, str]] = [
        ("transformers", "4.40"),
        ("peft", "0.10"),
        ("datasets", "2.14"),
        ("faiss", ""),
        ("numpy", ""),
        ("PIL", ""),
        ("tqdm", ""),
    ]
    optional: List[Tuple[str, str]] = [
        ("bert_score", ""),
        ("nltk", ""),
        ("accelerate", ""),
        ("bitsandbytes", ""),
    ]

    for name, minimum in required:
        try:
            module = __import__(name)
            version = getattr(module, "__version__", "?")
            ok(name, str(version))
            if minimum and version != "?":
                have = str(version).split(".")[:2]
                want = minimum.split(".")[:2]
                try:
                    if [int(x) for x in have] < [int(x) for x in want]:
                        warn(f"{name} older than {minimum}", str(version))
                except ValueError:
                    pass
        except Exception as exc:  # noqa: BLE001
            bad(f"import {name}", f"{type(exc).__name__}: {exc}")

    for name, _ in optional:
        try:
            module = __import__(name)
            ok(f"{name} (optional)", str(getattr(module, "__version__", "?")))
        except Exception:  # noqa: BLE001
            warn(f"{name} missing (optional)",
                 "BERTScore and METEOR degrade without it"
                 if name in ("bert_score", "nltk") else "")


def check_cache() -> None:
    section("HuggingFace cache")
    hf_home = os.environ.get("HF_HOME")
    if not hf_home:
        warn("HF_HOME unset", "the cache would land in $HOME, which is quota'd")
        return
    ok("HF_HOME", hf_home)
    try:
        os.makedirs(hf_home, exist_ok=True)
        probe = os.path.join(hf_home, ".medvision_write_probe")
        with open(probe, "w", encoding="utf-8") as f:
            f.write("ok")
        os.remove(probe)
        ok("writable", hf_home)
    except OSError as exc:
        bad("cache not writable", f"{hf_home}: {exc}")
        return

    try:
        usage = shutil.disk_usage(hf_home)
        free_gb = usage.free / (1024 ** 3)
        if free_gb < 60:
            warn("little free space", f"{free_gb:.0f} GiB — the four models "
                                      f"and two datasets need well over this")
        else:
            ok("free space", f"{free_gb:.0f} GiB")
    except OSError:
        pass


def check_token() -> None:
    section("gated repository access")
    from medvision.config import MODELS, describe_token_source, hf_token

    source = describe_token_source()
    if source == "not found":
        bad("no HuggingFace token", "MedGemma and CLIP+MedGemma will 401")
        return
    ok("token", f"from {source}")

    gated = sorted({m.hf_name for m in MODELS.values() if m.gated})
    try:
        from huggingface_hub import HfApi
    except Exception as exc:  # noqa: BLE001
        warn("huggingface_hub unavailable", str(exc))
        return

    api = HfApi()
    for name in gated:
        try:
            api.model_info(name, token=hf_token())
            ok("access granted", name)
        except Exception as exc:  # noqa: BLE001
            message = str(exc).split("\n")[0][:160]
            bad(f"cannot reach {name}", message)
            print("    A 401/403 means the token is valid but the repository")
            print("    has not been granted to this account; a 404 usually")
            print("    means the same thing for a gated repo.")


def check_walltime() -> None:
    """
    Inside a Slurm job, the training code must know when the job ends.

    The 2026-12-12 failure: squeue does not exist inside the compute
    container, _slurm_seconds_left() returned None, jobs believed they
    had no limit and were killed at TIMEOUT instead of stopping
    cleanly. run_study.sh now exports MEDVISION_JOB_END_UNIX from the
    host; this check fails if a job runs without it.
    """
    section("walltime")
    if not (os.environ.get("SLURM_JOB_ID") or os.environ.get("SLURM_JOBID")):
        ok("not inside a Slurm job; nothing to verify")
        return
    from medvision.resume import _slurm_seconds_left
    left = _slurm_seconds_left()
    if left is None:
        bad("walltime unknown inside the job",
            "MEDVISION_JOB_END_UNIX is not set and squeue gave no "
            "answer. Jobs cannot stop cleanly before TIMEOUT. Submit "
            "through run_study.sh, which exports the end time.")
    elif left <= 0:
        bad("walltime already spent", f"{left:.0f}s left")
    else:
        ok(f"{left / 3600.0:.2f} h of walltime visible to Python")


def check_run_dir() -> None:
    """Per-run directories: two configs must never share a directory."""
    section("run directories")
    from medvision.config import build_config
    run_id = os.environ.get("MEDVISION_RUN_ID")
    if not run_id:
        warn("MEDVISION_RUN_ID unset",
             "runs would land in runs/<config>/local; submit through "
             "run_study.sh, which sets one per job")
    a = build_config("blip2", "mimic", root=".").paths.run_dir
    b = build_config("blip2", "roco", root=".").paths.run_dir
    if a == b:
        bad("two configurations map to one run directory", a)
    else:
        ok(f"run directory pattern: {a}")


def check_package() -> None:
    section("study package")
    try:
        from medvision.config import ALL_CONFIGS, EFFECTIVE_BATCH_SIZE, MODELS
        ok("medvision imports", f"{len(ALL_CONFIGS)} configurations, "
                                f"{len(MODELS)} models")
        ok("effective batch", str(EFFECTIVE_BATCH_SIZE))
    except Exception as exc:  # noqa: BLE001
        bad("import medvision", f"{type(exc).__name__}: {exc}")


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Check this node can run the study.")
    parser.add_argument("--skip-gpu", action="store_true",
                        help="skip the GPU checks (for a login node)")
    args = parser.parse_args()

    print("═" * 64)
    print(" MedVision V3 — environment check")
    print("═" * 64)

    check_platform()
    check_package()
    if not args.skip_gpu:
        check_torch()
    check_libraries()
    check_cache()
    check_token()
    check_walltime()
    check_run_dir()

    print()
    print("═" * 64)
    if problems:
        print(f" {len(problems)} blocking problem(s):")
        for p in problems:
            print(f"   ✗ {p}")
        if warnings:
            print(f" plus {len(warnings)} warning(s)")
        print("═" * 64)
        return 1
    if warnings:
        print(f" usable, with {len(warnings)} warning(s):")
        for w in warnings:
            print(f"   ! {w}")
    else:
        print(" everything checks out — the study can run here.")
    print("═" * 64)
    return 0


if __name__ == "__main__":
    sys.exit(main())
