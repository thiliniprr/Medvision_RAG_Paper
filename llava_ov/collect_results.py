#!/usr/bin/env python3
"""
Gather the 8 configurations' results into one table.

Reads whatever each run wrote — no models are loaded and nothing is
recomputed — and produces:

    results/metrics_all.csv            one row per config per state
    results/base_vs_finetuned.csv      base, fine-tuned and delta, side by side
    results/summary.json               everything, including run metadata
    results/summary.md                 the same table, readable in a terminal

Missing runs are reported as missing rather than skipped quietly: an
8-configuration study with 6 rows in the table should say so on the
first line, not look complete.

    python3 collect_results.py --root .
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import sys
from typing import Any, Dict, List, Optional

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from medvision.config import (DATASETS, MODELS,  # noqa: E402
                              Paths, select_run_id, study_configs)

#: Reported in this order, which is the order the paper's table uses.
METRIC_ORDER = [
    "bleu_1", "bleu_2", "bleu_3", "bleu_4",
    "rouge_l_p", "rouge_l_r", "rouge_l_f",
    "meteor", "cider",
    "bertscore_p", "bertscore_r", "bertscore_f",
    "clinical_precision", "clinical_recall", "clinical_f1",
    "hallucination_rate", "pct_hallucinated_samples",
    "recall_at_1", "recall_at_3", "top1_cosine_similarity",
    "pred_tokens", "ref_tokens", "gen_seconds", "n_samples",
]

#: The short table that goes in a message or a slide.
HEADLINE = ["bleu_4", "rouge_l_f", "meteor", "cider", "bertscore_f",
            "clinical_f1", "hallucination_rate", "recall_at_3"]


def _read_json(path: str) -> Optional[Dict[str, Any]]:
    if not os.path.isfile(path):
        return None
    try:
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    except (OSError, json.JSONDecodeError) as exc:
        print(f"  ! unreadable: {path} ({exc})")
        return None


def collect(root: str) -> Dict[str, Any]:
    rows: List[Dict[str, Any]] = []
    comparisons: List[Dict[str, Any]] = []
    missing: List[str] = []
    runs: Dict[str, Any] = {}

    for model_key, dataset_key in study_configs():
        name = f"{model_key}_{dataset_key}"
        # Per-job run directories: collect from the run that counts.
        run_id = select_run_id(root, name)
        paths = Paths(root=root, model_key=model_key,
                      dataset_key=dataset_key, run_id=run_id or "local")
        label = (f"{MODELS[model_key].label} / "
                 f"{DATASETS[dataset_key].label}")

        training = _read_json(
            os.path.join(paths.run_dir, "training_record.json"))
        # Few-shot is the headline configuration; zero-shot, when it has
        # been run, is collected alongside it rather than instead of it.
        finetuned = _read_json(os.path.join(paths.eval_dir, "metrics.json"))
        base = _read_json(os.path.join(paths.eval_dir, "metrics_base.json"))
        zero_ft = _read_json(
            os.path.join(paths.eval_dir, "metrics_zero_shot.json"))
        zero_base = _read_json(
            os.path.join(paths.eval_dir, "metrics_base_zero_shot.json"))

        state: Dict[str, Any] = {
            "config": name,
            "run_id": run_id,
            "model": MODELS[model_key].label,
            "dataset": DATASETS[dataset_key].label,
            "trained": training is not None,
            "evaluated_finetuned": finetuned is not None,
            "evaluated_base": base is not None,
        }
        if training:
            state["stage1_best_epoch"] = training["stage1"]["best_epoch"]
            state["stage1_best_val_loss"] = training["stage1"]["best_val_loss"]
            state["stage2_best_epoch"] = training["stage2"]["best_epoch"]
            state["stage2_best_val_loss"] = training["stage2"]["best_val_loss"]
            state["train_seconds"] = (training["stage1"]["seconds"]
                                      + training["stage2"]["seconds"])
            state["n_train"] = training.get("n_train")
            state["splits"] = training.get("splits")
        runs[name] = state

        if not training:
            missing.append(f"{name}: not trained")
        for which, record in (("finetuned", finetuned), ("base", base),
                              ("finetuned_zero_shot", zero_ft),
                              ("base_zero_shot", zero_base)):
            if record is None:
                # Zero-shot is optional: it is only reported if it was run.
                if "zero_shot" not in which:
                    missing.append(f"{name}: no {which} evaluation")
                continue
            row: Dict[str, Any] = {
                "config": name,
                "model": MODELS[model_key].label,
                "dataset": DATASETS[dataset_key].label,
                "state": which,
                "mode": record.get("generation_mode", "few_shot"),
                "trained_weights": record.get("trained"),
                "encoder": record.get("encoder"),
                "n_test": record.get("n_test"),
                "generation_mode": record.get("generation_mode"),
                "bertscore_model": record.get("bertscore_model"),
            }
            metrics = record.get("metrics", {})
            for key in METRIC_ORDER:
                row[key] = metrics.get(key)
            rows.append(row)

        if finetuned and base:
            comparison: Dict[str, Any] = {
                "config": name,
                "label": label,
                "n_test": finetuned.get("n_test"),
            }
            fm = finetuned.get("metrics", {})
            bm = base.get("metrics", {})
            for key in METRIC_ORDER:
                b, f = bm.get(key), fm.get(key)
                comparison[f"{key}_base"] = b
                comparison[f"{key}_finetuned"] = f
                comparison[f"{key}_delta"] = (
                    f - b if isinstance(b, (int, float))
                    and isinstance(f, (int, float)) else None)
            comparisons.append(comparison)

    return {"rows": rows, "comparisons": comparisons,
            "missing": missing, "runs": runs}


def _write_csv(path: str, rows: List[Dict[str, Any]]) -> None:
    if not rows:
        return
    fieldnames: List[str] = []
    for row in rows:
        for key in row:
            if key not in fieldnames:
                fieldnames.append(key)
    with open(path, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow(row)
    print(f"  wrote {path} ({len(rows)} rows)")


def _fmt(value: Any) -> str:
    if value is None:
        return "—"
    if isinstance(value, bool):
        return "yes" if value else "no"
    if isinstance(value, float):
        return f"{value:.4f}"
    return str(value)


def _markdown(result: Dict[str, Any]) -> str:
    lines: List[str] = ["# MedVision V2 — results", ""]
    total = len(study_configs())
    done = sum(1 for s in result["runs"].values()
               if s["evaluated_finetuned"] and s["evaluated_base"])
    lines += [f"{done} of {total} configurations have both a base and a "
              f"fine-tuned evaluation.", ""]

    if result["missing"]:
        lines += ["## Not yet available", ""]
        lines += [f"- {m}" for m in result["missing"]]
        lines.append("")

    if result["comparisons"]:
        lines += ["## Fine-tuned vs base (test split)", ""]
        header = ["configuration"] + [
            f"{m} (base → ft, Δ)" for m in HEADLINE]
        lines.append("| " + " | ".join(header) + " |")
        lines.append("|" + "---|" * len(header))
        for c in result["comparisons"]:
            cells = [c["label"]]
            for m in HEADLINE:
                b, f = c.get(f"{m}_base"), c.get(f"{m}_finetuned")
                d = c.get(f"{m}_delta")
                sign = f"{d:+.4f}" if isinstance(d, float) else "—"
                cells.append(f"{_fmt(b)} → {_fmt(f)} ({sign})")
            lines.append("| " + " | ".join(cells) + " |")
        lines.append("")

    lines += ["## Training", "",
              "| configuration | stage 1 best | stage 2 best | train (h) |",
              "|---|---|---|---|"]
    for name, state in result["runs"].items():
        if not state["trained"]:
            lines.append(f"| {name} | — | — | — |")
            continue
        hours = state.get("train_seconds", 0) / 3600.0
        lines.append(
            f"| {name} | epoch {state['stage1_best_epoch']} "
            f"(val {state['stage1_best_val_loss']:.4f}) | "
            f"epoch {state['stage2_best_epoch']} "
            f"(val {state['stage2_best_val_loss']:.4f}) | {hours:.1f} |")
    lines += ["",
              "Checkpoints were selected on the validation split; the test "
              "split was read once, for the numbers above."]
    return "\n".join(lines) + "\n"


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Gather the 8 configurations' results into one table.")
    parser.add_argument("--root", default=".",
                        help="study root containing runs/")
    parser.add_argument("--out", default=None,
                        help="output directory (default: <root>/results)")
    args = parser.parse_args()

    root = os.path.abspath(args.root)
    out_dir = args.out or os.path.join(root, "results")
    os.makedirs(out_dir, exist_ok=True)

    print(f"collecting from {os.path.join(root, 'runs')}")
    result = collect(root)

    if result["missing"]:
        print(f"\n{len(result['missing'])} missing piece(s):")
        for m in result["missing"]:
            print(f"  - {m}")
    print()

    _write_csv(os.path.join(out_dir, "metrics_all.csv"), result["rows"])
    _write_csv(os.path.join(out_dir, "base_vs_finetuned.csv"),
               result["comparisons"])

    summary_path = os.path.join(out_dir, "summary.json")
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2)
    print(f"  wrote {summary_path}")

    md_path = os.path.join(out_dir, "summary.md")
    with open(md_path, "w", encoding="utf-8") as f:
        f.write(_markdown(result))
    print(f"  wrote {md_path}")

    # The short table, on stdout, so a job log shows the outcome.
    if result["comparisons"]:
        print()
        width = max(len(c["config"]) for c in result["comparisons"]) + 2
        print(f"{'config':<{width}}" + "".join(
            f"{m:>14}" for m in HEADLINE[:5]))
        for c in result["comparisons"]:
            cells = "".join(
                f"{_fmt(c.get(f'{m}_finetuned')):>14}" for m in HEADLINE[:5])
            print(f"{c['config']:<{width}}{cells}")

    # A partial study is not a failed command: report it and exit 0 so
    # that collection at the end of a run never masks the run's status.
    return 0


if __name__ == "__main__":
    sys.exit(main())
