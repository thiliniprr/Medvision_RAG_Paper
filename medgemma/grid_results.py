#!/usr/bin/env python3
"""
Gather the V3.1 grid-evaluation metrics into one table.

Reads every metrics_s1-*.json (few-shot cells) and metrics_zs-*.json
(zero-shot cells) under one or more study folders, pairs each few-shot
cell with the zero-shot run of its generator on the same dataset, and
writes results_grid/summary.csv plus a readable summary.md.

A zero-shot cell is generated once per (generator, dataset) and reused
by every combination that shares the generator — that is by design
(zero-shot is retriever-independent), so the table repeats its numbers
across those rows rather than leaving holes.

Usage:
    python3 grid_results.py --root .                    # one folder
    python3 grid_results.py --multi /path/MedVision_V3  # blip2/ llava_ov/ ...
"""
import argparse
import csv
import glob
import json
import os
import re
import sys

#: metric key -> column header, in table order.
COLUMNS = [
    ("rouge_l_f", "ROUGE-L"),
    ("bertscore_f", "BERTScore-F"),
    ("meteor", "METEOR"),
    ("cider", "CIDEr"),
    ("clinical_f1", "ClinF1"),
    ("hallucination_rate", "Halluc-v"),       # vocabulary-based (in-eval)
    ("ratescore", "RaTE"),
    ("radgraph_simple_f1", "RG-simple"),      # the five below arrive via
    ("radgraph_xl_f1", "RG-partial"),         # score_clinical.py
    ("radgraph_complete_f1", "RG-complete"),
    ("hallucination_rate_radgraph", "Halluc-RG"),
    ("omission_rate_radgraph", "Omission-RG"),
]

FEW = re.compile(r"metrics_s1-(?P<retr>[a-z0-9_]+)-gen-(?P<gen>[a-z0-9_]+)"
                 r"\.json$")
ZERO = re.compile(r"metrics_zs-(?P<gen>[a-z0-9_]+)_zero_shot\.json$")


def load(path: str):
    try:
        with open(path, encoding="utf-8") as handle:
            return json.load(handle)
    except (OSError, ValueError) as error:
        print(f"  ! unreadable {path}: {error}", file=sys.stderr)
        return None


def config_of(path: str) -> str:
    """runs/<config>/<run_id>/eval/metrics_*.json -> <config>."""
    return os.path.normpath(path).split(os.sep)[-4]


def collect(roots):
    few, zero, paired = {}, {}, {}
    for root in roots:
        for path in glob.glob(os.path.join(
                root, "runs", "*", "*", "eval", "metrics_*.json")):
            name = os.path.basename(path)
            record = None
            m = FEW.search(name)
            if m:
                record = load(path)
                if record is None or not record.get("full_run"):
                    print(f"  · skipping non-protocol {path}",
                          file=sys.stderr)
                    continue
                dataset = config_of(path).rsplit("_", 1)[1]
                key = (m["retr"], m["gen"], dataset)
                few[key] = record
                pr = record.get("metrics", {}).get("paired_retrieval")
                if pr:
                    paired[(m["retr"], dataset)] = pr
                continue
            m = ZERO.search(name)
            if m:
                record = load(path)
                if record is None or not record.get("full_run"):
                    print(f"  · skipping non-protocol {path}",
                          file=sys.stderr)
                    continue
                dataset = config_of(path).rsplit("_", 1)[1]
                zero[(m["gen"], dataset)] = record
    return few, zero, paired


def cell(record, key):
    if record is None:
        return ""
    value = record.get("metrics", {}).get(key)
    if value is None:
        return ""
    return f"{value:.4f}"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", default="")
    parser.add_argument("--multi", default="",
                        help="directory whose model subfolders each hold "
                             "runs/; mutually exclusive with --root")
    parser.add_argument("--out", default="results_grid")
    args = parser.parse_args()

    if bool(args.root) == bool(args.multi):
        parser.error("give exactly one of --root or --multi")
    if args.multi:
        roots = [d for d in sorted(glob.glob(os.path.join(args.multi, "*")))
                 if os.path.isdir(os.path.join(d, "runs"))]
        out_dir = os.path.join(args.multi, args.out)
    else:
        roots = [args.root]
        out_dir = os.path.join(args.root, args.out)
    print(f"reading: {roots}")

    few, zero, paired = collect(roots)
    if not few and not zero:
        print("no grid metrics found — run eval_submit.sh first",
              file=sys.stderr)
        return 1

    os.makedirs(out_dir, exist_ok=True)
    rows = []
    for (retr, gen, dataset), record in sorted(few.items()):
        zs = zero.get((gen, dataset))
        for mode, rec in (("few_shot", record), ("zero_shot", zs)):
            rows.append({
                "retriever": retr, "generator": gen, "dataset": dataset,
                "mode": mode, "n_test": (rec or {}).get("n_test", ""),
                **{header: cell(rec, key) for key, header in COLUMNS},
                "corpus_R@1": cell(rec, "recall_at_1") if mode == "few_shot" else "",
                "corpus_R@3": cell(rec, "recall_at_3") if mode == "few_shot" else "",
                "corpus_R@5": cell(rec, "recall_at_5") if mode == "few_shot" else "",
            })

    csv_path = os.path.join(out_dir, "summary.csv")
    with open(csv_path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"written: {csv_path} ({len(rows)} rows)")

    md = ["# Grid results", "",
          "## Generation (few-shot top-3 vs zero-shot, base generators)",
          ""]
    headers = ["retriever", "generator", "dataset", "mode"] \
        + [h for _, h in COLUMNS]
    md.append("| " + " | ".join(headers) + " |")
    md.append("|" + "---|" * len(headers))
    for row in rows:
        md.append("| " + " | ".join(str(row.get(h, row.get(h.lower(), "")))
                                    for h in headers) + " |")
    md += ["", "## Paired image<->text retrieval (test sample, R@k)", ""]
    md.append("| retriever | dataset | i2t@1 | i2t@3 | i2t@5 | "
              "t2i@1 | t2i@3 | t2i@5 |")
    md.append("|---|---|---|---|---|---|---|---|")
    for (retr, dataset), pr in sorted(paired.items()):
        i2t, t2i = pr.get("i2t", {}), pr.get("t2i", {})
        md.append(
            f"| {retr} | {dataset} | "
            + " | ".join(f"{i2t.get(f'recall_at_{k}', float('nan')):.4f}"
                         for k in (1, 3, 5)) + " | "
            + " | ".join(f"{t2i.get(f'recall_at_{k}', float('nan')):.4f}"
                         for k in (1, 3, 5)) + " |")
    md_path = os.path.join(out_dir, "summary.md")
    with open(md_path, "w", encoding="utf-8") as handle:
        handle.write("\n".join(md) + "\n")
    print(f"written: {md_path}")

    missing = [k for k in few if (k[1], k[2]) not in zero]
    if missing:
        print(f"  ! few-shot cells with no zero-shot partner yet: {missing}",
              file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
