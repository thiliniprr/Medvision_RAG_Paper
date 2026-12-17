#!/usr/bin/env python3
"""
Turn the study's outputs into the tables and figures a paper needs.

Everything here reads what the runs already wrote — `results/*.csv`,
`runs/*/training_record.json`, `runs/*/eval/predictions_*.csv` — and
writes LaTeX and PDF into `paper_assets/`. Nothing is recomputed from
the models, so this runs on a login node in seconds and can be re-run
after every link of a chained study.

    python3 make_paper_assets.py              # everything available
    python3 make_paper_assets.py --tables     # LaTeX only, no matplotlib
    python3 make_paper_assets.py --stats      # bootstrap CIs and tests

What it produces, and which paper element each one fills:

    tab_main_results.tex        the 8 configurations, fine-tuned
    tab_base_vs_finetuned.tex   base, fine-tuned and the delta
    tab_fewshot_vs_zeroshot.tex the retrieval-augmentation ablation
    tab_training.tex            epochs, best validation loss, chain links
    tab_retrieval.tex           Recall@1, Recall@3, top-1 similarity
    tab_hallucination.tex       hallucination rate and share affected
    tab_significance.tex        paired tests, fine-tuned vs base
    fig_training_curves.pdf     stage 1 and stage 2 loss per epoch
    fig_metric_comparison.pdf   the headline metrics, 8 configurations
    fig_base_vs_finetuned.pdf   per-metric deltas
    fig_alignment_vs_generation.pdf   stage-1 loss against BERTScore
    qualitative_examples.tex    a few predictions beside their references

Numbers that are not there yet are written as `--`, never as zero: a
missing evaluation and a genuine zero are different claims, and a table
that cannot tell them apart will mislead whoever reads the paper.
"""
from __future__ import annotations

import argparse
import csv
import glob
import json
import math
import os
import random
import sys
from typing import Any, Dict, List, Optional, Sequence, Tuple

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from medvision.config import (ALL_CONFIGS, DATASETS, MODELS, Paths,
                              STAGE1_EPOCHS, STAGE2_EPOCHS, protocol_caps,
                              select_run_id, study_configs)

MISSING = "--"

#: The six metrics the paper reports for caption quality, in order.
#: BERTScore is RoBERTa-large; RadGraph-XL F1 and RaTEScore come from
#: score_clinical.py and are absent until it has run.
HEADLINE = [
    ("bertscore_f", "BERTScore", 3),
    ("rouge_l_f", "ROUGE-L", 3),
    ("radgraph_xl_f1", "RadGraph-XL", 3),
    ("ratescore", "RaTEScore", 3),
    ("hallucination_rate", "Halluc.", 3),
    ("omission_rate", "Omission", 3),
]

#: Kept for an appendix table: the n-gram metrics the original paper
#: reported, which are no longer the headline but are still computed.
NGRAM = [
    ("bleu_1", "BLEU-1", 3),
    ("bleu_2", "BLEU-2", 3),
    ("bleu_3", "BLEU-3", 3),
    ("bleu_4", "BLEU-4", 3),
    ("meteor", "METEOR", 3),
    ("cider", "CIDEr", 3),
    ("clinical_f1", "Clinical F1", 3),
]

#: Latency, in seconds per query.
TIMING = [
    ("encode_seconds", "Encode", 4),
    ("retrieve_seconds", "Retrieve", 4),
    ("gen_seconds", "Generate", 2),
    ("pipeline_seconds", "End-to-end", 2),
]

RETRIEVAL = [
    ("recall_at_1", "Recall@1", 3),
    ("recall_at_3", "Recall@3", 3),
    ("top1_cosine_similarity", "Top-1 cos.", 3),
]

#: Metrics where a lower value is better, so a negative delta is good.
LOWER_IS_BETTER = {"hallucination_rate", "pct_hallucinated_samples",
                   "omission_rate", "pct_omitted_samples"}


# ════════════════════════════════════════════════════════════════════
#  Loading
# ════════════════════════════════════════════════════════════════════

def read_csv(path: str) -> List[Dict[str, str]]:
    if not os.path.isfile(path):
        return []
    with open(path, encoding="utf-8") as f:
        return list(csv.DictReader(f))


def read_json(path: str) -> Optional[Dict[str, Any]]:
    if not os.path.isfile(path):
        return None
    try:
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    except (OSError, json.JSONDecodeError):
        return None


def number(value: Any) -> Optional[float]:
    """A float, or None for anything that is not one. Never 0.0 for ''."""
    if value is None or value == "":
        return None
    try:
        out = float(value)
    except (TypeError, ValueError):
        return None
    return None if math.isnan(out) else out


def fmt(value: Optional[float], places: int = 3,
        signed: bool = False) -> str:
    if value is None:
        return MISSING
    if signed:
        return f"{value:+.{places}f}"
    return f"{value:.{places}f}"


#: Each evaluation state and the file `evaluate_model.py` writes for it.
EVAL_STATES = {
    "finetuned": "metrics.json",
    "base": "metrics_base.json",
    "finetuned_zero_shot": "metrics_zero_shot.json",
    "base_zero_shot": "metrics_base_zero_shot.json",
}


def full_run_record(record: Dict[str, Any]) -> bool:
    """
    Whether a record came from a run of the study protocol.

    The protocol is a fixed set of caps (see medvision.config): the
    same train subsample, evaluation sample and retrieval corpus for
    every configuration. A record whose caps differ — smoke (8), an
    ad-hoc debug cap, or uncapped — measured something else, so its
    numbers must not land in the paper's table. An unstamped record
    predates the guard and cannot be vouched for either way, so it is
    refused too. The cheap failure is a cell reading `--` until the
    run is redone; the expensive one is a results table quoting eight
    samples.
    """
    caps = record.get("caps")
    if caps is None:
        return False
    protocol = protocol_caps()
    # 0 and None both mean "no cap" on the record side.
    return all((caps.get(k) or None) == (protocol.get(k) or None)
               for k in ("train", "eval", "index"))


def describe_run_caps(record: Dict[str, Any]) -> str:
    """Why a record was refused, for the console."""
    caps = record.get("caps")
    if caps is None:
        return "not a full run (no caps recorded)"
    listed = ", ".join(f"{k}<={v}" for k, v in sorted(caps.items()) if v)
    return f"not a full run ({listed})" if listed else "a full run"


def load_results(root: str) -> Dict[Tuple[str, str], Dict[str, Any]]:
    """
    Every evaluation, keyed by (config, state).

    States are `finetuned`, `base`, `finetuned_zero_shot` and
    `base_zero_shot` — whichever have been run.

    The per-run `metrics*.json` files are read directly rather than
    `results/metrics_all.csv`, because that CSV only exists once
    `collect_results.py` has been run and would otherwise make a study
    with finished evaluations look untouched. The CSV is still read
    afterwards, for any row the run directories no longer hold.
    """
    out: Dict[Tuple[str, str], Dict[str, Any]] = {}

    for row in read_csv(os.path.join(root, "results", "metrics_all.csv")):
        out[(row.get("config", ""), row.get("state", ""))] = row

    for config in ordered_configs():
        directory = eval_dir(root, config)
        for state, filename in EVAL_STATES.items():
            metrics_file = os.path.join(directory, filename)
            record = read_json(metrics_file)
            if not record:
                continue

            # Same rule as load_training: a capped evaluation is a
            # smoke run. Four scored samples produce a metrics file of
            # exactly the shape a real one has, so without this the
            # tables would report them as results.
            if not full_run_record(record):
                print(f"  skipping {metrics_file}: {describe_run_caps(record)}"
                      f"; its cells stay {MISSING}")
                continue

            # Flatten to the same shape as a CSV row, so every consumer
            # below reads one kind of mapping.
            flat: Dict[str, Any] = {
                "config": config,
                "state": state,
                "mode": record.get("generation_mode", "few_shot"),
                "n_test": record.get("n_test"),
                "encoder": record.get("encoder"),
                "trained_weights": record.get("trained"),
            }
            flat.update(record.get("metrics", {}))
            out[(config, state)] = flat

    return out


def load_training(root: str) -> Dict[str, Dict[str, Any]]:
    out: Dict[str, Dict[str, Any]] = {}
    for path in sorted(glob.glob(os.path.join(root, "runs", "*", "*",
                                              "training_record.json"))):
        record = read_json(path)
        if not record:
            continue

        # A record carrying any sample cap came from a smoke or debug
        # run. Its epoch times, losses and durations look exactly like
        # a real run's, so nothing downstream could tell them apart —
        # which is how eight samples end up in a results table. An
        # unstamped record predates the guard and cannot be vouched
        # for, so it is refused too.
        if not full_run_record(record):
            print(f"  skipping {os.path.dirname(path)}: "
                  f"{describe_run_caps(record)}; its cells stay {MISSING}")
            continue

        described = record.get("config")
        name = None
        if isinstance(described, dict):
            name = described.get("config")
        out[name or os.path.basename(os.path.dirname(path))] = record
    return out


def config_label(name: str) -> str:
    """
    `medgemma_mimic` into a label a reader recognises.

    The dataset's parenthetical gloss ("(chest X-ray)") is dropped: it
    belongs in the caption, and repeating it in eight row labels makes
    the table too wide for a two-column page.
    """
    for model_key, dataset_key in ALL_CONFIGS:
        if f"{model_key}_{dataset_key}" == name:
            dataset = DATASETS[dataset_key].label.split(" (")[0]
            return f"{MODELS[model_key].label} / {dataset}"
    return name.replace("_", " ")


def ordered_configs() -> List[str]:
    return [f"{m}_{d}" for m, d in study_configs()]


def eval_dir(root: str, config: str) -> str:
    """
    Where a configuration's evaluation outputs live.

    Built through `Paths` rather than by joining strings, so that if the
    run layout ever moves these assets follow it instead of silently
    reporting everything as missing.
    """
    for model_key, dataset_key in ALL_CONFIGS:
        if f"{model_key}_{dataset_key}" == config:
            run_id = select_run_id(root, config)
            return Paths(root=root, model_key=model_key,
                         dataset_key=dataset_key,
                         run_id=run_id or "local").eval_dir
    return os.path.join(root, "runs", config, "local", "eval")


# ════════════════════════════════════════════════════════════════════
#  LaTeX helpers
# ════════════════════════════════════════════════════════════════════

def latex_escape(text: str) -> str:
    for old, new in (("\\", r"\textbackslash{}"), ("&", r"\&"),
                     ("%", r"\%"), ("$", r"\$"), ("#", r"\#"),
                     ("_", r"\_"), ("{", r"\{"), ("}", r"\}"),
                     ("~", r"\textasciitilde{}"), ("^", r"\textasciicircum{}")):
        text = text.replace(old, new)
    return text


def write(path: str, content: str) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        f.write(content)
    print(f"  wrote {path}")


def table(caption: str, label: str, columns: str, header: List[str],
          rows: List[List[str]], notes: str = "",
          star: bool = False) -> str:
    env = "table*" if star else "table"
    lines = [
        "% Generated by make_paper_assets.py — do not edit by hand.",
        f"\\begin{{{env}}}[t]",
        f"\\caption{{{caption}}}",
        f"\\label{{{label}}}",
        "\\centering",
        "\\small",
        f"\\begin{{tabular}}{{@{{}}{columns}@{{}}}}",
        "\\toprule",
        " & ".join(f"\\textbf{{{h}}}" for h in header) + " \\\\",
        "\\midrule",
    ]
    lines += [" & ".join(r) + " \\\\" for r in rows]
    lines.append("\\bottomrule")
    lines.append("\\end{tabular}")
    if notes:
        lines.append(f"\\par\\smallskip\\footnotesize {notes}")
    lines.append(f"\\end{{{env}}}")
    return "\n".join(lines) + "\n"


# ════════════════════════════════════════════════════════════════════
#  Tables
# ════════════════════════════════════════════════════════════════════

def table_main(results, out_dir: str) -> None:
    header = ["Model / Dataset"] + [name for _, name, _ in HEADLINE]
    rows = []
    for config in ordered_configs():
        row = results.get((config, "finetuned"), {})
        cells = [latex_escape(config_label(config))]
        for key, _, places in HEADLINE:
            cells.append(fmt(number(row.get(key)), places))
        rows.append(cells)
    write(os.path.join(out_dir, "tab_main_results.tex"),
          table("Caption generation on each dataset's own test split, "
                "fine-tuned models, few-shot generation from the top-3 "
                "retrieved cases. BERTScore uses a RoBERTa-large "
                "backbone; RadGraph-XL F1 and RaTEScore are "
                "entity-level clinical metrics. Lower is better for "
                "hallucination and omission. "
                f"{MISSING} marks a quantity not yet computed — for the "
                "two clinical metrics, one that needs "
                "\\texttt{score\\_clinical.py}.",
                "tab:main-results",
                "l" + "c" * len(HEADLINE), header, rows, star=True))


def table_base_vs_finetuned(results, out_dir: str) -> None:
    metrics = [("bertscore_f", "BERTScore"), ("rouge_l_f", "ROUGE-L"),
               ("recall_at_3", "Recall@3"),
               ("hallucination_rate", "Halluc."),
               ("omission_rate", "Omission")]
    header = ["Model / Dataset"] + [
        f"{name} (base $\\to$ ft, $\\Delta$)" for _, name in metrics]
    rows = []
    for config in ordered_configs():
        ft = results.get((config, "finetuned"), {})
        base = results.get((config, "base"), {})
        cells = [latex_escape(config_label(config))]
        for key, _ in metrics:
            b, f = number(base.get(key)), number(ft.get(key))
            if b is None or f is None:
                cells.append(MISSING)
                continue
            delta = f - b
            # A fall in hallucination is an improvement, so the sign is
            # kept and the direction explained in the caption rather
            # than silently flipped.
            cells.append(f"{b:.3f} $\\to$ {f:.3f} ({delta:+.3f})")
        rows.append(cells)
    write(os.path.join(out_dir, "tab_base_vs_finetuned.tex"),
          table("Base weights against fine-tuned, same test split, same "
                "prompts, each retrieving from an index built by its own "
                "encoder. A positive $\\Delta$ is an improvement except "
                "for hallucination and omission, where lower is better.",
                "tab:base-vs-finetuned",
                "l" + "c" * len(metrics), header, rows, star=True))


def table_fewshot_vs_zeroshot(results, out_dir: str) -> None:
    """
    The retrieval-augmentation comparison: the same weights generating
    with and without the retrieved captions in the prompt.
    """
    metrics = [(key, name) for key, name, _ in HEADLINE]
    header = ["Model / Dataset"] + [
        f"{name} (few / zero)" for _, name in metrics]
    rows = []
    any_zero = False
    for config in ordered_configs():
        few = results.get((config, "finetuned"), {})
        zero = results.get((config, "finetuned_zero_shot"), {})
        if zero:
            any_zero = True
        cells = [latex_escape(config_label(config))]
        for key, _ in metrics:
            f, z = number(few.get(key)), number(zero.get(key))
            cells.append(f"{fmt(f)} / {fmt(z)}")
        rows.append(cells)
    notes = ("" if any_zero else
             "No zero-shot evaluation has been run yet; produce it with "
             "\\texttt{bash run\\_study.sh zeroshot}.")
    write(os.path.join(out_dir, "tab_fewshot_vs_zeroshot.tex"),
          table("Few-shot generation from the top-3 retrieved cases "
                "against zero-shot generation from the image alone, for "
                "the fine-tuned models. The two differ only in whether "
                "the retrieved captions appear in the prompt; weights, "
                "system prompt, decoding parameters and length budget "
                "are identical. Lower is better for hallucination and "
                "omission.",
                "tab:fewshot-vs-zeroshot",
                "l" + "c" * len(metrics), header, rows, notes=notes,
                star=True))


def table_training(training, out_dir: str) -> None:
    header = ["Model / Dataset", "Train", "Val",
              "S1 best ep.", "S1 val loss", "S2 best ep.", "S2 val loss",
              "Links", "GPU h"]
    rows = []
    for config in ordered_configs():
        record = training.get(config)
        if not record:
            rows.append([latex_escape(config_label(config))]
                        + [MISSING] * (len(header) - 1))
            continue
        s1, s2 = record.get("stage1", {}), record.get("stage2", {})
        hours = (s1.get("seconds", 0) + s2.get("seconds", 0)) / 3600.0
        rows.append([
            latex_escape(config_label(config)),
            f"{record.get('n_train', 0):,}",
            f"{record.get('n_validation', 0):,}",
            str(s1.get("best_epoch", MISSING)),
            fmt(number(s1.get("best_val_loss")), 4),
            str(s2.get("best_epoch", MISSING)),
            fmt(number(s2.get("best_val_loss")), 4),
            str(record.get("chain_links", MISSING)),
            f"{hours:.1f}" if hours else MISSING,
        ])
    write(os.path.join(out_dir, "tab_training.tex"),
          table(f"Training outcomes. Both stages run for "
                f"{STAGE1_EPOCHS} and {STAGE2_EPOCHS} epochs "
                "respectively, and the reported epoch is the one with "
                "the lowest validation loss — the checkpoint carried "
                "forward. Links is the number of jobs the run was split "
                "across by the cluster's walltime limit.",
                "tab:training", "l" + "c" * (len(header) - 1),
                header, rows, star=True))


def table_retrieval(results, out_dir: str) -> None:
    header = ["Model / Dataset", "Corpus"] + [
        f"{name} (base $\\to$ ft)" for _, name, _ in RETRIEVAL]
    rows = []
    for config in ordered_configs():
        ft = results.get((config, "finetuned"), {})
        base = results.get((config, "base"), {})
        cells = [latex_escape(config_label(config)),
                 f"{int(number(ft.get('n_test')) or 0):,}"
                 if number(ft.get("n_test")) else MISSING]
        for key, _, places in RETRIEVAL:
            b, f = number(base.get(key)), number(ft.get(key))
            cells.append(f"{fmt(b, places)} $\\to$ {fmt(f, places)}")
        rows.append(cells)
    write(os.path.join(out_dir, "tab_retrieval.tex"),
          table("Retrieval quality before and after alignment. Each "
                "model queries an index built by the encoder being "
                "measured, so the comparison reflects the encoder and "
                "not a shared index.",
                "tab:retrieval", "lc" + "c" * len(RETRIEVAL),
                header, rows))


def table_hallucination(results, out_dir: str) -> None:
    """
    Hallucination and omission together.

    Reporting either alone invites the wrong conclusion: a model that
    says almost nothing scores well on hallucination because there is
    nothing to flag, and a model that enumerates every structure scores
    well on omission. The pair is the measurement.
    """
    header = ["Model / Dataset",
              "Halluc. few", "Halluc. zero",
              "Omis. few", "Omis. zero",
              "\\% halluc. (few)", "\\% omitted (few)"]
    rows = []
    for config in ordered_configs():
        few = results.get((config, "finetuned"), {})
        zero = results.get((config, "finetuned_zero_shot"), {})
        rows.append([
            latex_escape(config_label(config)),
            fmt(number(few.get("hallucination_rate"))),
            fmt(number(zero.get("hallucination_rate"))),
            fmt(number(few.get("omission_rate"))),
            fmt(number(zero.get("omission_rate"))),
            fmt(number(few.get("pct_hallucinated_samples")), 1),
            fmt(number(few.get("pct_omitted_samples")), 1),
        ])
    write(os.path.join(out_dir, "tab_hallucination.tex"),
          table("Negation-aware hallucination and omission. "
                "Hallucination is the share of asserted medical terms "
                "absent from the reference; omission is the share of "
                "the reference's terms the prediction does not assert. "
                "Terms are extracted clause by clause, so a negated "
                "finding is not counted as asserted. Omission is "
                "undefined where a reference asserts no terms, and "
                "those samples are excluded from its mean. Lower is "
                "better throughout.",
                "tab:hallucination", "l" + "c" * 6, header, rows,
                star=True))


def table_timing(results, training, out_dir: str) -> None:
    """
    Fine-tuning cost and per-query latency.

    The end-to-end column is what a clinician would experience: query
    image in, caption out. It is split into its three stages because a
    single total cannot say which part to attack.
    """
    header = ["Model / Dataset", "Fine-tune (h)", "Links"] + \
        [name for _, name, _ in TIMING]
    rows = []
    for config in ordered_configs():
        record = training.get(config, {})
        row = results.get((config, "finetuned"), {})
        hours = number(record.get("finetune_hours"))
        if hours is None:
            seconds = number(record.get("finetune_seconds"))
            # Older records predate finetune_seconds; recover it from
            # the two stages rather than reporting the cost as absent.
            if seconds is None:
                total = 0.0
                for stage in ("stage1", "stage2"):
                    total += number(
                        (record.get(stage) or {}).get("seconds")) or 0.0
                seconds = total or None
            hours = seconds / 3600.0 if seconds else None
        cells = [latex_escape(config_label(config)),
                 fmt(hours, 1),
                 str(record.get("chain_links", MISSING))]
        for key, _, places in TIMING:
            cells.append(fmt(number(row.get(key)), places))
        rows.append(cells)
    write(os.path.join(out_dir, "tab_timing.tex"),
          table("Fine-tuning cost and inference latency. Fine-tuning "
                "hours sum the two stages on one GPU, excluding queue "
                "time between chained jobs. Latency is the mean per "
                "query over the test split, in seconds, for few-shot "
                "generation with fine-tuned weights: encoding the query "
                "image, searching the index, generating the caption, "
                "and the end-to-end total.",
                "tab:timing", "lcc" + "c" * len(TIMING), header, rows,
                star=True))


def table_ngram(results, out_dir: str) -> None:
    """The n-gram metrics, kept as an appendix table."""
    header = ["Model / Dataset"] + [name for _, name, _ in NGRAM]
    rows = []
    for config in ordered_configs():
        row = results.get((config, "finetuned"), {})
        cells = [latex_escape(config_label(config))]
        for key, _, places in NGRAM:
            cells.append(fmt(number(row.get(key)), places))
        rows.append(cells)
    write(os.path.join(out_dir, "tab_ngram.tex"),
          table("Surface-overlap metrics for the fine-tuned models with "
                "few-shot generation, reported for comparability with "
                "prior work. These measure agreement with the "
                "reference's wording rather than its clinical content, "
                "which is why the entity-level metrics of "
                "Table~\\ref{tab:main-results} carry the argument.",
                "tab:ngram", "l" + "c" * len(NGRAM), header, rows,
                star=True))


# ════════════════════════════════════════════════════════════════════
#  Significance
# ════════════════════════════════════════════════════════════════════

def bootstrap_ci(values: Sequence[float], iterations: int = 2000,
                 alpha: float = 0.05,
                 seed: int = 42) -> Tuple[float, float, float]:
    """Mean and a percentile bootstrap interval."""
    data = [v for v in values if v is not None]
    if not data:
        return (float("nan"),) * 3
    rng = random.Random(seed)
    n = len(data)
    mean = sum(data) / n
    means = []
    for _ in range(iterations):
        sample = [data[rng.randrange(n)] for _ in range(n)]
        means.append(sum(sample) / n)
    means.sort()
    lo = means[int((alpha / 2) * iterations)]
    hi = means[min(iterations - 1, int((1 - alpha / 2) * iterations))]
    return mean, lo, hi


def paired_permutation(a: Sequence[float], b: Sequence[float],
                       iterations: int = 5000, seed: int = 42) -> float:
    """
    Two-sided paired permutation test on the mean difference.

    Paired because both states score the *same* test samples, and
    permutation because per-sample metric differences are neither normal
    nor independent of sample difficulty. Returns a p-value.
    """
    pairs = [(x, y) for x, y in zip(a, b)
             if x is not None and y is not None]
    if len(pairs) < 2:
        return float("nan")
    diffs = [x - y for x, y in pairs]
    observed = abs(sum(diffs) / len(diffs))
    rng = random.Random(seed)
    extreme = 0
    for _ in range(iterations):
        total = 0.0
        for d in diffs:
            total += d if rng.random() < 0.5 else -d
        if abs(total / len(diffs)) >= observed - 1e-12:
            extreme += 1
    return (extreme + 1) / (iterations + 1)


def per_sample(root: str, config: str, suffix: str) -> Dict[str, Dict]:
    """Per-sample scores from a predictions CSV, keyed by image id."""
    path = os.path.join(eval_dir(root, config),
                        f"predictions_test{suffix}.csv")
    out: Dict[str, Dict] = {}
    for row in read_csv(path):
        image_id = row.get("image_id")
        if image_id:
            out[image_id] = row
    return out


def table_significance(root: str, out_dir: str,
                       iterations: int = 5000) -> None:
    """
    Fine-tuned against base, per sample, with a p-value.

    The headline tables report two means and their difference. Whether
    that difference is distinguishable from sampling noise needs the
    per-sample scores, which `predictions_test*.csv` carries.
    """
    metrics = [(key, name) for key, name, _ in HEADLINE]
    header = ["Model / Dataset", "Metric", "Base", "Fine-tuned",
              "$\\Delta$ (95\\% CI)", "$p$"]
    rows: List[List[str]] = []

    for config in ordered_configs():
        ft = per_sample(root, config, "")
        base = per_sample(root, config, "_base")
        shared = sorted(set(ft) & set(base))
        if not shared:
            continue
        for key, name in metrics:
            a = [number(ft[i].get(key)) for i in shared]
            b = [number(base[i].get(key)) for i in shared]
            pairs = [(x, y) for x, y in zip(a, b)
                     if x is not None and y is not None]
            if not pairs:
                continue
            diffs = [x - y for x, y in pairs]
            mean_d, lo, hi = bootstrap_ci(diffs, iterations=2000)
            p = paired_permutation([x for x, _ in pairs],
                                   [y for _, y in pairs],
                                   iterations=iterations)
            mean_a = sum(x for x, _ in pairs) / len(pairs)
            mean_b = sum(y for _, y in pairs) / len(pairs)
            stars = ("$^{**}$" if p < 0.01 else
                     "$^{*}$" if p < 0.05 else "")
            rows.append([
                latex_escape(config_label(config)), name,
                f"{mean_b:.3f}", f"{mean_a:.3f}",
                f"{mean_d:+.3f} [{lo:+.3f}, {hi:+.3f}]",
                (f"{p:.3f}" if p == p else MISSING) + stars,
            ])

    if not rows:
        rows = [[MISSING] * len(header)]
        notes = ("No per-sample predictions found. They are written by "
                 "\\texttt{evaluate\\_model.py} as "
                 "\\texttt{runs/*/eval/predictions\\_test*.csv}.")
    else:
        notes = (f"Paired permutation test over the samples both states "
                 f"scored, {iterations} resamples; the interval is a "
                 f"percentile bootstrap of the mean difference. "
                 f"$^{{*}}p<0.05$, $^{{**}}p<0.01$. For hallucination "
                 f"and omission a negative $\\Delta$ is an "
                 f"improvement.")
    write(os.path.join(out_dir, "tab_significance.tex"),
          table("Fine-tuned against base weights, per sample.",
                "tab:significance", "llcccc", header, rows, notes=notes,
                star=True))


def table_qualitative(root: str, out_dir: str, n: int = 3) -> None:
    """A few predictions beside their references, for the reader's eye."""
    blocks: List[str] = []
    for config in ordered_configs():
        rows = read_csv(os.path.join(eval_dir(root, config),
                                     "predictions_test.csv"))
        if not rows:
            continue
        rng = random.Random(42)
        picked = rng.sample(rows, min(n, len(rows)))
        for row in picked:
            reference = latex_escape((row.get("reference") or "")[:400])
            prediction = latex_escape((row.get("prediction") or "")[:400])
            retrieved = latex_escape((row.get("retrieved_1_caption")
                                      or "")[:240])
            blocks.append(
                f"\\paragraph{{{latex_escape(config_label(config))} "
                f"({latex_escape(row.get('image_id', ''))})}}\n"
                f"\\textbf{{Top retrieved:}} {retrieved}\\\\\n"
                f"\\textbf{{Reference:}} {reference}\\\\\n"
                f"\\textbf{{Generated:}} {prediction}\n")
    if not blocks:
        blocks = ["% No predictions found yet.\n"]
    write(os.path.join(out_dir, "qualitative_examples.tex"),
          "% Generated by make_paper_assets.py\n" + "\n".join(blocks))


# ════════════════════════════════════════════════════════════════════
#  Figures
# ════════════════════════════════════════════════════════════════════

def figures(root: str, results, training, out_dir: str) -> None:
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("  ! matplotlib is not installed; skipping figures")
        return

    configs = ordered_configs()

    # ── training curves ─────────────────────────────────────────────
    have = [c for c in configs if training.get(c)]
    if have:
        fig, axes = plt.subplots(1, 2, figsize=(11, 4))
        for stage, ax in ((1, axes[0]), (2, axes[1])):
            for config in have:
                epochs = training[config].get(f"stage{stage}", {}) \
                    .get("epochs", [])
                if not epochs:
                    continue
                xs = [e["epoch"] for e in epochs]
                ax.plot(xs, [e["train_loss"] for e in epochs],
                        marker="o", ms=3, label=f"{config_label(config)}")
                ax.plot(xs, [e["val_loss"] for e in epochs],
                        marker="s", ms=3, ls="--", alpha=0.6)
            ax.set_title(f"Stage {stage} "
                         f"({'alignment' if stage == 1 else 'generation'})")
            ax.set_xlabel("epoch")
            ax.set_ylabel("loss")
            ax.grid(alpha=0.3)
        axes[0].legend(fontsize=6, ncol=2)
        fig.suptitle("Solid: training loss.  Dashed: validation loss "
                     "(the checkpoint is chosen on this).", fontsize=8)
        fig.tight_layout()
        fig.savefig(os.path.join(out_dir, "fig_training_curves.pdf"))
        plt.close(fig)
        print(f"  wrote {out_dir}/fig_training_curves.pdf")

    # ── headline metrics ────────────────────────────────────────────
    keys = [key for key, _, _ in HEADLINE]
    names = [name for _, name, _ in HEADLINE]
    present = [c for c in configs if results.get((c, "finetuned"))]
    if present:
        fig, ax = plt.subplots(figsize=(10, 4))
        width = 0.8 / max(1, len(present))
        for i, config in enumerate(present):
            row = results[(config, "finetuned")]
            # A metric that has not been computed is left out of the
            # chart, not drawn as a zero-height bar. A zero bar reads
            # as a measured zero, which is the one thing it is not.
            pairs = [(x, number(row.get(k)))
                     for x, k in enumerate(keys)]
            xs = [x + i * width for x, v in pairs if v is not None]
            values = [v for _, v in pairs if v is not None]
            if not values:
                continue
            ax.bar(xs, values, width=width, label=config_label(config))
        ax.set_xticks([x + 0.4 for x in range(len(keys))])
        ax.set_xticklabels(names)
        ax.set_ylabel("score")
        ax.legend(fontsize=6, ncol=2)
        ax.grid(axis="y", alpha=0.3)
        ax.set_title("Fine-tuned, few-shot, each on its own test split")
        fig.tight_layout()
        fig.savefig(os.path.join(out_dir, "fig_metric_comparison.pdf"))
        plt.close(fig)
        print(f"  wrote {out_dir}/fig_metric_comparison.pdf")

    # ── base vs fine-tuned deltas ───────────────────────────────────
    pairs = [c for c in configs
             if results.get((c, "finetuned")) and results.get((c, "base"))]
    if pairs:
        fig, ax = plt.subplots(figsize=(10, 4))
        width = 0.8 / max(1, len(pairs))
        for i, config in enumerate(pairs):
            ft, base = results[(config, "finetuned")], results[(config, "base")]
            xs, deltas = [], []
            for x, k in enumerate(keys):
                a, b = number(ft.get(k)), number(base.get(k))
                if a is None or b is None:
                    continue       # no delta exists; draw nothing
                xs.append(x + i * width)
                deltas.append(a - b)
            if not deltas:
                continue
            ax.bar(xs, deltas, width=width, label=config_label(config))
        ax.axhline(0, color="black", lw=0.8)
        ax.set_xticks([x + 0.4 for x in range(len(keys))])
        ax.set_xticklabels(names)
        ax.set_ylabel("fine-tuned $-$ base")
        ax.legend(fontsize=6, ncol=2)
        ax.grid(axis="y", alpha=0.3)
        ax.set_title("What fine-tuning changed")
        fig.tight_layout()
        fig.savefig(os.path.join(out_dir, "fig_base_vs_finetuned.pdf"))
        plt.close(fig)
        print(f"  wrote {out_dir}/fig_base_vs_finetuned.pdf")

    # ── few-shot against zero-shot ──────────────────────────────────
    both = [c for c in configs
            if results.get((c, "finetuned"))
            and results.get((c, "finetuned_zero_shot"))]
    if both:
        fig, axes = plt.subplots(1, len(keys), figsize=(2.1 * len(keys), 3.4),
                                 sharex=True)
        if len(keys) == 1:
            axes = [axes]
        for ax, key, name in zip(axes, keys, names):
            few_vals, zero_vals, labels = [], [], []
            for config in both:
                f = number(results[(config, "finetuned")].get(key))
                z = number(results[(config, "finetuned_zero_shot")].get(key))
                if f is None or z is None:
                    continue
                few_vals.append(f)
                zero_vals.append(z)
                labels.append(config_label(config))
            if not few_vals:
                ax.set_axis_off()
                ax.set_title(f"{name}\n(pending)", fontsize=7)
                continue
            xs = range(len(few_vals))
            ax.bar([x - 0.2 for x in xs], few_vals, width=0.4,
                   label="few-shot")
            ax.bar([x + 0.2 for x in xs], zero_vals, width=0.4,
                   label="zero-shot", hatch="//", alpha=0.85)
            ax.set_title(name, fontsize=8)
            ax.set_xticks(list(xs))
            ax.set_xticklabels(labels, rotation=90, fontsize=5)
            ax.grid(axis="y", alpha=0.3)
        axes[0].set_ylabel("score")
        axes[0].legend(fontsize=6)
        fig.suptitle("Retrieval-augmented (few-shot) against unaugmented "
                     "(zero-shot) generation", fontsize=9)
        fig.tight_layout()
        fig.savefig(os.path.join(out_dir, "fig_fewshot_vs_zeroshot.pdf"))
        plt.close(fig)
        print(f"  wrote {out_dir}/fig_fewshot_vs_zeroshot.pdf")

    # ── hallucination against omission ──────────────────────────────
    # Plotted as a scatter rather than two bar charts, because the point
    # is the trade-off: the bottom-left corner is the only good place to
    # be, and a model can only look good on one axis by being bad on the
    # other.
    hx, hy, hlabels, hmarkers = [], [], [], []
    for config in configs:
        for state, marker in (("finetuned", "o"),
                              ("finetuned_zero_shot", "^")):
            row = results.get((config, state))
            if not row:
                continue
            h = number(row.get("hallucination_rate"))
            o = number(row.get("omission_rate"))
            if h is None or o is None:
                continue
            hx.append(h)
            hy.append(o)
            hlabels.append(config_label(config)
                           + ("" if state == "finetuned" else " (zero)"))
            hmarkers.append(marker)
    if hx:
        fig, ax = plt.subplots(figsize=(6, 4.8))
        for x, y, label, marker in zip(hx, hy, hlabels, hmarkers):
            ax.scatter(x, y, s=70, marker=marker)
            ax.annotate(label, (x, y), fontsize=6,
                        xytext=(5, 4), textcoords="offset points")
        ax.set_xlabel("hallucination rate (lower better)")
        ax.set_ylabel("omission rate (lower better)")
        ax.set_title("Fabrication against silence\n"
                     "circles: few-shot,  triangles: zero-shot",
                     fontsize=9)
        ax.grid(alpha=0.3)
        fig.tight_layout()
        fig.savefig(os.path.join(out_dir, "fig_hallucination_omission.pdf"))
        plt.close(fig)
        print(f"  wrote {out_dir}/fig_hallucination_omission.pdf")

    # ── alignment against generation ────────────────────────────────
    xs, ys, labels = [], [], []
    for config in configs:
        record, row = training.get(config), results.get((config, "finetuned"))
        if not record or not row:
            continue
        loss = number(record.get("stage1", {}).get("best_val_loss"))
        score = number(row.get("bertscore_f"))
        if loss is None or score is None:
            continue
        xs.append(loss)
        ys.append(score)
        labels.append(config_label(config))
    if xs:
        fig, ax = plt.subplots(figsize=(6, 4.5))
        ax.scatter(xs, ys, s=60)
        for x, y, label in zip(xs, ys, labels):
            ax.annotate(label, (x, y), fontsize=6,
                        xytext=(4, 4), textcoords="offset points")
        ax.set_xlabel("stage 1 best validation loss (lower = better aligned)")
        ax.set_ylabel("BERTScore F1 (few-shot)")
        ax.set_title("Does better alignment give better reports?")
        ax.grid(alpha=0.3)
        fig.tight_layout()
        fig.savefig(os.path.join(out_dir, "fig_alignment_vs_generation.pdf"))
        plt.close(fig)
        print(f"  wrote {out_dir}/fig_alignment_vs_generation.pdf")


# ════════════════════════════════════════════════════════════════════

def main() -> int:
    parser = argparse.ArgumentParser(
        description="Build the paper's tables and figures from the runs.")
    parser.add_argument("--root", default=".")
    parser.add_argument("--out", default=None,
                        help="output directory (default <root>/paper_assets)")
    parser.add_argument("--tables", action="store_true",
                        help="tables only; skip figures")
    parser.add_argument("--stats", action="store_true",
                        help="significance table only")
    parser.add_argument("--iterations", type=int, default=5000)
    args = parser.parse_args()

    root = os.path.abspath(args.root)
    out_dir = args.out or os.path.join(root, "paper_assets")
    os.makedirs(out_dir, exist_ok=True)

    results = load_results(root)
    training = load_training(root)

    evaluated = sum(1 for c in ordered_configs()
                    if results.get((c, "finetuned")))
    print("MedVision V2 — paper assets")
    n_study = len(study_configs())
    print(f"  {len(training)}/{n_study} configurations trained")
    print(f"  {evaluated}/{n_study} evaluated (fine-tuned, few-shot)")
    zero = sum(1 for c in ordered_configs()
               if results.get((c, "finetuned_zero_shot")))
    print(f"  {zero}/{n_study} evaluated zero-shot")
    print()

    if args.stats:
        table_significance(root, out_dir, args.iterations)
        return 0

    table_main(results, out_dir)
    table_base_vs_finetuned(results, out_dir)
    table_fewshot_vs_zeroshot(results, out_dir)
    table_training(training, out_dir)
    table_retrieval(results, out_dir)
    table_hallucination(results, out_dir)
    table_timing(results, training, out_dir)
    table_ngram(results, out_dir)
    table_significance(root, out_dir, args.iterations)
    table_qualitative(root, out_dir)

    if not args.tables:
        figures(root, results, training, out_dir)

    print()
    print(f"Assets in {out_dir}. In the paper:")
    print("    \\input{paper_assets/tab_main_results}")
    print(f"Anything not yet run appears as '{MISSING}' rather than 0.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
