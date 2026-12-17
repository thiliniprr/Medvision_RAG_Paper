#!/usr/bin/env python3
"""
V3.1 grid evaluation: fine-tuned STAGE-1 retrievers, BASE generators.

One invocation evaluates every cell that belongs to one retriever on
one dataset, sequentially on one GPU, writing into the retriever's own
stage-1 run directory:

  retriever    cells (mode, generator)
  ---------    -----------------------------------------------------
  blip2        few-shot blip2->blip2, few-shot blip2->medgemma,
               zero-shot blip2
  llava_ov     few-shot llava_ov->llava_ov, few-shot llava_ov->medgemma,
               zero-shot llava_ov
  medgemma     few-shot medgemma->medgemma, zero-shot medgemma
  clip         few-shot clip->medgemma, zero-shot medgemma

Zero-shot cells are retriever-independent (no retrieval, default length
budget), so each generator's zero-shot runs exactly once per dataset, in
the job of the like-named retriever; the collector reuses it for every
combination that shares the generator. Few-shot prompts carry top-3
retrieved cases; the metrics also report recall@5 and the paired
image<->text recall@1/3/5 of the retriever itself.

Generators are evaluated at published base weights: a same-backbone
generator runs with its stage-1 LoRA disabled during generation, and
CLIP's MedGemma generator never had adapters under a stage-1 checkpoint.

Usage (inside a GPU job; run_study.sh evalgrid wraps this):
    python3 eval_grid.py --retriever blip2 --dataset mimic [--run-id ID]
"""
import argparse
import logging
import sys

logger = logging.getLogger("eval_grid")

#: (generator, mode) cells per retriever. Order: cheap few-shot first,
#: zero-shot last, so a walltime cut costs the most re-runnable cell.
GRID = {
    "blip2":    [("blip2", "few_shot"), ("medgemma", "few_shot"),
                 ("blip2", "zero_shot")],
    "llava_ov": [("llava_ov", "few_shot"), ("medgemma", "few_shot"),
                 ("llava_ov", "zero_shot")],
    "medgemma": [("medgemma", "few_shot"), ("medgemma", "zero_shot")],
    "clip":     [("medgemma", "few_shot"), ("medgemma", "zero_shot")],
}


def state_tag(retriever: str, generator: str, mode: str) -> str:
    """
    The cell's name in every output filename.

    Zero-shot tags carry only the generator: the cell is
    retriever-independent by construction, and the collector matches it
    to every combination that shares the generator.
    """
    if mode == "zero_shot":
        return f"zs-{generator}"
    return f"s1-{retriever}-gen-{generator}"


def main() -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--retriever", required=True,
                        choices=sorted(GRID))
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--root", default=".")
    parser.add_argument("--run-id", default="",
                        help="stage-1 run directory name under "
                             "runs/<config>/; default: the newest run "
                             "whose state says stage 1 finished at the "
                             "protocol caps")
    parser.add_argument("--cells", default="",
                        help="comma list like 'medgemma:few_shot' to run "
                             "a subset of the retriever's cells")
    parser.add_argument("--time-budget", type=float, default=0.0,
                        help="seconds of walltime; 0 asks SLURM")
    parser.add_argument("--force", action="store_true",
                        help="re-run cells even when their metrics file "
                             "already exists (default: skip them)")
    args = parser.parse_args()

    import os

    from medvision.config import build_config, select_stage1_run
    from medvision.cli import log_token_source
    from medvision.adapters import build_adapter
    from medvision.evaluate import evaluate
    from medvision.resume import deadline_from_environment

    retriever_key = args.retriever
    run_id = args.run_id or select_stage1_run(
        args.root, f"{retriever_key}_{args.dataset}")
    if not run_id:
        logger.error(
            f"no finished stage-1 run for {retriever_key}_{args.dataset} "
            f"under {args.root}/runs — train stage 1 first")
        return 2

    cells = GRID[retriever_key]
    if args.cells:
        wanted = {tuple(c.split(":")) for c in args.cells.split(",")}
        cells = [c for c in cells if c in wanted]
        if not cells:
            logger.error(f"--cells matched nothing in {GRID[retriever_key]}")
            return 2

    # The CLI normally wires $HF_HOME into every config; eval_grid must
    # do the same. Without it, model loads fall back to the default hub
    # cache ($HF_HOME/hub) — where the study's models are NOT (they live
    # at the cache root, and the hub duplicates were deleted on
    # 2026-12-13 to free quota) — and an offline compute node then dies
    # with "couldn't find them in the cached files" (job 3959870).
    hf_cache = os.environ.get("HF_HOME") or None

    cfg = build_config(retriever_key, args.dataset, root=args.root)
    cfg.hf_cache_dir = hf_cache
    cfg.paths.run_id = run_id
    logger.info(f"grid: retriever {retriever_key} on {args.dataset}, "
                f"run {run_id}, cells {cells}")

    # The retriever, with its stage-1 fine-tuned weights. It also
    # generates for same-backbone cells (adapters disabled), and for
    # clip, whose generator is MedGemma and stays base under a stage-1
    # checkpoint.
    log_token_source(cfg)
    retr = build_adapter(cfg, use_finetuned=True)
    retr.checkpoint_source = "stage1"
    needs_own_generator = any(
        g == retriever_key or (retriever_key == "clip" and g == "medgemma")
        for g, _ in cells)
    retr.load(generator=needs_own_generator)
    if not retr.trained:
        logger.error(f"stage-1 checkpoint did not load from run {run_id}")
        return 2
    retr.generate_with_base = True

    # One shared cross generator (base weights), loaded at most once.
    cross = None

    def generator_for(gen_key: str):
        nonlocal cross
        if gen_key == retriever_key or (retriever_key == "clip"
                                        and gen_key == "medgemma"):
            return retr
        if cross is None:
            gen_cfg = build_config(gen_key, args.dataset, root=args.root)
            gen_cfg.hf_cache_dir = hf_cache
            cross = build_adapter(gen_cfg, use_finetuned=False)
            cross.load(generator=True)
            cross.generate_with_base = True
        return cross

    deadline = deadline_from_environment(args.time_budget)
    failures = []
    for gen_key, mode in cells:
        tag = state_tag(retriever_key, gen_key, mode)
        logger.info("─" * 60)
        # A cell whose aggregate metrics already exist is done: without
        # this check, every resubmission regenerated finished cells from
        # scratch (their resume journals are deleted once metrics are
        # written), burning hours of GPU on results already on disk
        # (jobs 3969702-3969705, 2026-12-14).
        suffix = tag + ("" if mode == "few_shot" else f"_{mode}")
        metrics_path = os.path.join(cfg.paths.eval_dir,
                                    f"metrics_{suffix}.json")
        if os.path.exists(metrics_path) and not args.force:
            logger.info(f"cell {tag} [{mode}]: metrics already written "
                        f"({metrics_path}) — skipping (--force to redo)")
            continue
        logger.info(f"cell: {tag} [{mode}]")
        try:
            evaluate(cfg, use_finetuned=True, mode=mode,
                     retriever=retr, generator=generator_for(gen_key),
                     state_tag=tag, deadline=deadline)
        except Exception as e:  # noqa: BLE001
            logger.exception(f"cell {tag} failed: {e}")
            failures.append(tag)

    if failures:
        logger.error(f"{len(failures)} cell(s) failed: {failures}")
        return 1
    logger.info("all cells done")
    return 0


if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)-7s %(name)s | %(message)s",
        datefmt="%H:%M:%S")
    sys.exit(main())
