# MedVision: Evidence-Grounded Multimodal Radiology Report Generation

Source code for the paper *"Evidence-Grounded Multimodal Radiology Report
Generation with a CLIP–FAISS–MedGemma Architecture"*: a controlled comparison
of four contrastively fine-tuned retrieval encoders (CLIP, BLIP-2,
LLaVA-OneVision 0.5B, MedGemma 4B) feeding frozen base generators, on
identical seeded test samples of MIMIC-CXR and ROCOv2.

Try out the model https://itc-nlp-medvx.rd.tuni.fi/report/


## Layout

One self-contained folder per retrieval model — each holds a complete copy of
the code, so every model trains and evaluates in isolation and no run can
overwrite another's outputs (this mirrors how the study ran on its clusters):

```
clip/        CLIP ViT-B/32 arm   (30-epoch budget, best-validation checkpoint)
blip2/       BLIP-2 arm          (shared 3-epoch budget)
llava_ov/    LLaVA-OneVision arm (shared 3-epoch budget)
medgemma/    MedGemma 4B arm     (shared 3-epoch budget)
paper/       LaTeX source and figures of the paper
results/     aggregate metric tables produced by the study
```

The four folders are identical except `medvision/config.py` (CLIP's epoch
budget; the small encoder trains 30 epochs in about a third of the wall time
of one 3-epoch MedGemma run on the same GPU) and `clip/medvision/train.py`,
which additionally carries optional early stopping (disabled by default,
`EARLY_STOP_PATIENCE = 0`).

Inside each model folder:

```
medvision/          package: config, datasets, adapters, training, retrieval,
                    generation, evaluation, metrics, resume logic
train_model.py      stage-1 contrastive fine-tuning + FAISS index build
eval_grid.py        few-shot / zero-shot report generation + lexical metrics
                    + paired cross-modal retrieval (resumable; skips finished
                    cells unless --force)
score_clinical.py   RadGraph-XL + RaTEScore scoring of the prediction CSVs
                    (run in the separate pinned environment, see below)
grid_results.py     collects per-cell metrics into one summary table
tools/base_retrieval.py   paired retrieval of the BASE (pre-fine-tuning)
                    encoder, for the fine-tuning-gain comparison
run_study.sh        orchestrator (phases: train | eval | evalgrid | collect |
                    prefetch ...); submit_study.sh / eval_submit.sh are SLURM
                    wrappers; sites/ holds per-cluster environment hooks
check_env.py        verifies the environment before long runs
prefetch_cache.py   downloads models/datasets into HF_HOME for offline nodes
```

## Setup

```bash
python3 -m venv venv && source venv/bin/activate
pip install -r requirements.txt            # install torch per your CUDA first
python -m nltk.downloader wordnet omw-1.4  # METEOR data
```

Gated models (MedGemma) need a Hugging Face token. Export it from a file or
secret store — never hardcode it:

```bash
export HF_TOKEN=$(cat ~/.hf_token)
export HF_HOME=/path/to/model-cache        # optional, shared cache
```

## Data

Dataset identifiers are configured in `medvision/config.py`. ROCOv2 is openly
available. **MIMIC-CXR requires credentialed PhysioNet access under its data
use agreement; nothing from MIMIC-CXR (images, reports, predictions) is
redistributed in this repository, and generated prediction CSVs must never be
committed** (the `.gitignore` enforces this).

## Running one model arm

From inside the model's folder (shown for `clip/`; identical elsewhere):

```bash
# 1. stage-1 fine-tuning + index, one dataset at a time
MEDVISION_MODELS=clip MEDVISION_STAGE1_ONLY=1 \
  bash run_study.sh train clip mimic
MEDVISION_MODELS=clip MEDVISION_STAGE1_ONLY=1 \
  bash run_study.sh train clip roco

# 2. few-shot + zero-shot evaluation grid for this retriever
python3 eval_grid.py --retriever clip --dataset mimic --root .
python3 eval_grid.py --retriever clip --dataset roco  --root .

# 3. base-encoder retrieval (the "before fine-tuning" comparison)
python3 tools/base_retrieval.py --model clip --dataset mimic
python3 tools/base_retrieval.py --model clip --dataset roco
```

On a SLURM cluster, set `MEDVISION_ROOT` to the model folder explicitly in
`--export` (see `submit.sh.example`) so the job never resolves paths from the
submission directory.

## Clinical metrics (separate environment)

RadGraph-XL requires exact dependency pins that conflict with the training
environment, so scoring runs in its own venv/conda env:

```bash
python3 -m venv venv-clinical && source venv-clinical/bin/activate
pip install -r requirements-clinical.txt
python3 score_clinical.py --root .   # scores every predictions CSV under runs/
```

Empty generations are scored by a fixed convention (F1 0, hallucination 0,
omission 1 where the reference has entities); see the paper's protocol section.

## Collecting results

```bash
python3 grid_results.py --root .        # one model folder
python3 grid_results.py --multi <dir>   # across sibling model folders;
                                        # zero-shot rows are deduplicated per generator
```

Output: `results_grid/summary.csv` and `summary.md` (the tables in `results/`
were produced this way).

## Reproducibility

Training seed 42; evaluation samples drawn with seed 20261213 (2,500 cases per
corpus), so every pipeline sees identical test cases. One run directory per
job; generation is journaled and resumable; finished evaluation cells are
skipped unless `--force` is passed.

## License

TBD.
