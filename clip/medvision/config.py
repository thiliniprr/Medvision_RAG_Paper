# medvision/config.py
"""
One configuration for all 8 study configurations.

The study is 4 models x 2 datasets. Every configuration shares the same
optimisation settings so that differences in the results come from the
model and the dataset, not from the hyperparameters:

    effective batch size, learning rates, epochs, warmup, LoRA rank,
    projection dimension, contrastive temperature, retrieval depth.

Only the *micro*-batch varies, and only because of GPU memory: a 4B model
at 512 tokens and a 0.5B model at 2048 tokens cannot hold the same
micro-batch on one card. Gradient accumulation makes up the difference, so
the effective batch — the thing that actually shapes the optimisation —
is identical across all 8.

Checkpoint selection is on the validation split. The test split is read
once, for the final numbers, and never used to choose a checkpoint.
"""
from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Dict, List, Optional


# ════════════════════════════════════════════════════════════════════
#  Shared optimisation settings — identical for all 8 configurations
# ════════════════════════════════════════════════════════════════════

#: Effective batch size, held constant via gradient accumulation.
EFFECTIVE_BATCH_SIZE = 32

#: The V3 study protocol's sample caps — see StudyConfig for the
#: rationale. protocol_caps() is the normalised form that records and
#: full_run checks compare against.
PROTOCOL_TRAIN_CAP = 21443
#: V3.1: evaluation moved from the first 1,000 test rows to a seeded
#: random sample of 2,500 — large enough for the clinical metrics on
#: ROCOv2's mixed modalities, still affordable (the full splits would
#: cost ~7x). The seed makes every pass score the same 2,500 cases.
PROTOCOL_EVAL_CAP = 2500
PROTOCOL_INDEX_CAP = 21443

#: The seed for drawing the evaluation sample (date of the decision).
#: ROCOv2 exposes no modality column, so the draw is uniform; at
#: n=2,500 of 9,904 the modality mix tracks the split's own mix.
EVAL_SAMPLE_SEED = 20261213


def study_configs() -> list:
    """
    The configurations this study reports.

    ALL_CONFIGS keeps every model the code supports (CLIP included);
    MEDVISION_MODELS, a space-separated list of model keys, narrows the
    study. The V3 deadline run sets it to "blip2 llava_ov medgemma", so
    collection and the paper tables neither look for nor report CLIP.
    """
    keys = os.environ.get("MEDVISION_MODELS", "").split()
    if not keys:
        return list(ALL_CONFIGS)
    return [(m, d) for m, d in ALL_CONFIGS if m in keys]


def select_run_id(root: str, config_name: str) -> "Optional[str]":
    """
    Which run under runs/<config>/*/ represents this configuration.

    Per-job run directories mean a configuration can have several
    attempts side by side. The one that counts is the newest directory
    (by training_record.json mtime) whose record says full_run — i.e.
    it ran the study protocol. If none qualifies, the newest directory
    with any training record, so collect can still report partial
    state; if none at all, None.
    """
    import glob as _glob
    import json as _json

    base = os.path.join(root, "runs", config_name)
    best: "Optional[str]" = None
    best_mtime = -1.0
    fallback: "Optional[str]" = None
    fallback_mtime = -1.0
    for record_path in _glob.glob(os.path.join(base, "*",
                                               "training_record.json")):
        try:
            with open(record_path) as handle:
                record = _json.load(handle)
            mtime = os.path.getmtime(record_path)
        except (OSError, ValueError):
            continue
        run_id = os.path.basename(os.path.dirname(record_path))
        if record.get("full_run") and mtime > best_mtime:
            best, best_mtime = run_id, mtime
        if mtime > fallback_mtime:
            fallback, fallback_mtime = run_id, mtime
    return best or fallback


def select_stage1_run(root: str, config_name: str) -> "Optional[str]":
    """
    The run under runs/<config>/*/ whose STAGE-1 retriever counts.

    The V3.1 design trains only stage 1 and prompts base generators, so
    a run cancelled during stage 2 is complete for this purpose and has
    no training_record.json — the resume state is the source of truth:
    the newest run whose state says stage 1 finished with the protocol
    train cap wins.
    """
    import glob as _glob
    import json as _json

    best, best_mtime = None, -1.0
    for state_path_ in _glob.glob(os.path.join(root, "runs", config_name,
                                               "*", "resume_state.json")):
        try:
            with open(state_path_) as handle:
                raw = _json.load(handle)
            mtime = os.path.getmtime(state_path_)
        except (OSError, ValueError):
            continue
        stage1 = raw.get("stage1", {})
        caps = raw.get("caps", {}) or {}
        if not stage1.get("finished"):
            continue
        # Reject a run only when its state NAMES a different train cap.
        # States written before 2026-12-13 21:45 carry caps of null even
        # for protocol runs (fresh states were created without stamping
        # them — fixed in resume.load_state), so null passes; smoke and
        # ad-hoc runs name their caps and are still refused. Smoke also
        # lives under runs_smoke/, never here.
        train_cap = caps.get("train")
        if train_cap is not None and train_cap != PROTOCOL_TRAIN_CAP:
            continue
        run_dir = os.path.dirname(state_path_)
        if not os.path.isdir(os.path.join(run_dir, "stage1_alignment")):
            continue
        if mtime > best_mtime:
            best = os.path.basename(run_dir)
            best_mtime = mtime
    return best


def protocol_caps() -> dict:
    """The protocol's caps, normalised like medvision.resume does."""
    return {"train": PROTOCOL_TRAIN_CAP,
            "eval": PROTOCOL_EVAL_CAP,
            "index": PROTOCOL_INDEX_CAP}

#: Stage 1 aligns image and caption embeddings (contrastive).
#: V3 protocol: 3 epochs per stage. 5+5 was sized for an open-ended
#: budget; the 2026-12-13 deadline run needs the slowest configuration
#: (medgemma on ROCO) to finish inside ~11 h on one GH200.
#: CLIP arm: the small encoder trains a 30-epoch budget with best-validation
#: checkpoint selection (compute parity: 30 CLIP epochs cost about a third of
#: one 3-epoch MedGemma run on the same GPU). The larger encoders use the
#: shared 3-epoch budget in their own folders.
STAGE1_EPOCHS = 30
STAGE1_LR = 2e-4
STAGE1_WARMUP_RATIO = 0.1

#: Stage 2 trains caption generation from retrieved neighbours.
STAGE2_EPOCHS = 3

#: Early stopping: stop a stage once this many consecutive epochs pass
#: without a new best validation loss. 0 disables it (train the full budget;
#: the best checkpoint is promoted either way).
EARLY_STOP_PATIENCE = 0
STAGE2_LR = 1e-4
STAGE2_WARMUP_RATIO = 0.05

CONTRASTIVE_TEMPERATURE = 0.07
WEIGHT_DECAY = 0.01
MAX_GRAD_NORM = 1.0
LABEL_SMOOTHING = 0.0

#: LoRA adapters (the three generative models).
LORA_R = 32
LORA_ALPHA = 64
LORA_DROPOUT = 0.05

#: Shared contrastive projection space.
PROJECTION_DIM = 256
PROJECTION_HIDDEN_DIM = 1024
PROJECTION_NUM_LAYERS = 3
PROJECTION_DROPOUT = 0.1

#: Retrieval depth for the study: 3 neighbours ground each caption.
TOP_K = 3

#: Generation length tracks the retrieved captions' mean length, within
#: this fractional slack, clamped to [floor, ceiling] tokens.
LENGTH_SLACK = 0.25
LENGTH_FLOOR = 24
LENGTH_CEILING = 512

#: Generation sampling, identical across models.
GEN_TEMPERATURE = 0.3
GEN_TOP_P = 0.9
GEN_REPETITION_PENALTY = 1.1
GEN_DO_SAMPLE = True
GEN_NUM_BEAMS = 1

#: BERTScore backbone. deberta-xlarge-mnli overflows on long radiology
#: reports ("int too big to convert"), so the study uses roberta-large.
#: BERTScore's encoder. The canonical repository id, not the bare
#: `roberta-large` alias: that alias still resolves for most endpoints
#: but its Xet storage path 404s —
#:     HTTP 404 .../api/models/roberta-large/xet-read-token/...
#: which fails a prefetch and would fail a job. Same weights either way.
BERTSCORE_MODEL = "FacebookAI/roberta-large"

#: bert_score looks the layer count up by model name, and only knows the
#: legacy spelling. Passing it explicitly means the canonical name works
#: and the value is the same 17 the library would have chosen.
BERTSCORE_NUM_LAYERS = 17
BERTSCORE_BATCH_SIZE = 32

SEED = 42


# ════════════════════════════════════════════════════════════════════
#  Per-model settings
# ════════════════════════════════════════════════════════════════════

def _read_scale(name: str, default: float = 1.0) -> float:
    raw = os.environ.get(name, "")
    if not raw:
        return default
    try:
        scale = float(raw)
    except ValueError:
        return default
    return scale if scale > 0 else default


def _micro_scale(stage: int = 1) -> float:
    """
    Site multiplier on the micro-batches, by stage.

    A bigger card can hold more per step, and `grad_accum` divides by
    exactly as much, so the effective batch and the number of optimizer
    steps are unchanged. The two stages are *not* equally safe to scale,
    which is why there are two variables:

    `MEDVISION_MICRO_SCALE` (stage 1). Stage 1's contrastive negatives
    are the other examples in the micro-batch, so scaling it changes the
    objective: 8 negatives and 16 negatives are different experiments.
    It must therefore be identical across all 8 configurations of a
    study. If some configurations have already trained at 1, this stays
    at 1 — a faster site is not a reason to make the runs
    incomparable. Default 1.

    `MEDVISION_MICRO_SCALE_STAGE2` (stage 2). Stage 2 has no in-batch
    negatives: the loss is a per-sample language-modelling loss averaged
    over the micro-batches of one optimizer step. Scaling it is
    therefore mathematically neutral — same gradient, same schedule,
    fewer and larger forward passes — and is pure throughput. Defaults
    to the stage-1 scale when unset, so an explicit
    MEDVISION_MICRO_SCALE=2 still behaves as it did before.

    Both values are recorded per stage in each run's record, so a
    reader can check what any given number was produced with.
    """
    stage1 = _read_scale("MEDVISION_MICRO_SCALE")
    if stage == 1:
        return stage1
    return _read_scale("MEDVISION_MICRO_SCALE_STAGE2", stage1)


@dataclass(frozen=True)
class ModelSpec:
    """What differs between models: weights, memory envelope, LoRA targets."""
    key: str
    label: str
    hf_name: str

    #: Largest micro-batch that fits one RTX Pro 6000 for each stage.
    #: Gradient accumulation brings the effective batch to
    #: EFFECTIVE_BATCH_SIZE, so these affect speed and memory only.
    stage1_micro_batch: int
    stage2_micro_batch: int

    #: Token budget for stage-2 targets. Must comfortably exceed the
    #: reference captions, or training sees truncated targets while
    #: evaluation asks for full-length output.
    max_seq_length: int

    lora_target_modules: List[str]
    vision_hidden_size: int
    text_hidden_size: int

    #: Gated repositories need HF_TOKEN.
    gated: bool = False
    torch_dtype: str = "bfloat16"
    load_in_4bit: bool = False

    def micro_batch(self, stage: int) -> int:
        """
        Micro-batch for a stage, after any site scaling.

        `MEDVISION_MICRO_SCALE` multiplies the tuned values so a card
        with more memory does more per step. It never changes the
        effective batch — `grad_accum` divides by exactly as much — so
        the optimisation is the same and only the time taken differs.

        The scaled value is clamped to the effective batch, because a
        micro-batch larger than the effective batch would mean an
        optimizer step on more examples than the study specifies.
        """
        base = (self.stage1_micro_batch if stage == 1
                else self.stage2_micro_batch)
        scale = _micro_scale(stage)
        if scale == 1:
            return base
        scaled = max(1, int(base * scale))
        return min(scaled, EFFECTIVE_BATCH_SIZE)

    def grad_accum(self, stage: int) -> int:
        """
        Accumulation steps, so micro-batch x accum is the same for all 8.

        This is what makes the comparison fair: whatever each model can
        hold on one card, every configuration takes an optimizer step on
        EFFECTIVE_BATCH_SIZE examples.
        """
        return max(1, EFFECTIVE_BATCH_SIZE // self.micro_batch(stage))


MODELS: Dict[str, ModelSpec] = {
    "clip": ModelSpec(
        key="clip",
        label="CLIP+MedGemma",
        hf_name="openai/clip-vit-base-patch32",
        stage1_micro_batch=32,
        stage2_micro_batch=8,
        # CLIP's text encoder is hard-capped at 77 tokens; generation is
        # delegated to MedGemma, which uses the shared 512 budget.
        max_seq_length=512,
        lora_target_modules=[],          # CLIP is fine-tuned directly
        vision_hidden_size=768,
        text_hidden_size=512,
        gated=True,                      # the MedGemma generator is gated
    ),
    "blip2": ModelSpec(
        key="blip2",
        label="BLIP-2 OPT-2.7B",
        hf_name="Salesforce/blip2-opt-2.7b",
        stage1_micro_batch=16,
        stage2_micro_batch=8,
        # V1 used 75 here, apparently copied from CLIP's 77-token limit
        # and mislabelled "OPT-2.7B context window". OPT-2.7B holds 2048,
        # and MIMIC findings routinely exceed 75 tokens, so V1 trained
        # BLIP-2 on truncated targets.
        max_seq_length=512,
        lora_target_modules=["q_proj", "k_proj", "v_proj", "out_proj",
                             "fc1", "fc2"],
        vision_hidden_size=1408,
        text_hidden_size=2560,
    ),
    "llava_ov": ModelSpec(
        key="llava_ov",
        label="LLaVA-OneVision 0.5B",
        hf_name="llava-hf/llava-onevision-qwen2-0.5b-ov-hf",
        stage1_micro_batch=8,
        stage2_micro_batch=4,
        max_seq_length=512,
        lora_target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                             "gate_proj", "up_proj", "down_proj"],
        vision_hidden_size=1152,
        text_hidden_size=896,
    ),
    "medgemma": ModelSpec(
        key="medgemma",
        label="MedGemma 4B-IT",
        hf_name="google/medgemma-4b-it",
        stage1_micro_batch=8,
        stage2_micro_batch=4,
        max_seq_length=512,
        lora_target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                             "gate_proj", "up_proj", "down_proj"],
        vision_hidden_size=1152,
        text_hidden_size=2560,
        gated=True,
    ),
}

#: The repository the CLIP pipeline generates with. CLIP retrieves; the
#: captions are written by MedGemma, so that repo is needed whenever the
#: CLIP configuration runs, whether or not MedGemma itself is in the
#: selection.
#:
#: Derived from the `medgemma` spec rather than written out again, so the
#: two cannot drift apart. It lives here, beside the specs, rather than
#: in the adapter, because `prefetch_cache.py` needs it to list the
#: repositories to download and must stay importable on a login node
#: that has no numpy, torch or peft — importing an adapter for one
#: string defeated exactly that.
CLIP_GENERATOR_HF_NAME: str = MODELS["medgemma"].hf_name



# ════════════════════════════════════════════════════════════════════
#  Per-dataset settings
# ════════════════════════════════════════════════════════════════════

@dataclass(frozen=True)
class DatasetSpec:
    key: str
    label: str
    hf_name: str
    image_column: str

    #: Caption columns in priority order. The study uses findings rather
    #: than impressions wherever a dataset offers both.
    caption_columns: List[str]
    id_columns: List[str]

    #: Clinical-term vocabulary to score Clinical F1 and hallucination
    #: against: chest-specific for MIMIC, broader for ROCOv2's mixed
    #: modalities.
    term_vocabulary: str


DATASETS: Dict[str, DatasetSpec] = {
    "mimic": DatasetSpec(
        key="mimic",
        label="MIMIC-CXR (chest X-ray)",
        hf_name="MLforHealthcare/mimic-cxr",
        image_column="image",
        caption_columns=["findings", "impression", "reports"],
        id_columns=["dicom_id", "subject_id", "study_id"],
        term_vocabulary="chest_xray",
    ),
    "roco": DatasetSpec(
        key="roco",
        label="ROCOv2 (multimodal radiology)",
        hf_name="eltorio/ROCOv2-radiology",
        image_column="image",
        caption_columns=["caption", "captions"],
        id_columns=["image_id", "id"],
        term_vocabulary="multimodal",
    ),
}


# ════════════════════════════════════════════════════════════════════
#  Paths
# ════════════════════════════════════════════════════════════════════

@dataclass
class Paths:
    """Everything one configuration writes, under runs/<model>_<dataset>/."""
    root: str
    model_key: str
    dataset_key: str
    #: Set by --smoke: the run lives under runs_smoke/, not runs/.
    smoke: bool = False
    #: One directory per submitted job: runs/<config>/<run_id>/.
    #: run_study.sh sets MEDVISION_RUN_ID to <date>_job<slurm id> and a
    #: chained follow-on job inherits it, so a continuation shares the
    #: directory and everything else gets a fresh one. Nothing can
    #: overwrite a previous run's checkpoints, records or logs: the
    #: three contamination incidents of 2026-12-11..13 all came from
    #: unrelated jobs meeting in one shared directory.
    run_id: str = "local"

    @property
    def config_name(self) -> str:
        return f"{self.model_key}_{self.dataset_key}"

    @property
    def run_dir(self) -> str:
        # A smoke run gets its own tree. On 2026-12-13 a smoke array
        # submitted beside the real jobs wrote into runs/<config>/ and
        # replaced their state with an 8-example run. Smoke output is
        # never a result, so it never shares a directory with one.
        tree = "runs_smoke" if self.smoke else "runs"
        return os.path.join(self.root, tree, self.config_name,
                            self.run_id or "local")

    @property
    def stage1_dir(self) -> str:
        return os.path.join(self.run_dir, "stage1_alignment")

    @property
    def stage2_dir(self) -> str:
        return os.path.join(self.run_dir, "stage2_generation")

    @property
    def best_model_dir(self) -> str:
        """Best-on-validation checkpoint — the one evaluation loads."""
        return os.path.join(self.run_dir, "best_model")

    @property
    def index_dir(self) -> str:
        return os.path.join(self.run_dir, "faiss_index")

    @property
    def base_index_dir(self) -> str:
        """Separate index built from the un-finetuned encoder."""
        return os.path.join(self.run_dir, "faiss_index_base")

    @property
    def eval_dir(self) -> str:
        return os.path.join(self.run_dir, "eval")

    @property
    def predictions_csv(self) -> str:
        return os.path.join(self.eval_dir, "predictions_test.csv")

    @property
    def log_dir(self) -> str:
        return os.path.join(self.run_dir, "logs")

    def ensure(self) -> None:
        for d in (self.run_dir, self.stage1_dir, self.stage2_dir,
                  self.best_model_dir, self.index_dir, self.base_index_dir,
                  self.eval_dir, self.log_dir):
            os.makedirs(d, exist_ok=True)


# ════════════════════════════════════════════════════════════════════
#  Resolved configuration for one model x dataset
# ════════════════════════════════════════════════════════════════════

@dataclass
class StudyConfig:
    model: ModelSpec
    dataset: DatasetSpec
    paths: Paths

    #: Sample caps. The defaults are the STUDY PROTOCOL, identical for
    #: every configuration so the comparison stays controlled:
    #:   train  21,443 — all of MIMIC-CXR's train split, and the same
    #:          count selected from ROCOv2 (first N, deterministic), so
    #:          each model sees the same amount of data per dataset;
    #:   eval    1,000 — fixed test-set sample per dataset; four
    #:          generation passes per configuration make the full ROCO
    #:          test split (~10k) unaffordable at 200 BU/GPU-h;
    #:   index  21,443 — the retrieval corpus is exactly the training
    #:          corpus, matching what stage 2 retrieved from.
    #: 0 means the whole split (CLI: pass -1). A run only counts as a
    #: protocol run ("full_run" in its records) if its caps equal these.
    max_train_samples: int = PROTOCOL_TRAIN_CAP
    max_eval_samples: int = PROTOCOL_EVAL_CAP
    max_index_samples: int = PROTOCOL_INDEX_CAP

    device: str = "cuda"
    hf_cache_dir: Optional[str] = None

    # ---- shared settings, surfaced for convenience ----
    top_k: int = TOP_K
    effective_batch_size: int = EFFECTIVE_BATCH_SIZE
    seed: int = SEED

    @property
    def name(self) -> str:
        return self.paths.config_name

    def describe(self) -> Dict[str, object]:
        """Flat record of everything that defines this run, for the log."""
        return {
            "config": self.name,
            "model": self.model.label,
            "model_hf": self.model.hf_name,
            "dataset": self.dataset.label,
            "dataset_hf": self.dataset.hf_name,
            "effective_batch_size": EFFECTIVE_BATCH_SIZE,
            "stage1_micro_batch": self.model.micro_batch(1),
            "stage1_grad_accum": self.model.grad_accum(1),
            "stage2_micro_batch": self.model.micro_batch(2),
            "stage2_grad_accum": self.model.grad_accum(2),
            "stage1_epochs": STAGE1_EPOCHS,
            "stage2_epochs": STAGE2_EPOCHS,
            "stage1_lr": STAGE1_LR,
            "stage2_lr": STAGE2_LR,
            "contrastive_temperature": CONTRASTIVE_TEMPERATURE,
            "lora_r": LORA_R,
            "lora_alpha": LORA_ALPHA,
            "projection_dim": PROJECTION_DIM,
            "max_seq_length": self.model.max_seq_length,
            "top_k": self.top_k,
            "bertscore_model": BERTSCORE_MODEL,
            "checkpoint_selection": "best validation loss",
            "seed": self.seed,
        }


#: Environment variables that may carry the token, in the order the
#: HuggingFace libraries themselves consult them.
TOKEN_ENV_VARS = ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN",
                  "HUGGINGFACEHUB_API_TOKEN", "HUGGINGFACE_TOKEN")

#: File names a token is commonly kept under, alongside the study.
TOKEN_FILENAMES = ("hf_token", "hf_token.txt", ".hf_token")


def _read_token_file(path: str) -> Optional[str]:
    """
    Read a token out of a file, tolerating the shapes people write.

    A token file may hold the bare token, or a shell-style assignment
    copied from a job script (`export HF_TOKEN=<token>`), or have
    comment lines above it. All three are accepted, because the
    alternative is a 401 against a repository the user does have access
    to — which is how a V1 run was lost.
    """
    try:
        with open(path, encoding="utf-8") as f:
            lines = f.read().splitlines()
    except OSError:
        return None

    def clean(value: str) -> str:
        return value.strip().strip('"').strip("'").strip()

    bare: List[str] = []
    for line in lines:
        text = line.strip()
        if not text or text.startswith("#"):
            continue
        if text.startswith("export "):
            text = text[len("export "):].strip()

        if "=" in text:
            key, _, value = text.partition("=")
            # Only an assignment to a *token* variable counts. Pointing
            # HF_TOKEN_FILE at a general environment file would otherwise
            # return the first variable in it — HF_HOME, say — and the
            # resulting 401 would look like a revoked token.
            if key.strip().upper() in TOKEN_ENV_VARS:
                value = clean(value)
                if value:
                    return value
            continue

        bare.append(clean(text))

    # No assignment matched, so the file holds the token on its own —
    # which is what `cat ~/.hf_token` implies.
    for candidate in bare:
        if candidate.startswith("hf_"):
            return candidate
    if len(bare) == 1 and bare[0]:
        return bare[0]
    return None


def token_file_candidates() -> List[str]:
    """
    Where a token file is looked for, in order.

    `HF_TOKEN_FILE` is the explicit answer. Otherwise: the location
    `huggingface-cli login` writes, then a token file kept beside the
    study, in the working directory, or in the home directory — which is
    where it usually lives in practice.
    """
    candidates: List[str] = []

    explicit = os.environ.get("HF_TOKEN_FILE")
    if explicit:
        candidates.append(os.path.expanduser(explicit))

    hf_home = os.environ.get("HF_HOME")
    if hf_home:
        candidates.append(os.path.join(hf_home, "token"))

    # The study root is the directory holding the medvision package.
    package_dir = os.path.dirname(os.path.abspath(__file__))
    study_root = os.path.dirname(package_dir)
    roots = [study_root, os.path.dirname(study_root), os.getcwd(),
             os.path.expanduser("~")]

    seen = set()
    for root in roots:
        if not root or root in seen:
            continue
        seen.add(root)
        for name in TOKEN_FILENAMES:
            candidates.append(os.path.join(root, name))
    return candidates


def hf_token() -> Optional[str]:
    """
    HuggingFace token for gated repositories.

    Environment first, then a token file. Never hardcoded: a literal in
    the source would both commit a credential and override whichever
    token actually has access, which is exactly what produced a run of
    401s against MedGemma in V1.
    """
    for var in TOKEN_ENV_VARS:
        val = os.environ.get(var)
        if val and val.strip():
            return val.strip()

    for path in token_file_candidates():
        if os.path.isfile(path):
            token = _read_token_file(path)
            if token:
                return token
    return None


def describe_token_source() -> str:
    """
    Where the token came from, for the log — never the token itself.

    Printed at the start of a run so a 401 can be diagnosed without
    guessing which of several tokens was actually used.
    """
    for var in TOKEN_ENV_VARS:
        val = os.environ.get(var)
        if val and val.strip():
            return f"environment variable {var}"
    for path in token_file_candidates():
        if os.path.isfile(path) and _read_token_file(path):
            return f"file {path}"
    return "not found"


def build_config(model_key: str,
                 dataset_key: str,
                 root: str = ".",
                 **overrides) -> StudyConfig:
    """Resolve one of the 8 configurations by name."""
    if model_key not in MODELS:
        raise KeyError(
            f"Unknown model '{model_key}'. Choose from: {sorted(MODELS)}"
        )
    if dataset_key not in DATASETS:
        raise KeyError(
            f"Unknown dataset '{dataset_key}'. Choose from: {sorted(DATASETS)}"
        )
    model = MODELS[model_key]
    dataset = DATASETS[dataset_key]
    paths = Paths(root=root, model_key=model_key, dataset_key=dataset_key,
                  run_id=os.environ.get("MEDVISION_RUN_ID") or "local")
    cfg = StudyConfig(model=model, dataset=dataset, paths=paths)
    for k, v in overrides.items():
        if not hasattr(cfg, k):
            raise AttributeError(f"StudyConfig has no field '{k}'")
        setattr(cfg, k, v)
    return cfg


#: The 8 configurations of the study, in reporting order.
ALL_CONFIGS: List[tuple] = [
    (m, d) for m in ("clip", "blip2", "llava_ov", "medgemma")
    for d in ("mimic", "roco")
]
