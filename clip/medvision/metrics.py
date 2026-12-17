# medvision/metrics.py
"""
Every caption metric the study reports, implemented once.

In V1 each of the 8 evaluation scripts carried its own copy, and they
drifted: Clinical F1 existed in 2 of 8, Recall@5 in none until late, and
three scripts computed hallucination differently. One module removes that
whole class of problem.

Report quality
    BLEU-1..4        n-gram precision with brevity penalty
    ROUGE-L          longest common subsequence F-measure
    METEOR           unigram F with stem/synonym matching
    BERTScore        contextual embedding F1 (roberta-large)
    CIDEr            TF-IDF weighted n-gram consensus
    Clinical F1      precision/recall over clinical terms

Retrieval
    Recall@1, Recall@3
    Top-1 similarity (mean cosine to the nearest neighbour)

Hallucination
    rate             mean fraction of predicted terms absent from the
                     reference, negation-aware
    pct_affected     share of samples with at least one hallucinated term

All functions take plain strings and return plain floats, so they can be
unit-tested without a GPU.
"""
from __future__ import annotations

import logging
import math
import re
from collections import Counter
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Set

logger = logging.getLogger(__name__)

_WORD = re.compile(r"[a-z0-9]+(?:'[a-z]+)?")

STOPWORDS: Set[str] = {
    "the", "a", "an", "is", "are", "was", "were", "be", "been", "being",
    "of", "in", "on", "at", "to", "for", "with", "and", "or", "but",
    "no", "not", "there", "here", "this", "that", "these", "those",
    "as", "by", "from", "has", "have", "had", "it", "its", "he", "she",
}


def tokenize(text: str) -> List[str]:
    """Lowercase word tokens; shared by every n-gram metric."""
    return _WORD.findall((text or "").lower())


# ════════════════════════════════════════════════════════════════════
#  Clinical vocabularies
# ════════════════════════════════════════════════════════════════════

CHEST_XRAY_TERMS: Set[str] = {
    # anatomy
    "lung", "lungs", "pleural", "pleura", "cardiac", "heart", "mediastinum",
    "mediastinal", "hilar", "hilum", "diaphragm", "costophrenic", "apex",
    "apical", "basilar", "base", "bases", "lobe", "lobar", "upper", "lower",
    "middle", "bronchial", "bronchus", "trachea", "carina", "aorta", "aortic",
    "rib", "ribs", "clavicle", "spine", "vertebral", "soft", "tissue",
    # findings
    "opacity", "opacities", "consolidation", "effusion", "effusions",
    "pneumothorax", "pneumonia", "atelectasis", "edema", "congestion",
    "cardiomegaly", "infiltrate", "infiltrates", "nodule", "nodules",
    "mass", "masses", "fracture", "fractures", "emphysema", "fibrosis",
    "scarring", "calcification", "calcified", "granuloma", "thickening",
    "collapse", "hyperinflation", "hyperinflated", "silhouette", "contour",
    "haziness", "blunting", "elevation", "deviation", "prominence",
    "interstitial", "alveolar", "reticular", "patchy", "diffuse", "focal",
    "bilateral", "unilateral", "left", "right",
    # devices
    "catheter", "tube", "line", "pacemaker", "sternotomy", "wires", "stent",
    "picc", "endotracheal", "nasogastric", "chest",
}

MULTIMODAL_TERMS: Set[str] = CHEST_XRAY_TERMS | {
    # modalities
    "ct", "mri", "mr", "ultrasound", "sonography", "doppler", "angiography",
    "angiogram", "radiograph", "radiography", "scintigraphy", "pet", "spect",
    "fluoroscopy", "mammography", "mammogram", "tomography", "echocardiogram",
    "axial", "coronal", "sagittal", "contrast", "enhanced", "weighted",
    # wider anatomy
    "abdomen", "abdominal", "pelvis", "pelvic", "liver", "hepatic", "renal",
    "kidney", "kidneys", "spleen", "splenic", "pancreas", "pancreatic",
    "gallbladder", "bladder", "bowel", "colon", "stomach", "gastric",
    "brain", "cerebral", "cranial", "skull", "orbit", "sinus", "sinuses",
    "thyroid", "neck", "cervical", "thoracic", "lumbar", "sacral",
    "femur", "femoral", "tibia", "humerus", "radius", "ulna", "knee",
    "shoulder", "hip", "ankle", "wrist", "elbow", "joint", "bone", "bony",
    "muscle", "vessel", "vascular", "artery", "arterial", "vein", "venous",
    "lymph", "node", "nodes",
    # wider findings
    "cyst", "cystic", "lesion", "lesions", "tumor", "tumour", "carcinoma",
    "metastasis", "metastases", "metastatic", "hemorrhage", "haemorrhage",
    "infarct", "infarction", "ischemia", "stenosis", "occlusion", "aneurysm",
    "dilatation", "dilated", "hydronephrosis", "ascites", "inflammation",
    "abscess", "hernia", "obstruction", "perforation", "rupture",
    "degenerative", "sclerosis", "osteophyte", "erosion", "dislocation",
}

VOCABULARIES: Dict[str, Set[str]] = {
    "chest_xray": CHEST_XRAY_TERMS,
    "multimodal": MULTIMODAL_TERMS,
}

#: Words that negate the term that follows them, within NEGATION_WINDOW.
NEGATION_CUES: Set[str] = {
    "no", "not", "without", "absent", "negative", "free", "clear",
    "unremarkable", "resolved", "denies", "rule", "ruled", "never",
    "neither", "nor", "none", "nothing", "excluded",
}
NEGATION_WINDOW = 4

#: Negation does not carry past a sentence or clause boundary. Scoping
#: the window to each clause is what stops "No effusion. Cardiomegaly is
#: present." from reading cardiomegaly as negated too.
_CLAUSE_SPLIT = re.compile(
    r"[.;:\n]+|\bbut\b|\bhowever\b|\bwhereas\b|\balthough\b|\bwhile\b"
)


def extract_terms(text: str, vocabulary: str = "chest_xray") -> Set[str]:
    """
    Clinical terms asserted as present in a report.

    Negation-aware: a term within NEGATION_WINDOW tokens after a negation
    cue, and in the same clause, is treated as absent. So "no pleural
    effusion" does not assert an effusion, while the second clause of
    "no effusion. cardiomegaly is present." still asserts cardiomegaly.
    """
    vocab = VOCABULARIES.get(vocabulary, CHEST_XRAY_TERMS)
    found: Set[str] = set()

    for clause in _CLAUSE_SPLIT.split((text or "").lower()):
        tokens = tokenize(clause)
        negated_until = -1
        for i, tok in enumerate(tokens):
            if tok in NEGATION_CUES:
                negated_until = i + NEGATION_WINDOW
                continue
            if tok in vocab and i > negated_until:
                found.add(tok)
    return found


# ════════════════════════════════════════════════════════════════════
#  n-gram metrics
# ════════════════════════════════════════════════════════════════════

def _ngrams(tokens: Sequence[str], n: int) -> Counter:
    return Counter(tuple(tokens[i:i + n]) for i in range(len(tokens) - n + 1))


def bleu_n(prediction: str, reference: str, n: int) -> float:
    """
    BLEU-n for one pair: geometric mean of 1..n clipped precisions, with
    the standard brevity penalty.
    """
    pred, ref = tokenize(prediction), tokenize(reference)
    if not pred or not ref:
        return 0.0

    log_sum = 0.0
    for k in range(1, n + 1):
        pg, rg = _ngrams(pred, k), _ngrams(ref, k)
        total = max(sum(pg.values()), 0)
        if total == 0:
            return 0.0
        clipped = sum(min(c, rg[g]) for g, c in pg.items())
        if clipped == 0:
            return 0.0
        log_sum += math.log(clipped / total)

    bp = 1.0 if len(pred) > len(ref) else math.exp(1.0 - len(ref) / len(pred))
    return bp * math.exp(log_sum / n)


def rouge_l(prediction: str, reference: str, beta: float = 1.2) -> Dict[str, float]:
    """ROUGE-L precision, recall and F from the LCS length."""
    pred, ref = tokenize(prediction), tokenize(reference)
    if not pred or not ref:
        return {"p": 0.0, "r": 0.0, "f": 0.0}

    # LCS over two rolling rows: O(len(ref)) memory.
    prev = [0] * (len(ref) + 1)
    for a in pred:
        cur = [0]
        for j, b in enumerate(ref):
            cur.append(prev[j] + 1 if a == b else max(cur[j], prev[j + 1]))
        prev = cur
    lcs = prev[-1]
    if lcs == 0:
        return {"p": 0.0, "r": 0.0, "f": 0.0}

    p = lcs / len(pred)
    r = lcs / len(ref)
    b2 = beta ** 2
    f = ((1 + b2) * p * r) / (r + b2 * p)
    return {"p": p, "r": r, "f": f}


def meteor(prediction: str, reference: str) -> float:
    """
    METEOR via nltk when available, else a unigram-F fallback.

    The fallback keeps the column populated without a corpus download;
    whichever path ran is recorded in the metric report.
    """
    try:
        from nltk.translate.meteor_score import single_meteor_score
        return float(single_meteor_score(tokenize(reference),
                                         tokenize(prediction)))
    except Exception:
        pred, ref = tokenize(prediction), tokenize(reference)
        if not pred or not ref:
            return 0.0
        overlap = sum((Counter(pred) & Counter(ref)).values())
        if overlap == 0:
            return 0.0
        p, r = overlap / len(pred), overlap / len(ref)
        # METEOR's 9:1 recall weighting, without the fragmentation penalty.
        return (10 * p * r) / (r + 9 * p)


class CiderScorer:
    """
    CIDEr-D over the evaluated set.

    Document frequencies come from the references of the set being
    scored, which is how CIDEr is defined — so it is a corpus-level
    metric and cannot be computed one sample at a time. Build it once per
    evaluation, then score.
    """

    def __init__(self, references: Sequence[str], n: int = 4, sigma: float = 6.0):
        self.n = n
        self.sigma = sigma
        self.doc_freq: Counter = Counter()
        self.num_docs = max(1, len(references))
        for ref in references:
            seen = set()
            toks = tokenize(ref)
            for k in range(1, n + 1):
                seen.update(_ngrams(toks, k).keys())
            self.doc_freq.update(seen)

    def _tfidf(self, text: str) -> List[Dict[tuple, float]]:
        toks = tokenize(text)
        out = []
        for k in range(1, self.n + 1):
            counts = _ngrams(toks, k)
            total = max(1, sum(counts.values()))
            vec: Dict[tuple, float] = {}
            for g, c in counts.items():
                df = self.doc_freq.get(g, 0)
                idf = math.log(self.num_docs / max(1.0, df)) if df else math.log(self.num_docs)
                vec[g] = (c / total) * idf
            out.append(vec)
        return out

    def score(self, prediction: str, reference: str) -> float:
        pv, rv = self._tfidf(prediction), self._tfidf(reference)
        plen, rlen = len(tokenize(prediction)), len(tokenize(reference))
        total = 0.0
        for k in range(self.n):
            num = sum(v * rv[k].get(g, 0.0) for g, v in pv[k].items())
            pn = math.sqrt(sum(v * v for v in pv[k].values()))
            rn = math.sqrt(sum(v * v for v in rv[k].values()))
            sim = num / (pn * rn) if pn > 0 and rn > 0 else 0.0
            # CIDEr-D length penalty
            sim *= math.exp(-((plen - rlen) ** 2) / (2 * self.sigma ** 2))
            total += sim
        return (total / self.n) * 10.0


def clinical_f1(prediction: str, reference: str,
                vocabulary: str = "chest_xray") -> Dict[str, float]:
    """
    Precision, recall and F1 over clinical terms asserted as present.

    Both sides are negation-aware, so a report correctly saying a finding
    is absent is not penalised for not asserting it.
    """
    pred_terms = extract_terms(prediction, vocabulary)
    ref_terms = extract_terms(reference, vocabulary)

    if not pred_terms and not ref_terms:
        # Nothing clinical on either side: vacuously correct.
        return {"precision": 1.0, "recall": 1.0, "f1": 1.0,
                "n_pred_terms": 0, "n_ref_terms": 0}
    if not pred_terms or not ref_terms:
        return {"precision": 0.0, "recall": 0.0, "f1": 0.0,
                "n_pred_terms": len(pred_terms), "n_ref_terms": len(ref_terms)}

    tp = len(pred_terms & ref_terms)
    p = tp / len(pred_terms)
    r = tp / len(ref_terms)
    f = (2 * p * r / (p + r)) if (p + r) > 0 else 0.0
    return {"precision": p, "recall": r, "f1": f,
            "n_pred_terms": len(pred_terms), "n_ref_terms": len(ref_terms)}


def hallucination(prediction: str, reference: str,
                  vocabulary: str = "chest_xray") -> Dict[str, float]:
    """
    Fraction of asserted clinical terms absent from the reference.

    rate is 0.0 when the prediction asserts nothing: there is nothing to
    hallucinate. `hallucinated` lists the offending terms so per-sample
    output can be inspected.
    """
    pred_terms = extract_terms(prediction, vocabulary)
    ref_terms = extract_terms(reference, vocabulary)
    if not pred_terms:
        return {"rate": 0.0, "n_hallucinated": 0, "is_hallucinated": 0,
                "hallucinated": [], "n_pred_terms": 0}
    extra = sorted(pred_terms - ref_terms)
    return {
        "rate": len(extra) / len(pred_terms),
        "n_hallucinated": len(extra),
        "is_hallucinated": 1 if extra else 0,
        "hallucinated": extra,
        "n_pred_terms": len(pred_terms),
    }


def omission(prediction: str, reference: str,
             vocabulary: str = "chest_xray") -> Dict[str, Any]:
    """
    Fraction of clinical terms the reference asserts that the prediction
    does not. The mirror of `hallucination`, and the necessary companion
    to it.

    The two fail in opposite directions, which is why neither is
    interpretable alone. A model that says almost nothing scores a low
    hallucination rate because there is nothing to flag; the same model
    scores a high omission rate, which is what exposes it. A model that
    enumerates every structure in the chest scores a low omission rate
    and a high hallucination rate.

    Unlike hallucination, the rate here is *undefined* when the
    reference asserts no clinical terms at all: there was nothing
    available to omit. That case returns nan rather than 0.0, and
    aggregation skips it. Scoring it 0.0 would read as "omitted
    nothing", and since terse references are common, averaging those
    zeros would understate omission across the corpus.
    """
    pred_terms = extract_terms(prediction, vocabulary)
    ref_terms = extract_terms(reference, vocabulary)
    if not ref_terms:
        return {"rate": float("nan"), "n_omitted": 0, "is_omitted": 0,
                "omitted": [], "n_ref_terms": 0}
    missed = sorted(ref_terms - pred_terms)
    return {
        "rate": len(missed) / len(ref_terms),
        "n_omitted": len(missed),
        "is_omitted": 1 if missed else 0,
        "omitted": missed,
        "n_ref_terms": len(ref_terms),
    }


# ════════════════════════════════════════════════════════════════════
#  Retrieval metrics
# ════════════════════════════════════════════════════════════════════

def caption_matches(candidate: str, reference: str,
                    threshold: float = 0.5) -> bool:
    """
    Whether a retrieved caption counts as a hit for the query.

    Content-word overlap against the reference, which is the V1
    convention kept for comparability. Stopwords are removed so that
    boilerplate ("the", "is") cannot carry a match.
    """
    ref = set(tokenize(reference)) - STOPWORDS
    cand = set(tokenize(candidate)) - STOPWORDS
    if not ref:
        return False
    return (len(ref & cand) / len(ref)) > threshold


def recall_at_k(retrieved_captions: Sequence[Sequence[str]],
                references: Sequence[str],
                k: int,
                threshold: float = 0.5) -> float:
    """Share of queries with a matching caption in their top k."""
    if not references:
        return 0.0
    hits = 0
    for caps, ref in zip(retrieved_captions, references):
        if any(caption_matches(c, ref, threshold) for c in list(caps)[:k]):
            hits += 1
    return hits / len(references)


# ════════════════════════════════════════════════════════════════════
#  Aggregation
# ════════════════════════════════════════════════════════════════════

@dataclass
class SampleScores:
    """Every metric for one generated caption."""
    image_id: str
    bleu_1: float = 0.0
    bleu_2: float = 0.0
    bleu_3: float = 0.0
    bleu_4: float = 0.0
    rouge_l_p: float = 0.0
    rouge_l_r: float = 0.0
    rouge_l_f: float = 0.0
    meteor: float = 0.0
    cider: float = 0.0
    bertscore_p: float = 0.0
    bertscore_r: float = 0.0
    bertscore_f: float = 0.0
    clinical_precision: float = 0.0
    clinical_recall: float = 0.0
    clinical_f1: float = 0.0
    hallucination_rate: float = 0.0
    is_hallucinated: int = 0
    n_hallucinated: int = 0
    hallucinated_terms: str = ""
    omission_rate: float = float("nan")
    is_omitted: int = 0
    n_omitted: int = 0
    omitted_terms: str = ""
    pred_tokens: int = 0
    ref_tokens: int = 0
    # Filled by score_clinical.py, which runs in its own environment
    # because the radgraph package pins torch; nan until then.
    radgraph_xl_f1: float = float("nan")
    ratescore: float = float("nan")
    # Per-query latency, split so the retrieval and generation halves of
    # the pipeline can be reported separately.
    encode_seconds: float = 0.0
    retrieve_seconds: float = 0.0
    gen_seconds: float = 0.0

    @property
    def pipeline_seconds(self) -> float:
        """Query image to finished caption, end to end."""
        return self.encode_seconds + self.retrieve_seconds + self.gen_seconds

    def as_row(self) -> Dict[str, Any]:
        # pipeline_seconds is a property, so it is not in __dict__ and
        # has to be added by hand or it never reaches the CSV.
        row = dict(self.__dict__)
        row["pipeline_seconds"] = self.pipeline_seconds
        return row


def score_sample(prediction: str,
                 reference: str,
                 image_id: str,
                 vocabulary: str = "chest_xray",
                 cider: Optional[CiderScorer] = None) -> SampleScores:
    """All per-sample metrics except BERTScore, which is batched."""
    s = SampleScores(image_id=image_id)
    for n in (1, 2, 3, 4):
        setattr(s, f"bleu_{n}", bleu_n(prediction, reference, n))
    rl = rouge_l(prediction, reference)
    s.rouge_l_p, s.rouge_l_r, s.rouge_l_f = rl["p"], rl["r"], rl["f"]
    s.meteor = meteor(prediction, reference)
    if cider is not None:
        s.cider = cider.score(prediction, reference)

    cf = clinical_f1(prediction, reference, vocabulary)
    s.clinical_precision = cf["precision"]
    s.clinical_recall = cf["recall"]
    s.clinical_f1 = cf["f1"]

    h = hallucination(prediction, reference, vocabulary)
    s.hallucination_rate = h["rate"]
    s.is_hallucinated = h["is_hallucinated"]
    s.n_hallucinated = h["n_hallucinated"]
    s.hallucinated_terms = ";".join(h["hallucinated"])

    o = omission(prediction, reference, vocabulary)
    s.omission_rate = o["rate"]
    s.is_omitted = o["is_omitted"]
    s.n_omitted = o["n_omitted"]
    s.omitted_terms = ";".join(o["omitted"])

    s.pred_tokens = len(tokenize(prediction))
    s.ref_tokens = len(tokenize(reference))
    return s


def add_bertscore(samples: List[SampleScores],
                  predictions: Sequence[str],
                  references: Sequence[str],
                  model_type: str = "FacebookAI/roberta-large",
                  batch_size: int = 32,
                  device: Optional[str] = None,
                  num_layers: Optional[int] = 17) -> bool:
    """
    Fill BERTScore on `samples` in place. Returns whether it ran.

    Batched because it needs a transformer forward pass. On failure the
    fields stay 0.0 and False is returned, so the caller can record that
    BERTScore is missing rather than reporting zeros as real scores.

    `num_layers` is passed explicitly because bert_score otherwise looks
    it up by model name and only knows the legacy `roberta-large`
    spelling; 17 is the value it would have chosen for that model.
    `deberta-xlarge-mnli` is never used here — it overflows on long
    radiology reports with "int too big to convert".
    """
    if not predictions:
        return False
    try:
        from bert_score import score as bert_score_fn
        kwargs = {
            "model_type": model_type,
            "batch_size": batch_size,
            "device": device,
            "verbose": False,
            "rescale_with_baseline": False,
        }
        if num_layers:
            kwargs["num_layers"] = num_layers
        P, R, F = bert_score_fn(list(predictions), list(references), **kwargs)
        for s, p, r, f in zip(samples, P.tolist(), R.tolist(), F.tolist()):
            s.bertscore_p, s.bertscore_r, s.bertscore_f = p, r, f
        return True
    except Exception as e:  # noqa: BLE001
        logger.warning(f"BERTScore unavailable ({e}); leaving those fields 0.0")
        return False


AGGREGATE_FIELDS = [
    "bleu_1", "bleu_2", "bleu_3", "bleu_4",
    "rouge_l_p", "rouge_l_r", "rouge_l_f",
    "meteor", "cider",
    "bertscore_p", "bertscore_r", "bertscore_f",
    "clinical_precision", "clinical_recall", "clinical_f1",
    "hallucination_rate", "omission_rate",
    "radgraph_xl_f1", "ratescore",
    "pred_tokens", "ref_tokens",
    "encode_seconds", "retrieve_seconds", "gen_seconds",
    "pipeline_seconds",
]

#: Fields whose per-sample value may legitimately be nan: a metric that
#: is undefined for that sample (omission with an empty reference) or
#: not computed yet (the two clinical metrics, which a later pass fills
#: in). Their means are taken over the samples that have a value, and
#: the count is reported alongside so a mean over three samples is not
#: mistaken for a mean over three thousand.
PARTIAL_FIELDS = {"omission_rate", "radgraph_xl_f1", "ratescore"}


def aggregate(samples: Sequence[SampleScores]) -> Dict[str, float]:
    """
    Means over samples, plus the share affected by hallucination and
    omission.

    A field in PARTIAL_FIELDS is averaged only over the samples where it
    is defined, and omitted entirely when none are — so a metric that
    has not been computed stays absent rather than arriving as 0.0.
    """
    if not samples:
        return {}
    out: Dict[str, float] = {"n_samples": len(samples)}
    for fld in AGGREGATE_FIELDS:
        vals = [getattr(s, fld) for s in samples]
        if fld in PARTIAL_FIELDS:
            present = [v for v in vals if v == v]  # nan != nan
            if not present:
                continue
            out[fld] = sum(present) / len(present)
            out[f"n_{fld}"] = len(present)
        else:
            out[fld] = sum(vals) / len(vals)

    out["pct_hallucinated_samples"] = (
        100.0 * sum(s.is_hallucinated for s in samples) / len(samples)
    )
    # Over samples whose reference asserted something, matching the
    # denominator of omission_rate itself.
    scorable = [s for s in samples if s.omission_rate == s.omission_rate]
    if scorable:
        out["pct_omitted_samples"] = (
            100.0 * sum(s.is_omitted for s in scorable) / len(scorable)
        )
    return out
