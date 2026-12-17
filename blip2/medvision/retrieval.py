# medvision/retrieval.py
"""
FAISS index build and top-k retrieval, shared by all 8 configurations.

One implementation, so the base-model and fine-tuned runs retrieve
through exactly the same code and the comparison between them is not
confounded by how the index was built. Each run gets its own index
directory — the base model retrieves with base embeddings, the
fine-tuned model with fine-tuned embeddings — and the index records
which encoder produced it so they cannot be mixed up.

No PCA whitening and no hard-negative mining: the study runs without
both, so vectors go in as the encoder produced them (L2-normalised for
cosine similarity via inner product).
"""
from __future__ import annotations

import json
import logging
import os
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence

import numpy as np

logger = logging.getLogger(__name__)


@dataclass
class Neighbour:
    """One retrieved case."""
    caption: str
    score: float
    image_id: str
    rank: int

    def as_dict(self) -> Dict[str, Any]:
        return {"rank": self.rank, "score": round(float(self.score), 6),
                "image_id": self.image_id, "caption": self.caption}


@dataclass
class RetrievalIndex:
    """
    A FAISS index plus the captions it points at.

    `encoder` records whether the embeddings came from the base or the
    fine-tuned encoder; `dim` guards against appending vectors of the
    wrong width, which in V1 produced a vstack error deep inside a run.
    """
    index: Any = None
    captions: List[str] = field(default_factory=list)
    image_ids: List[str] = field(default_factory=list)
    dim: int = 0
    encoder: str = "unknown"
    metric: str = "cosine"

    def __len__(self) -> int:
        return len(self.captions)

    # ---- persistence ----

    def save(self, directory: str) -> None:
        import faiss

        os.makedirs(directory, exist_ok=True)
        faiss.write_index(self.index, os.path.join(directory, "faiss.index"))
        with open(os.path.join(directory, "metadata.json"), "w",
                  encoding="utf-8") as f:
            json.dump({
                "captions": self.captions,
                "image_ids": self.image_ids,
                "dim": self.dim,
                "encoder": self.encoder,
                "metric": self.metric,
                "size": len(self.captions),
            }, f)
        logger.info(
            f"index saved: {directory} "
            f"({len(self.captions)} vectors, dim={self.dim}, "
            f"encoder={self.encoder})"
        )

    @classmethod
    def load(cls, directory: str) -> Optional["RetrievalIndex"]:
        """Returns None when the directory holds no usable index."""
        import faiss

        idx_path = os.path.join(directory, "faiss.index")
        meta_path = os.path.join(directory, "metadata.json")
        if not (os.path.isfile(idx_path) and os.path.isfile(meta_path)):
            return None
        with open(meta_path, encoding="utf-8") as f:
            meta = json.load(f)
        obj = cls(
            index=faiss.read_index(idx_path),
            captions=meta.get("captions", []),
            image_ids=meta.get("image_ids", []),
            dim=int(meta.get("dim", 0)),
            encoder=meta.get("encoder", "unknown"),
            metric=meta.get("metric", "cosine"),
        )
        logger.info(
            f"index loaded: {directory} ({len(obj)} vectors, "
            f"dim={obj.dim}, encoder={obj.encoder})"
        )
        return obj

    # ---- query ----

    def search(self, query: np.ndarray, top_k: int = 3,
               exclude_image_id: Optional[str] = None) -> List[Neighbour]:
        """
        Nearest neighbours for one query embedding.

        The query is normalised and width-checked here, because a
        mismatch between query and index width is otherwise a confusing
        failure inside FAISS.

        `exclude_image_id` drops the query's own entry from the results.
        Stage-2 training retrieves from the training corpus the query
        itself belongs to, so without this the top neighbour is the gold
        caption and the model learns to copy its own prompt instead of
        reading the image. Evaluation never needs it: the test images are
        not in the index.
        """
        q = np.asarray(query, dtype=np.float32).reshape(1, -1)
        if q.shape[1] != self.dim:
            raise ValueError(
                f"Query dim {q.shape[1]} != index dim {self.dim}. The query "
                f"encoder and the index encoder ({self.encoder}) disagree; "
                f"rebuild the index with the encoder you are querying with."
            )
        q = _l2_normalise(q)
        # Over-fetch so that dropping the self-match still leaves top_k.
        want = top_k + (1 if exclude_image_id is not None else 0)
        k = min(want, len(self.captions))
        if k == 0:
            return []
        scores, idx = self.index.search(q, k)
        out: List[Neighbour] = []
        for s, i in zip(scores[0], idx[0]):
            if i < 0 or i >= len(self.captions):
                continue
            image_id = (self.image_ids[i] if i < len(self.image_ids)
                        else str(i))
            if exclude_image_id is not None and image_id == exclude_image_id:
                continue
            out.append(Neighbour(
                caption=self.captions[i],
                score=float(s),
                image_id=image_id,
                rank=len(out),
            ))
            if len(out) >= top_k:
                break
        return out


def _l2_normalise(x: np.ndarray) -> np.ndarray:
    """Unit-norm rows, so inner product equals cosine similarity."""
    x = np.asarray(x, dtype=np.float32)
    norms = np.linalg.norm(x, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return np.ascontiguousarray(x / norms, dtype=np.float32)


def build_index(embeddings: np.ndarray,
                captions: Sequence[str],
                image_ids: Sequence[str],
                encoder: str) -> RetrievalIndex:
    """
    Build a flat inner-product index over L2-normalised embeddings.

    Flat rather than IVF: these corpora are tens of thousands of vectors,
    where exact search costs little and removes nlist/nprobe as a source
    of run-to-run variation between the 8 configurations.
    """
    import faiss

    emb = np.asarray(embeddings, dtype=np.float32)
    if emb.ndim != 2:
        raise ValueError(f"embeddings must be 2-D, got shape {emb.shape}")
    if len(captions) != emb.shape[0]:
        raise ValueError(
            f"{emb.shape[0]} embeddings but {len(captions)} captions"
        )

    emb = _l2_normalise(emb)
    index = faiss.IndexFlatIP(emb.shape[1])
    index.add(emb)

    logger.info(
        f"built {encoder} index: {emb.shape[0]} vectors, dim={emb.shape[1]}"
    )
    return RetrievalIndex(
        index=index,
        captions=list(captions),
        image_ids=list(image_ids),
        dim=int(emb.shape[1]),
        encoder=encoder,
    )


def top1_similarity(neighbour_lists: Sequence[Sequence[Neighbour]]) -> float:
    """Mean cosine similarity to the nearest neighbour, as the paper reports."""
    firsts = [ns[0].score for ns in neighbour_lists if ns]
    return float(sum(firsts) / len(firsts)) if firsts else 0.0
