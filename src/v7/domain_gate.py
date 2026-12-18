"""Domain gate: per-document centroid cosine similarity filter."""

# ANCHOR: embeddings per source -> L2-normalized doc centroids; query passes if max sim >= threshold.
# Supports prebuilt corpus_centroid.npy in active snapshot dir for fast cold start.

from __future__ import annotations

from collections import defaultdict
from functools import lru_cache
from pathlib import Path
from typing import Sequence

import numpy as np

from config.settings import settings
from src.indexing.vector_store import load_vector_store
from utils.logging import logger

CORPUS_CENTROID_FILENAME = "corpus_centroid.npy"


def _l2_normalize(vec: np.ndarray) -> np.ndarray:
    norm = np.linalg.norm(vec)
    return vec / norm if norm > 0 else vec


def compute_doc_centroids(
    embeddings: np.ndarray, metadatas: Sequence[dict | None] | None = None
) -> np.ndarray | None:
    """Compute L2-normalized centroid(s) grouped by metadata source."""
    arr = np.asarray(embeddings, dtype=np.float32)
    if arr.size == 0:
        return None
    metas = metadatas or []
    grouped: dict[str, list[np.ndarray]] = defaultdict(list)
    for idx, emb in enumerate(arr):
        meta = metas[idx] if idx < len(metas) else None
        source = (meta or {}).get("source") or "__default__"
        grouped[source].append(emb)

    doc_centroids = [_l2_normalize(np.mean(vecs, axis=0)) for vecs in grouped.values()]
    return (
        doc_centroids[0] if len(doc_centroids) == 1 else np.stack(doc_centroids, axis=0)
    )


def _load_prebuilt_centroid(snapshot_dir: str | Path) -> np.ndarray | None:
    """Load precomputed corpus_centroid.npy when present in the snapshot dir."""
    candidate = Path(snapshot_dir) / CORPUS_CENTROID_FILENAME
    if not candidate.is_file():
        return None
    try:
        arr = np.load(candidate, allow_pickle=False)
        arr = np.asarray(arr, dtype=np.float32)
        if arr.size == 0 or arr.ndim not in (1, 2):
            raise ValueError(f"unexpected centroid shape {arr.shape}")
        logger.info(
            "Domain gate: loaded prebuilt centroids",
            path=str(candidate),
            shape=list(arr.shape),
        )
        return arr
    except Exception as exc:
        logger.warning(
            "Domain gate: failed to load prebuilt centroids, falling back to live scan",
            path=str(candidate),
            error=str(exc),
        )
        return None


@lru_cache(maxsize=1)
def get_corpus_centroid() -> np.ndarray | None:
    """Compute or load L2-normalized centroid(s) grouped by source document. Cached per process.

    Returns a 2D array of shape (num_docs, dim) when multiple sources exist,
    a 1D array (dim,) for a single source, or None for an empty corpus
    (sentinel that disables the gate so is_in_domain passes everything).
    """
    prebuilt = _load_prebuilt_centroid(settings.CHROMA_DB_PATH)
    if prebuilt is not None:
        return prebuilt

    vs = load_vector_store()
    result = vs._collection.get(include=["embeddings", "metadatas"])
    embeddings = np.array(result["embeddings"], dtype=np.float32)
    if embeddings.size == 0:
        logger.warning("Domain gate: corpus has no embeddings — gate disabled.")
        return None

    centroids = compute_doc_centroids(embeddings, result.get("metadatas") or [])
    if centroids is None:
        return None
    n_docs = 1 if centroids.ndim == 1 else centroids.shape[0]
    logger.info(
        f"Domain gate: {n_docs} doc centroids computed from"
        f" {len(embeddings)} chunks, dim={embeddings.shape[1]}"
    )
    return centroids


def cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    """Cosine similarity between two 1D vectors."""
    norm_a = np.linalg.norm(a)
    norm_b = np.linalg.norm(b)
    if norm_a == 0 or norm_b == 0:
        return 0.0
    return float(np.dot(a, b) / (norm_a * norm_b))


def is_in_domain(
    query_embedding: list[float] | np.ndarray,
    threshold: float,
) -> bool:
    """Return True if query embedding is close enough to any document centroid.

    threshold=0.0 disables the gate (always returns True).
    """
    if threshold <= 0.0:
        return True
    centroids = get_corpus_centroid()
    if centroids is None:
        # Empty corpus → no domain to gate against; pass everything.
        return True
    q = np.array(query_embedding, dtype=np.float32)
    sim = max(cosine_similarity(q, c) for c in np.atleast_2d(centroids))
    logger.debug("domain gate", cosine_sim=round(sim, 4), threshold=round(threshold, 4))
    return sim >= threshold


def invalidate_corpus_centroid_cache() -> None:
    """Clear the cached centroid — call after corpus reindex."""
    get_corpus_centroid.cache_clear()
