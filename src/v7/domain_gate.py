"""Domain gate: per-document centroid cosine similarity filter."""

# ANCHOR: embeddings per source -> L2-normalized doc centroids; query passes if max sim >= threshold.

from __future__ import annotations

from collections import defaultdict
from functools import lru_cache

import numpy as np

from src.indexing.vector_store import load_vector_store
from utils.logging import logger


def _l2_normalize(vec: np.ndarray) -> np.ndarray:
    norm = np.linalg.norm(vec)
    return vec / norm if norm > 0 else vec


@lru_cache(maxsize=1)
def get_corpus_centroid() -> np.ndarray | None:
    """Compute L2-normalized centroid(s) grouped by source document. Cached per process.

    Returns a 2D array of shape (num_docs, dim) when multiple sources exist,
    a 1D array (dim,) for a single source, or None for an empty corpus
    (sentinel that disables the gate so is_in_domain passes everything).
    """
    vs = load_vector_store()
    result = vs._collection.get(include=["embeddings", "metadatas"])
    embeddings = np.array(result["embeddings"], dtype=np.float32)
    if embeddings.size == 0:
        logger.warning("Domain gate: corpus has no embeddings — gate disabled.")
        return None

    metadatas = result.get("metadatas") or []
    grouped: dict[str, list[np.ndarray]] = defaultdict(list)
    for idx, emb in enumerate(embeddings):
        meta = metadatas[idx] if idx < len(metadatas) else None
        source = (meta or {}).get("source") or "__default__"
        grouped[source].append(emb)

    doc_centroids = [_l2_normalize(np.mean(vecs, axis=0)) for vecs in grouped.values()]
    centroids = (
        doc_centroids[0] if len(doc_centroids) == 1 else np.stack(doc_centroids, axis=0)
    )
    logger.info(
        f"Domain gate: {len(doc_centroids)} doc centroids computed from"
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
