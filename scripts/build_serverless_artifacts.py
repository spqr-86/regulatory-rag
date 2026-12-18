"""Offline builder for serverless fast-start artifacts inside a Chroma snapshot.

Generates three portable, pickle-free files inside ``--snapshot-dir``:
1. ``bm25_prebuilt.json.gz`` — pre-lemmatized BM25 index for ``documents``.
2. ``bm25_catalogs_prebuilt.json.gz`` — pre-lemmatized BM25 for ``catalogs`` (if present).
3. ``corpus_centroid.npy`` — per-document L2-normalized embedding centroids for domain gate.

Runs completely offline (no OpenAI/OpenRouter API keys required).
"""

# ANCHOR: offline Chroma snapshot → gzip-JSON BM25 artifacts + numpy doc centroids.
# Uses chromadb.PersistentClient directly so no embedding API keys are needed.

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import chromadb  # noqa: E402
import numpy as np  # noqa: E402

from config.settings import settings  # noqa: E402
from src.v7.domain_gate import (  # noqa: E402
    CORPUS_CENTROID_FILENAME,
    compute_doc_centroids,
)
from src.v7.nlp_core import (  # noqa: E402
    BM25_CATALOGS_PREBUILT_FILENAME,
    BM25_PREBUILT_FILENAME,
    save_prebuilt_bm25,
)


def _iter_collection_passages(collection, page_size: int = 1000) -> list[dict]:
    total = collection.count()
    passages: list[dict] = []
    offset = 0
    while offset < total:
        page = collection.get(
            include=["documents", "metadatas"], limit=page_size, offset=offset
        )
        docs = page.get("documents") or []
        metas = page.get("metadatas") or []
        if not docs:
            break
        for i, text in enumerate(docs):
            meta = metas[i] if i < len(metas) else None
            passages.append({"text": text, "metadata": meta or {}})
        offset += len(docs)
    return passages


def _collect_embeddings_and_metas(
    collection, page_size: int = 1000
) -> tuple[np.ndarray, list[dict]]:
    total = collection.count()
    all_embs: list[np.ndarray] = []
    all_metas: list[dict] = []
    offset = 0
    while offset < total:
        page = collection.get(
            include=["embeddings", "metadatas"], limit=page_size, offset=offset
        )
        embs = page.get("embeddings")
        metas = page.get("metadatas") or []
        if embs is None or len(embs) == 0:
            break
        all_embs.append(np.asarray(embs, dtype=np.float32))
        all_metas.extend(m or {} for m in metas)
        offset += len(embs)
    if not all_embs:
        return np.empty((0,), dtype=np.float32), []
    return np.concatenate(all_embs, axis=0), all_metas


def build_serverless_artifacts(
    snapshot_dir: str | Path,
    *,
    collection_name: str = "documents",
    catalog_collection_name: str = "catalogs",
) -> dict:
    """Build prebuilt BM25 and centroid files inside ``snapshot_dir``."""
    root = Path(snapshot_dir).resolve()
    if not root.is_dir():
        raise FileNotFoundError(f"Snapshot directory not found: {root}")

    t_total = time.perf_counter()
    client = chromadb.PersistentClient(path=str(root))
    existing_names = {c.name for c in client.list_collections()}
    if collection_name not in existing_names:
        raise ValueError(
            f"Collection {collection_name!r} not found in {root}; available: {sorted(existing_names)}"
        )

    summary: dict = {"snapshot_dir": str(root)}

    # 1. Main documents BM25
    t0 = time.perf_counter()
    docs_col = client.get_collection(collection_name)
    doc_passages = _iter_collection_passages(docs_col)
    bm25_info = save_prebuilt_bm25(
        doc_passages,
        root / BM25_PREBUILT_FILENAME,
        collection=collection_name,
    )
    bm25_info["elapsed_s"] = round(time.perf_counter() - t0, 2)
    summary["bm25_documents"] = bm25_info

    # 2. Optional catalogs BM25
    if catalog_collection_name in existing_names:
        t0 = time.perf_counter()
        cat_col = client.get_collection(catalog_collection_name)
        cat_passages = _iter_collection_passages(cat_col)
        cat_info = save_prebuilt_bm25(
            cat_passages,
            root / BM25_CATALOGS_PREBUILT_FILENAME,
            collection=catalog_collection_name,
        )
        cat_info["elapsed_s"] = round(time.perf_counter() - t0, 2)
        summary["bm25_catalogs"] = cat_info

    # 3. Domain gate per-document centroids
    t0 = time.perf_counter()
    embeddings, metadatas = _collect_embeddings_and_metas(docs_col)
    centroids = compute_doc_centroids(embeddings, metadatas)
    if centroids is None:
        raise ValueError(f"Collection {collection_name!r} has no embeddings")
    centroid_path = root / CORPUS_CENTROID_FILENAME
    np.save(centroid_path, centroids)
    summary["corpus_centroid"] = {
        "path": str(centroid_path),
        "shape": list(centroids.shape),
        "bytes": centroid_path.stat().st_size,
        "elapsed_s": round(time.perf_counter() - t0, 2),
    }
    summary["total_elapsed_s"] = round(time.perf_counter() - t_total, 2)
    return summary


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Prebuild serverless fast-start BM25 and centroid artifacts in a Chroma snapshot."
    )
    parser.add_argument(
        "--snapshot-dir",
        default=settings.CHROMA_DB_PATH,
        help="Path to Chroma snapshot directory (default: settings.CHROMA_DB_PATH).",
    )
    parser.add_argument(
        "--collection",
        default=settings.CHROMA_COLLECTION_NAME,
        help="Main documents collection name (default: documents).",
    )
    parser.add_argument(
        "--catalog-collection",
        default=settings.CHROMA_CATALOG_COLLECTION_NAME,
        help="Optional catalogs collection name (default: catalogs).",
    )
    args = parser.parse_args()
    result = build_serverless_artifacts(
        args.snapshot_dir,
        collection_name=args.collection,
        catalog_collection_name=args.catalog_collection,
    )
    print(f"Snapshot: {result['snapshot_dir']}")
    docs = result["bm25_documents"]
    print(
        f"  documents BM25: {docs['doc_count']} chunks, "
        f"{docs['bytes'] / (1024 * 1024):.2f} MB ({docs['elapsed_s']}s)"
    )
    if "bm25_catalogs" in result:
        cat = result["bm25_catalogs"]
        print(
            f"  catalogs  BM25: {cat['doc_count']} chunks, "
            f"{cat['bytes'] / (1024 * 1024):.2f} MB ({cat['elapsed_s']}s)"
        )
    cent = result["corpus_centroid"]
    print(
        f"  centroids: shape={cent['shape']}, "
        f"{cent['bytes'] / 1024:.1f} KB ({cent['elapsed_s']}s)"
    )
    print(f"Done in {result['total_elapsed_s']}s.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
