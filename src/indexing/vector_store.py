from __future__ import annotations

# ANCHOR: default cached store for legacy callers; explicit bound loading for
# multiple collection/path/embedding spaces without process-global cache aliasing.
import datetime
import json
import os
from functools import lru_cache
from typing import Any, Iterable, List

from langchain_chroma import Chroma
from langchain_core.documents import Document

from config.settings import settings
from src.indexing.snapshot import read_snapshot_report, validate_stored_snapshot
from src.infra.llm_factory import get_embedding_model
from utils.logging import logger

try:
    import tiktoken
except Exception:
    tiktoken = None


def _token_len_openai(text: str) -> int:
    if not tiktoken:
        return max(1, len(text) // 4)
    enc = tiktoken.get_encoding("cl100k_base")
    return len(enc.encode(text))


def _sanitize_metadata(meta: dict[str, Any]) -> dict[str, Any]:
    """Convert complex values to Chroma-compatible scalars."""
    out: dict[str, Any] = {}
    for k, v in (meta or {}).items():
        if v is None or isinstance(v, (str, int, float, bool)):
            out[k] = v
        elif isinstance(v, (datetime.datetime, datetime.date)):
            out[k] = v.isoformat()
        elif isinstance(v, (list, tuple, dict, set)):
            try:
                out[k] = json.dumps(v, ensure_ascii=False, separators=(",", ":"))
            except Exception:
                out[k] = str(v)
        else:
            # everything else to string
            out[k] = str(v)
        # optionally: cap length of very large fields
        if isinstance(out[k], str) and len(out[k]) > 2000:
            out[k] = out[k][:2000] + "…"
    return out


def _batches_by_tokens(
    docs: List[Document],
    max_tokens_per_batch: int = 280_000,
    hard_batch_cap: int = 256,
    is_openai: bool = False,
) -> Iterable[List[Document]]:
    batch: List[Document] = []
    cur_tokens = 0
    for d in docs:
        t = _token_len_openai(d.page_content) if is_openai else len(d.page_content) // 4
        if t > max_tokens_per_batch and batch:
            yield batch
            batch, cur_tokens = [], 0
        if (cur_tokens + t > max_tokens_per_batch) or (len(batch) >= hard_batch_cap):
            yield batch
            batch, cur_tokens = [], 0
        batch.append(d)
        cur_tokens += t
    if batch:
        yield batch


def _create_chroma_instance(
    embeddings,
    *,
    path: str | None = None,
    collection_name: str | None = None,
) -> Chroma:
    """Create a Chroma instance with standard settings."""
    return Chroma(
        collection_name=collection_name or settings.CHROMA_COLLECTION_NAME,
        embedding_function=embeddings,
        persist_directory=path if path is not None else settings.CHROMA_DB_PATH,
    )


def create_vector_store(
    chunks: List[Document],
    *,
    path: str | None = None,
    collection_name: str | None = None,
) -> Chroma:
    logger.info(
        f"Creating new vector database (collection={collection_name or settings.CHROMA_COLLECTION_NAME})..."
    )
    target = path if path is not None else settings.CHROMA_DB_PATH
    os.makedirs(target, exist_ok=True)

    embeddings = get_embedding_model()
    is_openai = embeddings.__class__.__name__ in {
        "OpenAIEmbeddings",
        "AzureOpenAIEmbeddings",
    }

    vector_store = _create_chroma_instance(
        embeddings, path=target, collection_name=collection_name
    )

    total, done = len(chunks), 0
    for batch in _batches_by_tokens(
        chunks,
        max_tokens_per_batch=280_000,
        hard_batch_cap=128,
        is_openai=is_openai,
    ):
        texts = [d.page_content for d in batch]
        metas = [_sanitize_metadata(d.metadata or {}) for d in batch]
        vector_store.add_texts(texts=texts, metadatas=metas)
        done += len(batch)
        logger.info(f"Chroma add: progress {done}/{total}")

    logger.info(f"Vector DB saved: {target}")
    return vector_store


@lru_cache(maxsize=1)
def load_vector_store() -> Chroma:
    """Load existing Chroma collection (singleton — cached per process)."""
    return load_bound_vector_store(
        path=settings.CHROMA_DB_PATH,
        collection=settings.CHROMA_COLLECTION_NAME,
        embeddings=get_embedding_model(),
    )


def load_bound_vector_store(*, path: str, collection: str, embeddings) -> Chroma:
    """Load only the supplied existing store; lifetime belongs to its runtime."""
    if not path or not collection or embeddings is None:
        raise ValueError("path, collection and embeddings are required")
    if not os.path.isdir(path):
        raise FileNotFoundError(f"Chroma DB not found: {path}")
    report = read_snapshot_report(path, collection, embeddings)
    vs = Chroma(
        collection_name=collection,
        embedding_function=embeddings,
        persist_directory=path,
        create_collection_if_not_exists=False,
    )

    count = vs._collection.count()
    if report is not None:
        validate_stored_snapshot(vs, report)
    if count == 0:
        raise ValueError(
            f"Chroma DB is empty (0 documents): {path}. "
            "Run 'python index.py' to index documents."
        )
    logger.info(f"Chroma DB loaded: {count} documents")
    return vs


def load_optional_catalog_store(
    *,
    path: str | None = None,
    collection: str | None = None,
    embeddings=None,
) -> Chroma | None:
    """Load the optional catalogs collection from the active snapshot, if present.

    Returns None when the snapshot has no catalogs collection (e.g. older snapshots
    built before two-collection indexing). When snapshot-report.json declares a
    catalogs section, validation errors propagate strictly.
    """
    target = path or settings.CHROMA_DB_PATH
    coll = collection or settings.CHROMA_CATALOG_COLLECTION_NAME
    if not target or not os.path.isdir(target):
        return None
    report_path = os.path.join(target, "snapshot-report.json")
    if os.path.isfile(report_path):
        with open(report_path, encoding="utf-8") as fh:
            raw = json.load(fh)
        if not raw.get("catalogs"):
            return None
        emb = embeddings if embeddings is not None else get_embedding_model()
        return load_bound_vector_store(path=target, collection=coll, embeddings=emb)
    # Legacy store without snapshot-report.json: try loading if collection exists.
    try:
        emb = embeddings if embeddings is not None else get_embedding_model()
        return load_bound_vector_store(path=target, collection=coll, embeddings=emb)
    except Exception:
        return None
