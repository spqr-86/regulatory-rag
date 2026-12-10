"""Build and validate an isolated corpus snapshot; activation is a separate step."""

# ANCHOR: source files -> strict parsing -> isolated Chroma -> verified snapshot.
# CHROMA_DB_PATH identifies the active store; it is never deleted or overwritten.
# Successful main() returns a candidate path with snapshot-report.json.
# Every source also gets an offline structural coverage/readiness report.
import hashlib
import json
import os
import sys
import tempfile
from collections import Counter
from pathlib import Path

from dotenv import load_dotenv
from langchain_core.documents import Document

from config.settings import settings
from scripts.build_parent_sidecar import build_sidecar, save_sidecar
from src.backends.vector_store import get_vector_store_backend
from src.indexing.evidence_structure import (
    build_document_structure,
    write_structure_bundle,
)
from src.indexing.file_handler import (
    DocumentProcessor,
    ProcessingError,
    pipeline_fingerprint,
)
from src.indexing.manifest import ManifestError, apply_manifest, load_manifest
from src.indexing.snapshot import counter_digest
from src.indexing.vector_store import _sanitize_metadata
from src.v7.catalog_router import load_catalog_specs
from utils.logging import logger

load_dotenv()


def _collect_paths(root_dir: str, allowed_exts: list[str]) -> list[str]:
    paths = []
    for dirpath, _, filenames in os.walk(root_dir):
        for name in filenames:
            if os.path.splitext(name)[1].lower() in allowed_exts:
                paths.append(os.path.join(dirpath, name))
    return sorted(paths)


class IndexingError(RuntimeError):
    """Snapshot build rejected; the active index remains untouched."""


def _record_digest(text: str, metadata: dict) -> str:
    record = json.dumps([text, metadata], sort_keys=True, ensure_ascii=False)
    return hashlib.sha256(record.encode()).hexdigest()


def _source_hash(path: str) -> str:
    with open(path, "rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def main() -> Path:
    logger.info("Starting isolated snapshot build...")
    if not settings.EMBEDDING_MODEL_NAME.strip():
        raise IndexingError(
            "An explicit embedding model is required for reproducible snapshots"
        )
    file_paths = _collect_paths(settings.SOURCE_DOCS_PATH, settings.ALLOWED_TYPES)
    manifest = (
        load_manifest(settings.CORPUS_MANIFEST_PATH)
        if settings.CORPUS_MANIFEST_PATH
        else None
    )
    names = [Path(p).name for p in file_paths]
    if len(names) != len(set(names)):
        raise IndexingError("Duplicate source basenames; provenance would be ambiguous")
    if manifest is not None:
        required = set(manifest.documents) - set(manifest.object_profiles.values())
        missing = required - set(names)
        if missing:
            raise IndexingError(f"Missing required documents: {sorted(missing)}")
        file_paths = [p for p in file_paths if Path(p).name in required]
    else:
        required = set(names)
    if not file_paths:
        raise IndexingError(
            f"No suitable required files found in {settings.SOURCE_DOCS_PATH}"
        )

    hashes = {Path(p).name: _source_hash(p) for p in file_paths}
    catalog_specs = load_catalog_specs(settings.CATALOG_DOCS_CONFIG_PATH or None)
    spec_by_name = {spec.file: spec for spec in catalog_specs}
    core_paths = [p for p in file_paths if Path(p).name not in spec_by_name]
    catalog_paths = [p for p in file_paths if Path(p).name in spec_by_name]

    processor = DocumentProcessor()
    try:
        chunks = processor.process(core_paths, strict=True) if core_paths else []
        catalog_chunks = (
            processor.process(catalog_paths, strict=True) if catalog_paths else []
        )
    except ProcessingError as e:
        raise IndexingError(str(e)) from e

    for ch in catalog_chunks:
        ch.metadata["corpus_role"] = "catalog"

    for p in catalog_paths:
        name = Path(p).name
        spec = spec_by_name[name]
        chunks.append(
            Document(
                page_content=spec.summary,
                metadata={
                    "source": name,
                    "title": spec.title,
                    "corpus_role": "catalog_summary",
                    "type": "catalog_summary",
                    "chunk_id": 0,
                },
            )
        )

    if manifest is not None:
        chunks = apply_manifest(chunks, manifest)
        if catalog_chunks:
            catalog_chunks = apply_manifest(catalog_chunks, manifest)

    produced_core = Counter(ch.metadata.get("source") for ch in chunks)
    produced_catalog = Counter(ch.metadata.get("source") for ch in catalog_chunks)
    required_core = {Path(p).name for p in core_paths}
    required_catalog = {Path(p).name for p in catalog_paths}
    if not chunks or not required_core.issubset(produced_core):
        raise IndexingError(
            f"Incomplete corpus; missing={sorted(required_core - set(produced_core))}"
        )
    if required_catalog and not required_catalog.issubset(produced_catalog):
        raise IndexingError(
            f"Incomplete catalog corpus; missing={sorted(required_catalog - set(produced_catalog))}"
        )
    for p in file_paths:
        if _source_hash(p) != hashes[Path(p).name]:
            raise IndexingError(f"Source changed during parsing: {p}")

    # Warn if any non-catalog document dominates the core collection (corpus skew).
    core_non_summary = Counter(
        ch.metadata.get("source")
        for ch in chunks
        if ch.metadata.get("corpus_role") != "catalog_summary"
    )
    total_core = sum(core_non_summary.values())
    corpus_skew_warnings: list[dict] = []
    if total_core > 0:
        for src, cnt in sorted(core_non_summary.items()):
            share = cnt / total_core
            if cnt >= 3000 and share > 0.30:
                warning = {
                    "source": src,
                    "chunk_count": cnt,
                    "share": round(share, 4),
                }
                corpus_skew_warnings.append(warning)
                logger.warning(
                    f"Corpus skew warning: {src} accounts for {cnt}/{total_core} "
                    f"({share:.1%}) of core chunks; consider moving to config/catalog_docs.yaml"
                )

    # Do this before embedding calls. Unknown legal/table structure is recorded as
    # needs_review; original indexed chunks are still retained without alteration.
    # Tabular catalogs skip structural/parent parsing (they live in the catalogs collection).
    structures = [build_document_structure(Path(p)) for p in core_paths]
    if any(d.source_sha256 != hashes[d.source] for d in structures):
        raise IndexingError("Source changed during evidence preparation")

    # Never mutate process-global settings or move directories with open Chroma clients.
    active = Path(settings.CHROMA_DB_PATH).absolute()
    snapshots = (
        active.parent
        if active.parent.name.endswith(".snapshots")
        else active.parent / (active.name + ".snapshots")
    )
    snapshots.mkdir(parents=True, exist_ok=True)
    target = Path(tempfile.mkdtemp(prefix="build-", dir=snapshots))
    (target / "snapshot-build.json").write_text(
        '{"status":"building","schema_version":2}', encoding="utf-8"
    )
    backend = get_vector_store_backend(load_existing=False)
    backend.create(chunks, path=str(target))
    expected = Counter(
        _record_digest(ch.page_content, _sanitize_metadata(ch.metadata))
        for ch in chunks
    )
    stored = Counter(
        _record_digest(row["text"], row["metadata"])
        for row in backend.iter_all_documents()
    )
    if backend.count() != len(chunks) or stored != expected:
        raise IndexingError(f"Stored snapshot differs from parsed corpus: {target}")

    catalogs_report = None
    if catalog_chunks:
        catalog_backend = get_vector_store_backend(load_existing=False)
        catalog_backend.create(
            catalog_chunks,
            path=str(target),
            collection_name=settings.CHROMA_CATALOG_COLLECTION_NAME,
        )
        expected_cat = Counter(
            _record_digest(ch.page_content, _sanitize_metadata(ch.metadata))
            for ch in catalog_chunks
        )
        stored_cat = Counter(
            _record_digest(row["text"], row["metadata"])
            for row in catalog_backend.iter_all_documents()
        )
        if catalog_backend.count() != len(catalog_chunks) or stored_cat != expected_cat:
            raise IndexingError(
                f"Stored catalog snapshot differs from parsed corpus: {target}"
            )
        catalogs_report = {
            "collection": settings.CHROMA_CATALOG_COLLECTION_NAME,
            "chunk_count": len(catalog_chunks),
            "content_digest": counter_digest(expected_cat),
            "documents": [
                {
                    "source": name,
                    "sha256": hashes[name],
                    "chunk_count": produced_catalog[name],
                }
                for name in sorted(required_catalog)
            ],
        }

    # Build parents from the same prepared units; do not re-read or re-parse source
    # files under a second parser policy. Non-SQLite stores retain originals.
    parent_summary = {"status": "unavailable_backend"}
    digest = None
    if (target / "chroma.sqlite3").is_file():
        sidecar = build_sidecar(
            target, Path(settings.SOURCE_DOCS_PATH), structures=structures
        )
        parent_path = target / "parent_context.json"
        save_sidecar(sidecar, parent_path)
        digest = sidecar.snapshot_sha256
        parent_summary = {
            "status": "ready",
            "file": parent_path.name,
            "sha256": _source_hash(str(parent_path)),
            "snapshot_sha256": digest,
            "entries": sum(len(e) for e in sidecar.entries.values()),
        }
    structure_summary = write_structure_bundle(
        structures, target, snapshot_sha256=digest
    )
    for p in file_paths:
        if _source_hash(p) != hashes[Path(p).name]:
            raise IndexingError(f"Source changed during snapshot build: {p}")

    # The readiness report appears ONLY after content and provenance validation.
    report = {
        "schema_version": 2,
        "status": "validated",
        "active_path": str(active),
        "snapshot_path": str(target),
        "collection": settings.CHROMA_COLLECTION_NAME,
        "snapshot_id": manifest.snapshot_id if manifest else None,
        "chunk_count": len(chunks),
        "content_digest": counter_digest(expected),
        "pipeline": pipeline_fingerprint(),
        "evidence_structure": structure_summary,
        "parent_context": parent_summary,
        "embedding": {
            "provider": settings.EMBEDDING_PROVIDER,
            "model": settings.EMBEDDING_MODEL_NAME,
        },
        "documents": [
            {"source": name, "sha256": hashes[name], "chunk_count": produced_core[name]}
            for name in sorted(required_core | required_catalog)
        ],
    }
    if catalogs_report is not None:
        report["catalogs"] = catalogs_report
    if corpus_skew_warnings:
        report["corpus_skew_warnings"] = corpus_skew_warnings
    pending_report = target / ".snapshot-report.tmp"
    pending_report.write_text(
        json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    pending_report.replace(target / "snapshot-report.json")
    logger.info(
        f"Snapshot validated: {target}. Active index unchanged. Activate via the target consumer's path/collection settings (docs/getting-started.md)."
    )
    return target


if __name__ == "__main__":
    try:
        main()
    except (IndexingError, ManifestError) as e:
        logger.error(str(e))
        sys.exit(1)
