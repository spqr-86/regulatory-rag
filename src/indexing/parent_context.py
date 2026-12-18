"""Snapshot-bound parent windows, loaded only for opt-in context packing."""

from __future__ import annotations

# ANCHOR: snapshot sidecar + child passages → source-local dedup of equal windows.
# Different windows of one norm retain their text and separate child provenance.
# Invalid/missing sidecars preserve children. Cache identity includes file revisions.
# Alignment is offline; request handling never reads source documents or calls models.
import copy
import hashlib
import json
import logging
import re
import sqlite3
import threading
from contextlib import closing
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator

from src.indexing.parent_rule import ParentRuleFeatures, metadata_hash, rule_decision
from src.indexing.parents.norms import Norm, words

logger = logging.getLogger(__name__)
SIDECAR_NAME = "parent_context.json"


class ParentWindow(BaseModel):
    model_config = ConfigDict(frozen=True, strict=True, extra="forbid")
    parent_id: str = Field(min_length=1)
    text: str = Field(min_length=1, max_length=3000)
    # Old v2 sidecars lack this bit: their precomputed window loss is unknown.
    truncated: bool = False


class ParentEntry(ParentWindow):
    snapshot_sha256: str
    # Optional evidence: legacy v2 files still load; rule mode keeps their children.
    rule: ParentRuleFeatures | None = None
    related_parents: list[ParentWindow] = Field(default_factory=list)


class StoredNorm(BaseModel):
    model_config = ConfigDict(frozen=True, strict=True, extra="forbid")
    kind: Literal["article", "item", "appendix", "preamble"]
    number: str
    text: str = Field(min_length=1)


class ParentSidecar(BaseModel):
    model_config = ConfigDict(frozen=True, strict=True, extra="forbid")
    version: int
    snapshot_sha256: str
    entries: dict[str, dict[str, ParentEntry]]
    norms: dict[str, dict[str, StoredNorm]] = Field(default_factory=dict)
    source_sha256: dict[str, str] = Field(default_factory=dict)
    # Optional preparation findings; old frozen sidecars retain their old policy.
    norm_structure_issues: dict[str, dict[str, list[str]]] = Field(default_factory=dict)

    @model_validator(mode="after")
    def bind_full_norms(self):
        for source, findings in self.norm_structure_issues.items():
            if any(pid not in self.norms.get(source, {}) for pid in findings):
                raise ValueError("Structure finding has no source-local norm")
        if self.version == 3:
            for source, entries in self.entries.items():
                for entry in entries.values():
                    if entry.snapshot_sha256 != self.snapshot_sha256:
                        raise ValueError("entry snapshot hash mismatch")
                    for window in (entry, *entry.related_parents):
                        norm = self.norms.get(source, {}).get(window.parent_id)
                        if norm is None:
                            raise ValueError(
                                "Parent reference has no source-local full norm"
                            )
                        if window.text not in norm.text:
                            raise ValueError(
                                "Parent window is not part of its stored norm"
                            )
                        prefix = source + "::"
                        address = window.parent_id.removeprefix(prefix)
                        kind, _, rest = address.partition(":")
                        number = rest.partition(":")[0]
                        if (
                            not window.parent_id.startswith(prefix)
                            or kind != norm.kind
                            or number != norm.number
                            or not window.parent_id.startswith(source + "::")
                        ):
                            raise ValueError(
                                "Parent address does not match stored norm"
                            )
        return self


@dataclass(frozen=True)
class ParentText:
    source: str
    parent_id: str
    kind: str
    number: str
    text: str
    complete: bool
    reason: str


def read_parent_texts(
    sidecar: ParentSidecar, source: str, chunk_id: str, *, max_chars: int = 12000
) -> tuple[ParentText, ...]:
    """Read complete linked norms when bounded; never call a clipped window complete."""
    if max_chars <= 0:
        raise ValueError("max_chars must be positive")
    entry = sidecar.entries.get(source, {}).get(str(chunk_id))
    if entry is None:
        return ()
    reads = []
    seen = set()
    for window in (entry, *entry.related_parents):
        if window.parent_id in seen:
            continue
        seen.add(window.parent_id)
        norm = (
            sidecar.norms.get(source, {}).get(window.parent_id)
            if sidecar.version == 3
            else None
        )
        complete = norm is not None and len(norm.text) <= max_chars
        address = window.parent_id.removeprefix(source + "::")
        kind, _, rest = address.partition(":")
        reads.append(
            ParentText(
                source,
                window.parent_id,
                norm.kind if norm else kind,
                norm.number if norm else rest.partition(":")[0],
                norm.text if complete else window.text[:max_chars],
                complete,
                (
                    "full_norm"
                    if complete
                    else "full_norm_exceeds_limit" if norm else "legacy_window_only"
                ),
            )
        )
    return tuple(reads)


def parent_text_passage(passage: dict, read: ParentText) -> dict:
    """Bind a parent read to child provenance without inheriting a stale legal address."""
    result = copy.deepcopy(passage)
    meta = result.setdefault("metadata", {})
    cid = result.get("chunk_id", meta.get("chunk_id"))
    for key in ("article", "part", "part_end", "clause", "point"):
        meta.pop(key, None)
    meta.update(
        source=read.source,
        parent_id=read.parent_id,
        child_chunk_id=cid,
        child_chunk_ids=[cid],
        child_score=passage.get("score"),
        parent_complete=read.complete,
        parent_read_status=read.reason,
    )
    if read.kind == "article":
        meta["article"] = read.number
    elif read.kind == "item" and re.match(
        rf"\s*{re.escape(read.number)}\s*\\?\.", read.text
    ):
        meta["clause"] = read.number
    result["text"] = read.text
    return result


def active_snapshot() -> Path:
    from config.settings import settings

    return Path(settings.CHROMA_DB_PATH).resolve()


def _sqlite_change_counter(db: Path) -> bytes:
    """Read SQLite's 4-byte file change counter (header bytes 24..28) in O(1)."""
    try:
        with db.open("rb") as fh:
            header = fh.read(28)
        return header[24:28] if len(header) >= 28 else b""
    except OSError:
        return b""


@lru_cache(maxsize=16)
def _snapshot_hash_cached(
    db_path: str, db_rev: tuple, change_counter: bytes, wal_rev: tuple
) -> str:
    """Compute logical chunk digest once per SQLite file revision."""
    del db_rev, change_counter, wal_rev  # part of the LRU cache key
    with closing(sqlite3.connect(f"{Path(db_path).as_uri()}?mode=ro", uri=True)) as con:
        rows = con.execute(
            "select max(case when key='source' then string_value end), "
            "max(case when key='chunk_id' then coalesce(string_value,cast(int_value as text)) end), "
            "max(case when key='chroma:document' then string_value end) "
            "from embedding_metadata group by id"
        ).fetchall()
    records = sorted(json.dumps(row, ensure_ascii=False) for row in rows)
    return hashlib.sha256(
        json.dumps([len(records), records], ensure_ascii=False).encode("utf-8")
    ).hexdigest()


_snapshot_hash_lock = threading.Lock()


def snapshot_hash(snapshot: Path) -> str:
    """Hash logical chunks, including text; ignore SQLite layout and bookkeeping.

    Cached by (chroma.sqlite3 path, stat revision, SQLite change counter, WAL
    revision) and serialized by a lock to prevent thundering-herd rescans on
    concurrent cold cache misses.
    """
    db = (snapshot / "chroma.sqlite3").resolve()
    db_rev = _revision(db)
    if not db_rev:
        # Preserve original sqlite3.OperationalError when the file is missing.
        with closing(sqlite3.connect(f"{db.as_uri()}?mode=ro", uri=True)):
            pass
    change_counter = _sqlite_change_counter(db)
    wal_rev = _revision(snapshot / "chroma.sqlite3-wal")
    with _snapshot_hash_lock:
        return _snapshot_hash_cached(str(db), db_rev, change_counter, wal_rev)


def snapshot_hash_cache_clear() -> None:
    """Clear the cached SQLite snapshot hash (for tests or forced reload)."""
    _snapshot_hash_cached.cache_clear()


def _revision(path: Path) -> tuple:
    try:
        stat = path.stat()
        return stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns
    except OSError:
        return ()


def _identity(sidecar_path: str = "") -> tuple:
    snapshot = active_snapshot()
    try:
        digest = snapshot_hash(snapshot)
    except (OSError, sqlite3.Error) as exc:
        digest = f"unavailable: {exc}"
    if sidecar_path:
        external = Path(sidecar_path).resolve()
        return str(snapshot), digest, _revision(external), str(external)
    return str(snapshot), digest, _revision(snapshot / SIDECAR_NAME)


@dataclass(frozen=True)
class SidecarLoad:
    sidecar: ParentSidecar | None
    reason: str | None = None


@dataclass
class ParentStats:
    # Replacement counts precede pack limits; slots_lost is set after packing.
    # truncated counts emitted distinct windows, once per source/parent/text, including
    # known build-time clipping. Legacy sidecars expose only runtime clipping.
    replaced: int = 0
    children: int = 0
    deduplicated: int = 0
    truncated: int = 0
    slots_lost: int = 0
    unavailable_reason: str | None = None


@lru_cache(maxsize=8)
def _load_sidecar(identity: tuple) -> SidecarLoad:
    snapshot = Path(identity[0])
    try:
        sidecar = ParentSidecar.model_validate_json(
            (
                Path(identity[3]) if len(identity) > 3 else snapshot / SIDECAR_NAME
            ).read_bytes()
        )
        if sidecar.version not in (2, 3):
            raise ValueError(
                f"sidecar version {sidecar.version}: пересобрать sidecar (requires version 2 or 3)"
            )
        if identity[1].startswith("unavailable:"):
            raise ValueError(f"collection {identity[1]}")
        if sidecar.snapshot_sha256 != identity[1]:
            raise ValueError("collection fingerprint mismatch: пересобрать sidecar")
        if any(
            entry.snapshot_sha256 != sidecar.snapshot_sha256
            for entries in sidecar.entries.values()
            for entry in entries.values()
        ):
            raise ValueError("entry snapshot hash mismatch: пересобрать sidecar")
        return SidecarLoad(sidecar)
    except (OSError, ValueError, ValidationError) as exc:
        reason = str(exc)
        logger.warning(
            "parent context sidecar unavailable for %s: %s", snapshot, reason
        )
        return SidecarLoad(None, reason)


def parent_cache_version(
    max_chars: int, *, mode: Literal["all", "rule"] = "all", sidecar_path: str = ""
) -> str:
    policy = (
        "parent-context-v4-linked-norms" if mode == "all" else "parent-context-rule-v4"
    )
    return repr((policy, max_chars, _identity(sidecar_path)))


def replace_parents(
    passages: list[dict],
    max_chars: int = 3000,
    *,
    stats: ParentStats | None = None,
    mode: Literal["all", "rule"] = "all",
    sidecar_path: str = "",
) -> list[dict]:
    """Replace known children; optionally report stage counts without mutating input."""
    stats = stats if stats is not None else ParentStats()
    if mode not in ("all", "rule"):
        raise ValueError(f"Unknown parent mode: {mode}")
    loaded = _load_sidecar(_identity(sidecar_path))
    sidecar = loaded.sidecar
    if sidecar is None:
        stats.children += len(passages)
        stats.unavailable_reason = loaded.reason
        return passages
    return replace_from_sidecar(passages, sidecar, max_chars, stats=stats, mode=mode)


def replace_from_sidecar(
    passages: list[dict],
    sidecar: ParentSidecar,
    max_chars: int = 3000,
    *,
    stats: ParentStats | None = None,
    mode: Literal["all", "rule"] = "all",
) -> list[dict]:
    """Pure replacement stage; caller must bind the sidecar to its input snapshot.

    Runtime always enters through replace_parents (fingerprint validation). Offline
    analysis can validate once for a whole batch without importing runtime settings.
    """
    if mode not in ("all", "rule"):
        raise ValueError(f"Unknown parent mode: {mode}")
    stats = stats if stats is not None else ParentStats()
    multi_hit_parents: set[tuple[str, str]] = set()
    if mode == "rule":
        cids_by_parent: dict[tuple[str, str], set[str]] = {}
        for passage in passages:
            meta = passage.get("metadata") or {}
            source = meta.get("source") or passage.get("doc_id", "")
            cid = passage.get("chunk_id", meta.get("chunk_id"))
            entry = sidecar.entries.get(source, {}).get(str(cid))
            if entry is None or entry.truncated or not entry.parent_id:
                continue
            decision = rule_decision(
                entry.rule, meta, passage.get("text", ""), len(entry.text), max_chars
            )
            if decision.replace or decision.reason == "no_fragment_evidence":
                cids_by_parent.setdefault((source, entry.parent_id), set()).add(
                    str(cid)
                )
        multi_hit_parents = {
            key for key, cids in cids_by_parent.items() if len(cids) >= 2
        }

    result, seen = [], {}
    for passage in passages:
        meta = passage.get("metadata") or {}
        source = meta.get("source") or passage.get("doc_id", "")
        cid = passage.get("chunk_id", meta.get("chunk_id"))
        entry = sidecar.entries.get(source, {}).get(str(cid))
        if entry is None:
            stats.children += 1
            result.append(passage)
            continue
        if mode == "rule":
            decision = rule_decision(
                entry.rule, meta, passage.get("text", ""), len(entry.text), max_chars
            )
            multi_hit = (
                decision.reason == "no_fragment_evidence"
                and not entry.truncated
                and (source, entry.parent_id) in multi_hit_parents
            )
            if not (decision.replace or multi_hit):
                stats.children += 1
                result.append(passage)
                continue
        if sidecar.version == 3:
            # A cross-boundary or uncertain child must not disappear merely
            # because one neighbouring parent had a strong lexical overlap.
            if (
                entry.rule is None
                or not entry.rule.preserves_child
                or entry.rule.child_sha256
                != hashlib.sha256(passage.get("text", "").encode()).hexdigest()
                or entry.rule.metadata_sha256 != metadata_hash(meta)
            ):
                stats.children += 1
                result.append(passage)
            windows = (entry, *entry.related_parents)
        else:
            windows = (entry,)
        for window in windows:
            _emit_window(
                passage,
                window,
                source,
                cid,
                meta,
                max_chars,
                sidecar.version,
                result,
                seen,
                stats,
            )
    return result


def _emit_window(
    passage, entry, source, cid, meta, max_chars, version, result, seen, stats
):
    cap = min(max_chars, 3000)
    text = entry.text[:cap]
    # One norm may have several child-centered windows. Only equal emitted
    # text is redundant; parent_id alone discards evidence from later windows.
    key = (source, entry.parent_id, text)
    if key in seen:
        stats.deduplicated += 1
        children = seen[key]["metadata"]["child_chunk_ids"]
        if cid not in children:
            children.append(cid)
        return
    stats.replaced += 1
    parent = copy.deepcopy(passage)
    stats.truncated += int(entry.truncated or len(entry.text) > cap)
    parent["text"] = text
    parent["metadata"] = {
        **meta,
        "child_chunk_id": cid,
        "child_chunk_ids": [cid],
        "parent_id": entry.parent_id,
        "child_score": passage.get("score"),
    }
    if version == 3:
        # A parent can contain other parts than the indexed child. Never
        # carry an inherited part/point number into a wider context header.
        for name in ("article", "part", "part_end", "clause", "point"):
            parent["metadata"].pop(name, None)
        address = entry.parent_id.removeprefix(source + "::")
        kind, _, rest = address.partition(":")
        if kind == "article":
            parent["metadata"]["article"] = rest.partition(":")[0]
        parent["metadata"]["parent_complete"] = not (
            entry.truncated or len(entry.text) > cap
        )
    # Only a window that opens with its number: a window from inside a huge item
    # (a swallowed table) would carry a wrong address, worse than none.
    clause = _item_number(entry.parent_id)
    if clause and re.match(rf"\s*{re.escape(clause)}\s*\\?\.", text):
        parent["metadata"]["clause"] = clause
    seen[key] = parent
    result.append(parent)


def _item_number(parent_id: str) -> str | None:
    """«2464.md::item:13:18» → «13»: the clause number parsed from the source text."""
    _, _, unit = parent_id.rpartition("::")
    kind, _, rest = unit.partition(":")
    number = rest.partition(":")[0]
    return number if kind == "item" and number else None


def parent_window(norm: Norm, body: str, cap: int = 3000) -> str:
    """Step4 window policy: strongest paragraph, then alternate left/right growth."""
    if len(norm.text) <= cap:
        return norm.text
    target = words(body)
    scores = [len(words(p) & target) for p in norm.paragraphs]
    first = max(range(len(scores)), key=scores.__getitem__)
    lo, hi = first, first + 1
    size = len(norm.paragraphs[first])
    if size > cap:
        # One paragraph can exceed the cap: retain the strongest bounded fragment.
        paragraph = norm.paragraphs[first]
        pieces = [paragraph[i : i + cap] for i in range(0, len(paragraph), cap)]
        return max(pieces, key=lambda text: len(words(text) & target))
    while True:
        grew = False
        if lo > 0 and size + len(norm.paragraphs[lo - 1]) + 1 <= cap:
            lo -= 1
            size += len(norm.paragraphs[lo]) + 1
            grew = True
        if hi < len(norm.paragraphs) and size + len(norm.paragraphs[hi]) + 1 <= cap:
            size += len(norm.paragraphs[hi]) + 1
            hi += 1
            grew = True
        if not grew:
            return "\n".join(norm.paragraphs[lo:hi])
