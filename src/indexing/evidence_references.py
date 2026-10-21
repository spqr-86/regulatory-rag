"""Conservative closure of explicit local references in selected full legal norms."""

from __future__ import annotations

# ANCHOR: source/snapshot-bound selected norms → full referenced norms and an audit.
# Only explicit «пункт/статья N настоящ…» is supported. Resolve within the same
# numbered document/appendix, never pick the first duplicate or clip a target.
# Cycles terminate; missing/ambiguous/limited references make completeness false.
import copy
import hashlib
import re
from collections import deque
from typing import Literal

from pydantic import BaseModel, ConfigDict

from src.indexing.parent_context import ParentSidecar
from src.indexing.parent_evidence import DocumentTitle, _address, _decorate

REFERENCE_POLICY_VERSION = "explicit-local-references-v1"
_NUMBER = r"\d+(?:\(\d+\))?(?:\.\d+)*"
_REFERENCE = re.compile(
    rf"\b(?P<kind>пункт\w*|стать\w*)\s+"
    rf"(?P<numbers>{_NUMBER}(?:\s*(?:,|и|или|[-–—])\s*{_NUMBER})*)"
    r"\s+настоящ\w*\s+(?:Федерального\s+)?"
    r"(?P<document>правил\w*|поряд\w*|полож\w*|кодекс\w*|закон\w*|"
    r"стать\w*|приложени\w*|перечн\w*|инструкци\w*|постановлени\w*)",
    re.IGNORECASE,
)


class ReferenceEdge(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)
    source: str
    owner_parent_id: str
    reference: str
    target_parent_id: str | None = None
    status: Literal["resolved", "missing", "ambiguous", "limit", "unbound_owner"]


class ReferenceClosure(BaseModel):
    model_config = ConfigDict(extra="forbid")
    passages: list[dict]
    edges: tuple[ReferenceEdge, ...]
    added_parent_ids: tuple[str, ...]

    @property
    def complete(self) -> bool:
        return all(e.status == "resolved" for e in self.edges)


def _scopes(norms):
    """Separate appendices and restarts of top-level numbering, preserving order."""
    result, scope, last = {}, 0, None
    for pid, norm in sorted(
        norms.items(), key=lambda item: int(item[0].rsplit(":", 1)[1])
    ):
        if norm.kind == "appendix" or (
            norm.kind == "item" and norm.number == "1" and last not in (None, "1")
        ):
            scope += 1
            last = None
        result[pid] = scope
        if norm.kind == "item":
            last = norm.number
    return result


def _numbers(expression: str) -> list[str] | None:
    result = []
    for group in re.split(r"\s*(?:,|\bи\b|\bили\b)\s*", expression):
        span = re.split(r"\s*[-–—]\s*", group)
        if len(span) == 1:
            result.append(span[0])
        elif (
            len(span) == 2
            and all(n.isdecimal() for n in span)
            and 0 <= int(span[1]) - int(span[0]) <= 50
        ):
            result.extend(str(i) for i in range(int(span[0]), int(span[1]) + 1))
        else:
            return None
    return list(dict.fromkeys(result))


def _declares_container(norms, scopes, owner, document):
    """Duplicate numbers need evidence of which legal document is meant.

    Being physically inside an appendix does not turn «настоящих Правил» into
    «настоящего приложения». A literal opening definition can disambiguate the
    Rules from their approving resolution; otherwise retain an unresolved edge.
    """
    stem = re.match(
        r"правил|поряд|полож|кодекс|закон|перечн|инструкци|постановлени|приложени",
        document,
        re.IGNORECASE,
    )
    if not stem:
        return False
    container = scopes[owner]
    if stem.group().casefold() == "приложени":
        return any(
            n.kind == "appendix" and scopes[pid] == container
            for pid, n in norms.items()
        )
    opening = re.compile(
        rf"^\d+(?:\.\d+)*\.\s+Настоящ\w*\s+(?:Федеральн\w*\s+)?{re.escape(stem.group())}",
        re.IGNORECASE,
    )
    return any(
        scopes[pid] == container and opening.match(n.text) for pid, n in norms.items()
    )


def close_references(
    passages: list[dict],
    sidecar: ParentSidecar,
    *,
    titles: dict[str, DocumentTitle],
    max_norms: int = 256,
) -> ReferenceClosure:
    """Append exact referenced norms; an incomplete closure must block generation.

    This does not infer converse exceptions, resolve other acts or promise a
    complete citation grammar. Original unbound fragments remain untouched; if
    they contain a supported local reference, its unknown scope is explicit.
    """
    if sidecar.version != 3 or max_norms < len(passages) or max_norms <= 0:
        raise ValueError(
            "Reference closure requires v3 evidence and a sufficient limit"
        )
    for source, title in titles.items():
        if title.source_sha256 != sidecar.source_sha256.get(source):
            raise ValueError("Reference title differs from source hash")
    result = copy.deepcopy(passages)
    scopes = {source: _scopes(norms) for source, norms in sidecar.norms.items()}
    seen = set()
    queue = deque()
    for p in result:
        meta = p.get("metadata") or {}
        source, pid = meta.get("source", ""), meta.get("parent_id", "")
        norm = sidecar.norms.get(source, {}).get(pid)
        if norm is not None:
            if norm.text != p["text"] or not meta.get("parent_complete"):
                raise ValueError(
                    "Selected reference owner is not a complete bound norm"
                )
            seen.add((source, pid))
        else:
            # A retained boundary fragment may span several full norms. Its
            # immutable child hash can prove the common container, not a guessed
            # complete owner. Refuse a boundary that crosses containers.
            entry = sidecar.entries.get(source, {}).get(str(p.get("chunk_id")))
            if (
                entry
                and entry.rule
                and entry.rule.child_sha256
                == hashlib.sha256(p["text"].encode()).hexdigest()
            ):
                windows = (entry, *entry.related_parents)
                containers = {scopes[source].get(w.parent_id) for w in windows}
                if len(containers) == 1 and None not in containers:
                    pid = entry.parent_id
        queue.append((source, pid, p["text"]))
    edges, added, processed = [], [], set()
    while queue:
        source, owner, text = queue.popleft()
        if (source, owner, text) in processed:
            continue
        processed.add((source, owner, text))
        norms = sidecar.norms.get(source, {})
        for match in _REFERENCE.finditer(" ".join(text.split())):
            base = dict(source=source, owner_parent_id=owner, reference=match.group())
            if owner not in norms:
                edges.append(ReferenceEdge(**base, status="unbound_owner"))
                continue
            numbers = _numbers(match["numbers"])
            if numbers is None:
                edges.append(ReferenceEdge(**base, status="ambiguous"))
                continue
            kind = "item" if match["kind"].casefold().startswith("пункт") else "article"
            for number in numbers:
                if (
                    match["document"].casefold().startswith("стать")
                    and norms[owner].kind == "article"
                ):
                    targets = [owner]  # Its parts are already retained as a whole.
                else:
                    global_targets = [
                        pid
                        for pid, norm in norms.items()
                        if norm.kind == kind and norm.number == number
                    ]
                    targets = [
                        pid
                        for pid, norm in norms.items()
                        if norm.kind == kind
                        and norm.number == number
                        and scopes[source][pid] == scopes[source][owner]
                    ]
                    if (
                        len(targets) == 1
                        and len(global_targets) > 1
                        and not _declares_container(
                            norms, scopes[source], owner, match["document"]
                        )
                    ):
                        edges.append(ReferenceEdge(**base, status="ambiguous"))
                        continue
                if len(targets) != 1:
                    edges.append(
                        ReferenceEdge(
                            **base, status="missing" if not targets else "ambiguous"
                        )
                    )
                    continue
                pid = targets[0]
                edge = dict(**base, target_parent_id=pid)
                if (source, pid) not in seen:
                    if len(result) >= max_norms:
                        edges.append(ReferenceEdge(**edge, status="limit"))
                        continue
                    norm, title = norms[pid], titles.get(source)
                    heading = _address(norm.kind, norm.number, norm.text)
                    p = {
                        "chunk_id": pid,
                        "text": norm.text,
                        "metadata": {
                            "source": source,
                            "parent_id": pid,
                            "parent_complete": True,
                            "parent_read_status": "full_norm_reference",
                            "parent_section": heading,
                            "heading_path": f"{title.title if title else source} > {heading}",
                            "reference_policy_version": REFERENCE_POLICY_VERSION,
                            "added_by_reference": True,
                        },
                    }
                    if norm.kind == "article":
                        p["metadata"]["article"] = norm.number
                    elif norm.kind == "item":
                        p["metadata"]["clause"] = norm.number
                    result.append(
                        _decorate(
                            p,
                            title.title if title else source,
                            bool(title),
                            ["reference_dependency"],
                            max_chars=12000,
                        )
                    )
                    added.append(pid)
                    seen.add((source, pid))
                    queue.append((source, pid, norm.text))
                edges.append(ReferenceEdge(**edge, status="resolved"))
    return ReferenceClosure(
        passages=result, edges=tuple(edges), added_parent_ids=tuple(added)
    )
