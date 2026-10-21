"""Recover neighbouring norms explicitly opened inside one indexed child."""

# ANCHOR: child + positional anchor → source-local, verbatim opening matches.
# A number or inline reference alone never creates a new parent relation.
from __future__ import annotations

import re

from src.indexing.parents.norms import Norm


def tokens(text: str) -> list[str]:
    return re.findall(r"\w+", text.casefold().replace("ё", "е"))


def linked_norms(body: str, norms: list[Norm], anchor: Norm) -> tuple[Norm, ...]:
    position = next(i for i, n in enumerate(norms) if n.id == anchor.id)
    matched = []
    # Restrict lexical disambiguation to the positional neighbourhood. If it is
    # not enough, the child is retained rather than inventing a distant relation.
    for norm in norms[max(0, position - 2) : position + 3]:
        if norm.doc != anchor.doc or norm.kind not in ("item", "article"):
            continue
        prefix = r"Статья\s+" if norm.kind == "article" else ""
        marker = re.compile(rf"(?m)^\s*{prefix}{re.escape(norm.number)}\s*\\?\.\s*")
        expected = tokens(norm.text)[:10]
        if len(expected) < 5:
            continue
        for match in marker.finditer(body):
            if tokens(body[match.start() :])[: len(expected)] == expected:
                matched.append((match.start(), norm))
                break
    return tuple(n for _, n in sorted(matched, key=lambda x: x[0])) or (anchor,)
