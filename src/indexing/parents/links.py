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


def referencing_follower(norm: Norm, norms: list[Norm]) -> Norm | None:
    """Next item that cites «пункт N настоящ…» of this item.

    In by-laws such an item usually qualifies its predecessor (G005: п.17 exempts
    a case of п.16). A citation of another act lacks «настоящ…» and is ignored.
    Articles are excluded: in codes the next article cites its predecessor in
    passing, and adding a long article mostly costs context (offline 2026-10-21).
    """
    position = next(i for i, n in enumerate(norms) if n.id == norm.id)
    if position + 1 >= len(norms) or norm.kind != "item":
        return None
    follower = norms[position + 1]
    if follower.doc != norm.doc or follower.kind != norm.kind:
        return None
    number = r"\d+(?:\.\d+)*"
    reference = re.compile(
        rf"(?i)\bпункт\w*\s+(?:{number}\s*(?:,|и|или|-|–|—)\s*)*"
        rf"{re.escape(norm.number)}(?![\d.])\s+настоящ"
    )
    return follower if reference.search(follower.text) else None
