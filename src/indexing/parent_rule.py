"""Conservative fragment evidence computed offline from source structure."""

from __future__ import annotations

# ANCHOR: child metadata/text + aligned norm/window → versioned rule evidence.
# Runtime uses only that evidence; ambiguous alignment or missing context stays child.
import hashlib
import re
from collections.abc import Mapping
from dataclasses import dataclass

from pydantic import BaseModel, ConfigDict

from src.indexing.parents.norms import Norm

RULE_METADATA = (
    "type",
    "element_type",
    "parent_section",
    "heading_path",
    "article",
    "part",
    "table_row_id",
)
_SUBITEM = re.compile(r"^\s*(?:[-*•]\s*)?(?:[а-яёa-z]|\d+)\)\s", re.I)
_FOOTNOTE = re.compile(r"^\s*(?:\[Сноска\s+\d+\]|<\d+>)", re.I)
_TABLE_SEPARATOR = re.compile(r"^\s*\|?\s*:?-{3,}:?\s*(?:\|\s*:?-{3,}:?\s*)+\|?\s*$")


class ParentRuleFeatures(BaseModel):
    model_config = ConfigDict(frozen=True, strict=True, extra="forbid")
    version: int = 1
    child_sha256: str
    metadata_sha256: str
    preserves_child: bool = False
    missing_list_intro: bool = False
    missing_table_header: bool = False
    list_boundary: bool = False
    missing_sentence_start: bool = False
    missing_sentence_end: bool = False


@dataclass(frozen=True)
class RuleDecision:
    replace: bool
    reason: str


def rule_decision(
    features: ParentRuleFeatures | None,
    meta: Mapping,
    child: str,
    window_chars: int,
    max_chars: int = 3000,
) -> RuleDecision:
    """Only metadata/sidecar signals select parents; hashes bind them to the input.

    A lower runtime cap invalidates build-time evidence about restored context.
    Legacy/unknown features fail closed. No runtime text heuristic or model call.
    """
    if features is None or features.version != 1:
        return RuleDecision(False, "missing_or_unknown_evidence")
    if features.child_sha256 != hashlib.sha256(
        child.encode()
    ).hexdigest() or features.metadata_sha256 != metadata_hash(meta):
        return RuleDecision(False, "input_changed")
    if window_chars > min(max_chars, 3000):
        return RuleDecision(False, "runtime_window_clipped")
    if not features.preserves_child:
        return RuleDecision(False, "child_not_preserved")
    for name in (
        "missing_list_intro",
        "missing_table_header",
        "list_boundary",
        "missing_sentence_start",
        "missing_sentence_end",
    ):
        if getattr(features, name):
            return RuleDecision(True, name)
    return RuleDecision(False, "no_fragment_evidence")


def metadata_hash(meta: Mapping) -> str:
    import json

    values = [str(meta.get(key, "")) for key in RULE_METADATA]
    return hashlib.sha256(json.dumps(values, ensure_ascii=False).encode()).hexdigest()


def _tokens(text: str) -> list[str]:
    return re.findall(r"[а-яёa-z0-9]+", text.lower().replace("ё", "е"))


def _span(haystack: list[str], needle: list[str]) -> tuple[int, int] | None:
    if not needle:
        return None
    found = [
        i
        for i in range(len(haystack) - len(needle) + 1)
        if haystack[i : i + len(needle)] == needle
    ]
    # Repeated text provides no unambiguous source position.
    return (found[0], found[0] + len(needle)) if len(found) == 1 else None


def _contains(outer: tuple[int, int], inner: tuple[int, int]) -> bool:
    return outer[0] <= inner[0] and outer[1] >= inner[1]


def build_rule_features(
    meta: Mapping, child: str, norm: Norm, window: str
) -> ParentRuleFeatures:
    """Detect missing introductions/headers and incomplete lists, not semantic gaps.

    Exact lexical spans are required. The replacement must retain the child's body
    and supply the missing structural context inside the actual bounded window.
    """
    fields = {
        "child_sha256": hashlib.sha256(child.encode()).hexdigest(),
        "metadata_sha256": metadata_hash(meta),
    }
    body = child
    heading = meta.get("parent_section", "")
    if heading and body.startswith(heading):
        body = body[len(heading) :].lstrip("\n ")
    tokens = _tokens(norm.text)
    child_span = _span(tokens, _tokens(body))
    window_span = _span(tokens, _tokens(window))
    if not child_span or not window_span or not _contains(window_span, child_span):
        return ParentRuleFeatures(**fields)
    fields["preserves_child"] = True
    offset = 0
    spans = []
    for paragraph in norm.paragraphs:
        end = offset + len(_tokens(paragraph))
        spans.append((offset, end))
        offset = end

    # Each run of letter/number-parenthesis subitems (even with interspersed
    # footnotes like "[Сноска 2]") or semicolon-delimited lines after a ":" intro
    # belongs to that preceding introduction. A type label alone does not prove a fragment.
    missing_intro = boundary = False
    for i, paragraph in enumerate(norm.paragraphs):
        if ":" not in paragraph or _SUBITEM.match(paragraph):
            continue
        last_item = i
        j = i + 1
        while j < len(norm.paragraphs):
            if _SUBITEM.match(norm.paragraphs[j]):
                last_item = j
                j += 1
            elif _FOOTNOTE.match(norm.paragraphs[j]):
                j += 1
            else:
                break
        if last_item == i and paragraph.rstrip().endswith(":"):
            # Semicolon-delimited legal list without а)/1) markers (e.g. 29н п.9).
            j = i + 1
            semi_cnt = 0
            cand_last = i
            while j < len(norm.paragraphs):
                if _FOOTNOTE.match(norm.paragraphs[j]):
                    j += 1
                    continue
                ps = norm.paragraphs[j].rstrip()
                if ps.endswith(";"):
                    semi_cnt += 1
                    cand_last = j
                    j += 1
                elif semi_cnt >= 1 and ps.endswith("."):
                    cand_last = j
                    j += 1
                    break
                else:
                    break
            if semi_cnt >= 2:
                last_item = cand_last
        if last_item == i:
            continue
        list_span = (spans[i][0], spans[last_item][1])
        touches_items = child_span[0] < list_span[1] and child_span[1] > spans[i][1]
        if (
            touches_items
            and not _contains(child_span, spans[i])
            and _contains(window_span, spans[i])
        ):
            missing_intro = True
        # Boundary repair requires the complete list to fit, including an intro.
        if (
            child_span[0] < list_span[1]
            and child_span[1] > list_span[0]
            and child_span[1] < list_span[1]
            and _contains(child_span, spans[i])
            and _contains(window_span, list_span)
        ):
            boundary = True

    # A lowercase start strictly inside a paragraph means the sentence began in a
    # neighbouring chunk; the window must restore that paragraph's beginning.
    # A subitem missing only its marker token still reads as a whole sentence.
    missing_start = body[:1].islower() and any(
        start < child_span[0] < end
        and window_span[0] <= start
        and not (child_span[0] - start == 1 and _SUBITEM.match(paragraph))
        for paragraph, (start, end) in zip(norm.paragraphs, spans)
    )

    # Ending strictly inside a paragraph without sentence-ending punctuation means
    # the clause was cut off mid-sentence; the window must restore the paragraph tail.
    stripped_body = body.rstrip()
    missing_end = (
        bool(stripped_body)
        and stripped_body[-1] not in ".!?"
        and any(
            start < child_span[1] < end and window_span[1] >= end
            for start, end in spans
        )
    )

    missing_header = False
    is_table = (
        meta.get("element_type") in ("table", "table_row")
        or meta.get("table_row_id") is not None
    )
    if is_table:
        for i, paragraph in enumerate(norm.paragraphs[1:], 1):
            if _TABLE_SEPARATOR.match(paragraph):
                # Limit to rows of this table, stopping at its first non-row.
                end = i + 1
                while end < len(norm.paragraphs) and norm.paragraphs[
                    end
                ].lstrip().startswith("|"):
                    end += 1
                if (
                    child_span[0] >= spans[i][1]
                    and child_span[1] <= spans[end - 1][1]
                    and _contains(window_span, spans[i - 1])
                    and not _contains(child_span, spans[i - 1])
                ):
                    missing_header = True
    return ParentRuleFeatures(
        **fields,
        missing_list_intro=missing_intro,
        missing_table_header=missing_header,
        list_boundary=boundary,
        missing_sentence_start=missing_start,
        missing_sentence_end=missing_end,
    )
