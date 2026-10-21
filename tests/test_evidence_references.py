"""Selected rules must retain explicit source-local exceptions and prerequisites."""

# ANCHOR: source-bound norms with duplicate numbers/cycles → complete closure,
# or an explicit unresolved reference; no guessed cross-appendix relation.
import copy

import pytest

from src.indexing.evidence_references import close_references
from src.indexing.parent_context import ParentSidecar, StoredNorm
from src.indexing.parent_evidence import DocumentTitle


def corpus(rows):
    norms = {
        f"rules.md::{kind}:{number}:{i}": StoredNorm(
            kind=kind, number=number, text=text
        )
        for i, (kind, number, text) in enumerate(rows)
    }
    sidecar = ParentSidecar(
        version=3,
        snapshot_sha256="snapshot",
        entries={},
        source_sha256={"rules.md": "source"},
        norms={"rules.md": norms},
    )
    titles = {"rules.md": DocumentTitle(title="Правила", source_sha256="source")}
    return sidecar, titles


def passage(sidecar, number, *, index=None):
    pid, norm = next(
        (pid, n)
        for pid, n in sidecar.norms["rules.md"].items()
        if n.number == number and (index is None or pid.endswith(f":{index}"))
    )
    return {
        "chunk_id": 100,
        "text": norm.text,
        "metadata": {
            "source": "rules.md",
            "parent_id": pid,
            "parent_complete": True,
            "document_title": "Правила",
        },
    }


def test_selected_rule_keeps_referenced_exception_even_if_not_retrieved():
    sidecar, titles = corpus(
        [
            ("item", "7", "7. При переводе повторное обучение не требуется."),
            (
                "item",
                "62",
                "62. Обучение за 60 дней, за исключением случаев, предусмотренных пунктом 7 настоящих Правил.",
            ),
        ]
    )
    selected = [passage(sidecar, "62")]
    original = copy.deepcopy(selected)
    result = close_references(selected, sidecar, titles=titles)
    assert result.complete
    assert [p["metadata"]["parent_id"] for p in result.passages] == [
        "rules.md::item:62:1",
        "rules.md::item:7:0",
    ]
    assert result.passages[-1]["text"].endswith("не требуется.")
    assert selected == original
    assert result.edges[0].target_parent_id == "rules.md::item:7:0"


def test_transitive_lists_and_cycles_terminate_without_duplicates():
    sidecar, titles = corpus(
        [
            ("item", "1", "1. Условия указаны в пунктах 2 и 3 настоящих Правил."),
            ("item", "2", "2. Применяется пункт 4 настоящих Правил."),
            ("item", "3", "3. Условие."),
            ("item", "4", "4. За исключением пункта 1 настоящих Правил."),
        ]
    )
    result = close_references([passage(sidecar, "1")], sidecar, titles=titles)
    assert result.complete and len(result.passages) == 4
    assert len({p["metadata"]["parent_id"] for p in result.passages}) == 4
    assert len(result.edges) == 4


@pytest.mark.parametrize("expression", ["2–3–4", "3–2", "2–100"])
def test_ambiguous_ranges_are_not_silently_partially_expanded(expression):
    sidecar, titles = corpus(
        [
            ("item", "1", f"1. Согласно пунктам {expression} настоящих Правил."),
            ("item", "2", "2. Условие."),
            ("item", "3", "3. Условие."),
            ("item", "4", "4. Исключение."),
        ]
    )
    result = close_references([passage(sidecar, "1")], sidecar, titles=titles)
    assert not result.complete and result.added_parent_ids == ()
    assert result.edges[0].status == "ambiguous"


def test_scope_is_local_to_appendix_and_ambiguity_never_picks_first_match():
    sidecar, titles = corpus(
        [
            ("item", "7", "7. Основное правило."),
            ("appendix", "1", "Приложение N 1"),
            ("item", "7", "7. Другое правило формы."),
            ("item", "8", "8. Согласно пункту 7 настоящего приложения."),
        ]
    )
    result = close_references([passage(sidecar, "8")], sidecar, titles=titles)
    assert result.complete
    assert result.edges[0].target_parent_id == "rules.md::item:7:2"
    sidecar, titles = corpus(
        [
            ("item", "7", "7. Один пункт."),
            ("item", "7", "7. Другой пункт."),
            ("item", "8", "8. Согласно пункту 7 настоящих Правил."),
        ]
    )
    result = close_references([passage(sidecar, "8")], sidecar, titles=titles)
    assert not result.complete and len(result.passages) == 1
    assert result.edges[0].status == "ambiguous"


def test_appendix_must_not_steal_a_reference_to_its_parent_rules():
    sidecar, titles = corpus(
        [
            ("item", "7", "7. Исключение основных Правил."),
            ("appendix", "1", "Приложение N 1"),
            ("item", "7", "7. Одноимённый пункт формы."),
            ("item", "8", "8. Согласно пункту 7 настоящих Правил."),
        ]
    )
    result = close_references([passage(sidecar, "8")], sidecar, titles=titles)
    assert not result.complete
    assert result.edges[0].status == "ambiguous"
    assert result.added_parent_ids == ()


def test_external_references_and_parts_of_same_article_do_not_load_other_items():
    sidecar, titles = corpus(
        [
            ("item", "2", "2. Посторонний пункт."),
            (
                "article",
                "9",
                "Статья 9. Правило\n1. Согласно части 2 настоящей статьи.\n2. Исключение.",
            ),
            (
                "article",
                "15",
                "Статья 15. В соответствии со статьей 9 настоящего Федерального закона и пунктом 2 Правил, утвержденных постановлением другого органа.",
            ),
        ]
    )
    result = close_references([passage(sidecar, "15")], sidecar, titles=titles)
    assert result.complete and len(result.passages) == 2
    assert result.passages[1]["metadata"]["article"] == "9"


def test_missing_targets_stale_sources_and_growth_are_exposed_without_truncation():
    sidecar, titles = corpus([("item", "1", "1. Согласно пункту 99 настоящих Правил.")])
    result = close_references([passage(sidecar, "1")], sidecar, titles=titles)
    assert not result.complete and result.edges[0].status == "missing"
    bad = {"rules.md": titles["rules.md"].model_copy(update={"source_sha256": "other"})}
    with pytest.raises(ValueError, match="source"):
        close_references([passage(sidecar, "1")], sidecar, titles=bad)
    sidecar, titles = corpus(
        [
            ("item", "1", "1. Согласно пункту 2 настоящих Правил."),
            ("item", "2", "2. " + "Условие. " * 3000 + "ИСКЛЮЧЕНИЕ В КОНЦЕ"),
        ]
    )
    result = close_references([passage(sidecar, "1")], sidecar, titles=titles)
    assert result.passages[-1]["text"].endswith("ИСКЛЮЧЕНИЕ В КОНЦЕ")
    assert not result.passages[-1]["metadata"]["selector_eligible"]
    limited = close_references(
        [passage(sidecar, "1")], sidecar, titles=titles, max_norms=1
    )
    assert not limited.complete and len(limited.passages) == 1
    assert limited.edges[0].status == "limit"


def test_numbering_restart_and_hash_bound_original_have_a_known_local_scope():
    from scripts.build_parent_sidecar import build_entry
    from src.indexing.parents.norms import Norm

    sidecar, titles = corpus(
        [
            ("item", "1", "1. Утвердить Правила."),
            ("item", "2", "2. Постановление."),
            ("item", "1", "1. Настоящие Правила."),
            ("item", "2", "2. Исключение Правил."),
            ("item", "62", "62. Согласно пункту 2 настоящих Правил."),
        ]
    )
    norms = [
        Norm("rules.md", n.kind, n.number, (n.text,), i)
        for i, n in enumerate(sidecar.norms["rules.md"].values())
    ]
    text = "Согласно пункту 2 настоящих Правил."
    entry = build_entry({"chroma:document": text}, norms, norms[-1], "snapshot")
    sidecar = sidecar.model_copy(update={"entries": {"rules.md": {"100": entry}}})
    original = {
        "chunk_id": 100,
        "text": text,
        "metadata": {"source": "rules.md", "parent_complete": False},
    }
    result = close_references([original], sidecar, titles=titles)
    assert result.complete and result.edges[0].target_parent_id == "rules.md::item:2:3"
    original["text"] += " Новый текст."
    result = close_references([original], sidecar, titles=titles)
    assert not result.complete and result.edges[0].status == "unbound_owner"
