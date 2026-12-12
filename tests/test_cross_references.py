"""Tests for cross-reference expansion in bridge.py."""

from __future__ import annotations

# ANCHOR: pure expansion regressions cover references, scope and bbox siblings.
from unittest.mock import MagicMock

import pytest
from langchain_core.documents import Document


def _passage(text: str, source: str = "2464.pdf", score: float = 0.5) -> dict:
    return {"text": text, "score": score, "metadata": {"source": source}}


@pytest.mark.unit
def test_bbox_siblings_emitted_once_for_multiple_anchors():
    from src.v7.cross_ref import expand_cross_references

    metadata = {"source": "29н.pdf", "page_no": 9, "bbox": "same-block"}
    anchors = [
        {
            "text": f"Исходный фрагмент {cid}",
            "chunk_id": cid,
            "score": 0.5,
            "metadata": {**metadata, "chunk_id": cid},
        }
        for cid in (95, 96, 94)
    ]
    siblings = [
        Document(
            page_content=f"Соседний фрагмент {cid}",
            metadata={**metadata, "chunk_id": cid},
        )
        for cid in (93, 97)
    ]
    backend = MagicMock()
    backend.get_by_filter.return_value = siblings
    result = expand_cross_references(anchors, backend, bm25_fn=lambda *a, **k: [])

    assert [p["chunk_id"] for p in result] == [95, 93, 97, 96, 94]
    assert [p for p in result if not p.get("cross_ref")] == anchors
    assert all(p["score"] == 0.5 for p in result)


@pytest.mark.unit
def test_extract_refs_finds_punkt_number():
    from src.v7.cross_ref import _extract_refs

    refs = _extract_refs("работников в соответствии с пунктом 46 настоящих Правил")
    assert ("clause", "46") in refs


@pytest.mark.unit
def test_extract_refs_finds_podpunkt_letter():
    from src.v7.cross_ref import _extract_refs

    refs = _extract_refs("обучение по подпункту «в» пункта 46 Правил")
    assert ("subpara", "в") in refs


@pytest.mark.unit
def test_extract_refs_finds_statya_number():
    from src.v7.cross_ref import _extract_refs

    refs = _extract_refs("согласно статье 229 настоящего Кодекса")
    assert ("article", "229") in refs


@pytest.mark.unit
@pytest.mark.parametrize(
    "text",
    [
        "Об утверждении Порядка проведения обязательных предварительных и "
        "периодических медицинских осмотров работников, предусмотренных частью "
        "четвертой статьи 213 Трудового кодекса Российской Федерации",
        "в соответствии со статьёй 213 Трудового кодекса",
        "в соответствии с пунктом 3 Федерального закона от 28.12.2013 № 426-ФЗ",
        "по пункту 5 статьи 12 Федерального закона",
        "согласно пункту 4 постановления Правительства",
        "в силу пункта 7 приказа Минтруда",
    ],
)
def test_extract_refs_skips_refs_to_other_acts(text):
    from src.v7.cross_ref import _extract_refs

    assert [r for r in _extract_refs(text) if r[0] in ("clause", "article")] == []


@pytest.mark.unit
@pytest.mark.parametrize(
    ("text", "ref"),
    [
        ("в соответствии с пунктом 46 настоящих Правил", ("clause", "46")),
        ("согласно пункту 12 настоящего Порядка", ("clause", "12")),
        ("согласно статье 229 настоящего Кодекса", ("article", "229")),
        ("см. статья 5", ("article", "5")),
        ("указанных в пункте 46. Работодатель обязан", ("clause", "46")),
    ],
)
def test_extract_refs_keeps_internal_refs(text, ref):
    from src.v7.cross_ref import _extract_refs

    assert ref in _extract_refs(text)


@pytest.mark.unit
def test_extract_refs_no_refs_returns_empty():
    from src.v7.cross_ref import _extract_refs

    refs = _extract_refs("обычный текст без ссылок на пункты")
    assert refs == []


@pytest.mark.unit
def test_expand_adds_referenced_chunk():
    """If passage references п. 46, the chunk starting with '46.' must be added."""
    from src.v7.cross_ref import expand_cross_references

    original = _passage(
        "работники обучаются согласно подпункту «в» пункта 46 настоящих Правил",
        source="2464.pdf",
    )
    fetched_doc = Document(
        page_content="46. Периодичность инструктажа устанавливается работодателем.",
        metadata={"source": "2464.pdf"},
    )

    backend = MagicMock()
    backend.get_by_filter.return_value = [fetched_doc]

    result = expand_cross_references([original], backend)

    texts = [p["text"] for p in result]
    assert any(
        "Периодичность инструктажа" in t for t in texts
    ), "п.46 chunk must be in result"


@pytest.mark.unit
def test_expand_does_not_add_duplicate():
    """Chunk already present in passages must not be added again."""
    from src.v7.cross_ref import expand_cross_references

    existing_text = "46. Периодичность инструктажа устанавливается работодателем."
    original = _passage(
        "согласно пункту 46 настоящих Правил",
        source="2464.pdf",
    )
    already_in = _passage(existing_text, source="2464.pdf")

    fetched_doc = Document(
        page_content=existing_text,
        metadata={"source": "2464.pdf"},
    )
    backend = MagicMock()
    backend.get_by_filter.return_value = [fetched_doc]

    result = expand_cross_references([original, already_in], backend)

    assert len([p for p in result if p["text"] == existing_text]) == 1


@pytest.mark.unit
def test_expand_only_searches_same_source():
    """Cross-ref search must filter by the same source document."""
    from src.v7.cross_ref import expand_cross_references

    passage = _passage("согласно пункту 46 настоящих Правил", source="2464.pdf")
    backend = MagicMock()
    backend.get_by_filter.return_value = []

    expand_cross_references([passage], backend)

    calls = backend.get_by_filter.call_args_list
    assert len(calls) > 0
    for call in calls:
        where = call[0][0] if call[0] else call[1].get("where", {})
        assert "source" in str(where), "must filter by source"
        assert "2464.pdf" in str(where)


@pytest.mark.unit
def test_expand_empty_passages_returns_empty():
    from src.v7.cross_ref import expand_cross_references

    backend = MagicMock()
    result = expand_cross_references([], backend)
    assert result == []
    backend.get_by_filter.assert_not_called()


@pytest.mark.unit
def test_each_source_fetched_at_most_once(monkeypatch):
    """H2: a source's docs must be fetched once per query, reused across mechanisms."""
    from src.v7 import cross_ref

    monkeypatch.setattr(cross_ref, "bm25_search", lambda *a, **k: [])

    passages = [
        _passage("согласно пункту 46 настоящих Правил", source="2464.pdf"),
        _passage("в соответствии с пунктом 53 настоящих Правил", source="2464.pdf"),
        _passage("46. а) первый подпункт списка", source="2464.pdf"),
        _passage("текст со ссылкой статья 229", source="tk.pdf"),
    ]

    fetch_counter: dict[str, int] = {}

    def counting_get_by_filter(where=None, limit=None, **kwargs):
        src = where.get("source") if isinstance(where, dict) else None
        fetch_counter[src] = fetch_counter.get(src, 0) + 1
        return []

    backend = MagicMock()
    backend.get_by_filter.side_effect = counting_get_by_filter

    cross_ref.expand_cross_references(passages, backend, query="инструктаж")

    assert fetch_counter.get("2464.pdf", 0) == 1, fetch_counter
    assert fetch_counter.get("tk.pdf", 0) == 1, fetch_counter


@pytest.mark.unit
def test_added_cross_ref_lifts_chunk_id():
    """Cross-ref passages must carry top-level chunk_id from fetched doc metadata."""
    from src.v7.cross_ref import expand_cross_references

    original = _passage("согласно пункту 60 настоящих Правил", source="2464.pdf")
    fetched_doc = Document(
        page_content="60. Периодичность по программе В — не реже одного раза в год.",
        metadata={"source": "2464.pdf", "chunk_id": 99},
    )
    backend = MagicMock()
    backend.get_by_filter.return_value = [fetched_doc]

    result = expand_cross_references([original], backend)
    added = [p for p in result if p.get("cross_ref")]
    assert added and added[0]["chunk_id"] == 99


# ── Phase 2: structural matching & caps tests ────────────────────────────────


@pytest.mark.unit
def test_clause_ref_no_false_positive():
    """Chunks containing '2464' or '146' must NOT match a ref to 'пункт 46'."""
    from src.v7.cross_ref import expand_cross_references

    passage = _passage(
        "работники проходят инструктаж согласно пункту 46 настоящих Правил",
        source="2464.pdf",
    )
    false_positive_1 = Document(
        page_content="Приказ Минтруда России от 28.10.2020 № 2464 об обучении.",
        metadata={"source": "2464.pdf"},
    )
    false_positive_2 = Document(
        page_content="Таблица 146: допустимые нормы вибрации на рабочих местах.",
        metadata={"source": "2464.pdf"},
    )
    true_positive = Document(
        page_content="46. Периодичность инструктажа устанавливается работодателем.",
        metadata={"source": "2464.pdf"},
    )
    backend = MagicMock()
    backend.get_by_filter.return_value = [
        false_positive_1,
        false_positive_2,
        true_positive,
    ]

    result = expand_cross_references([passage], backend)
    added_texts = [p["text"] for p in result if p.get("cross_ref")]

    assert (
        false_positive_1.page_content not in added_texts
    ), "2464 should not match п.46"
    assert false_positive_2.page_content not in added_texts, "146 should not match п.46"
    assert true_positive.page_content in added_texts, "real п.46 chunk must be added"


@pytest.mark.unit
def test_subpara_no_bare_letter_match():
    """Passage with 'подпункта «а»' must NOT add chunks that only contain 'а' as a letter."""
    from src.v7.cross_ref import expand_cross_references

    # Passage references both a clause AND subpara «а»
    passage = _passage(
        "обучение по подпункту «а» пункта 46 Правил охраны труда",
        source="2464.pdf",
    )
    # Chunk that just happens to contain letter «а» in Russian text — everywhere
    bare_letter = Document(
        page_content="Работодатель обязан обеспечить безопасные условия труда.",
        metadata={"source": "2464.pdf"},
    )
    # Chunk that has the actual list marker "а)" at line start
    real_subpara = Document(
        page_content="46. Программы обучения:\nа) программа А — ежегодно.",
        metadata={"source": "2464.pdf"},
    )
    backend = MagicMock()
    backend.get_by_filter.return_value = [bare_letter, real_subpara]

    result = expand_cross_references([passage], backend)
    added_texts = [p["text"] for p in result if p.get("cross_ref")]

    assert (
        bare_letter.page_content not in added_texts
    ), "bare letter chunk must not match"
    assert real_subpara.page_content in added_texts, "real subpara marker must match"


@pytest.mark.unit
def test_expansion_caps(monkeypatch):
    """Synthetic source of 100 chunks — mech1 must add ≤ 15 chunks total."""
    from src.v7 import cross_ref

    monkeypatch.setattr(cross_ref, "bm25_search", lambda *a, **k: [])

    # Single passage referencing пункт 1
    passage = _passage("согласно пункту 1 настоящих Правил", source="big.pdf")

    # 100 chunks all matching "1. текст"
    docs = [
        Document(
            page_content=f"1. Пункт первый, подпункт {i}.",
            metadata={"source": "big.pdf"},
        )
        for i in range(100)
    ]
    backend = MagicMock()
    backend.get_by_filter.return_value = docs

    result = cross_ref.expand_cross_references([passage], backend)
    added = [p for p in result if p.get("cross_ref")]

    assert len(added) <= 15, f"expected ≤15 added chunks, got {len(added)}"


@pytest.mark.unit
def test_article_ref_phrase_match():
    """'статьи 5' must match chunk with 'статьёй 5', but NOT a chunk with bare '5'."""
    from src.v7.cross_ref import expand_cross_references

    passage = _passage(
        "в соответствии со статьёй 5 настоящего Закона",
        source="fz.pdf",
    )
    bare_number = Document(
        page_content="Глава 5. Общие положения об охране труда.",
        metadata={"source": "fz.pdf"},
    )
    phrase_match = Document(
        page_content="Статьёй 5 установлено право работника на безопасный труд.",
        metadata={"source": "fz.pdf"},
    )
    backend = MagicMock()
    backend.get_by_filter.return_value = [bare_number, phrase_match]

    result = expand_cross_references([passage], backend)
    added_texts = [p["text"] for p in result if p.get("cross_ref")]

    assert (
        bare_number.page_content not in added_texts
    ), "bare '5' must not match статьи 5"
    assert phrase_match.page_content in added_texts, "'статьёй 5' phrase must match"


@pytest.mark.unit
def test_extract_tk_refs_recognizes_tk_and_rejects_other_codes():
    from src.v7.cross_ref import _extract_tk_refs

    assert _extract_tk_refs(
        "в соответствии с частью шестой статьи 229.2 Кодекса", source="223н.pdf"
    ) == ["229.2"]
    assert _extract_tk_refs(
        "предусмотренных статьей 220 Трудового кодекса Российской Федерации",
        source="342н.md",
    ) == ["220"]
    assert _extract_tk_refs("по ст. 228.1 ТК РФ", source="223н.pdf") == ["228.1"]
    # Must NOT treat Criminal / Admin / Civil code or self-references as TK РФ
    assert (
        _extract_tk_refs(
            "ответственность по статье 143 Уголовного кодекса РФ", source="223н.pdf"
        )
        == []
    )
    assert (
        _extract_tk_refs(
            "по статье 5.27.1 Кодекса Российской Федерации об административных правонарушениях",
            source="223н.pdf",
        )
        == []
    )
    assert (
        _extract_tk_refs("согласно статье 229 настоящего Кодекса", source="тк рф.pdf")
        == []
    )


@pytest.mark.unit
def test_cross_doc_tk_ref_fetches_query_relevant_chunks_from_tk_rf():
    from src.v7.cross_ref import expand_cross_references

    passage = _passage(
        "оформление как несчастного случая, не связанного с производством, "
        "в соответствии с частью шестой статьи 229.2 Кодекса",
        source="223н.pdf",
    )
    tk_docs = [
        Document(
            page_content="Статья 229.2. Фотографирование и видеосъемка места происшествия.",
            metadata={"source": "тк рф.pdf", "article": "229.2", "chunk_id": 1403},
        ),
        Document(
            page_content="Статья 229.2. Предоставление транспорта и служебного помещения.",
            metadata={"source": "тк рф.pdf", "article": "229.2", "chunk_id": 1404},
        ),
        Document(
            page_content="Статья 229.2. Расследуются в установленном порядке и по решению комиссии "
            "могут квалифицироваться как несчастные случаи, не связанные с производством.",
            metadata={"source": "тк рф.pdf", "article": "229.2", "chunk_id": 1412},
        ),
        Document(
            page_content="Статья 229.2. Медицинское заключение о характере повреждений здоровья.",
            metadata={"source": "тк рф.pdf", "article": "229.2", "chunk_id": 1406},
        ),
        Document(
            page_content="Статья 230. Оформление материалов расследования.",
            metadata={"source": "тк рф.pdf", "article": "230", "chunk_id": 1420},
        ),
    ]

    def _get_by_filter(where, limit=500):
        if where.get("source") == "тк рф.pdf":
            return tk_docs
        return []

    backend = MagicMock()
    backend.get_by_filter.side_effect = _get_by_filter

    result = expand_cross_references(
        [passage],
        backend,
        query="несчастный случай не связан с производством медицинское заключение комиссия",
        bm25_fn=lambda *a, **k: [],
    )
    added = [p for p in result if p.get("cross_ref")]
    added_ids = [p.get("chunk_id") for p in added]
    assert 1412 in added_ids
    assert 1406 in added_ids
    assert 1420 not in added_ids
    assert all(p["metadata"]["source"] == "тк рф.pdf" for p in added)


@pytest.mark.unit
def test_dotted_clause_ref_matches_4_2():
    from src.v7.cross_ref import _extract_refs, _ref_matches_doc

    refs = _extract_refs("в порядке, указанном в пункте 4.2 настоящих Правил")
    assert ("clause", "4.2") in refs
    assert _ref_matches_doc(
        "clause", "4.2", "4.2. Гражданин может быть временно признан непригодным.", True
    )
    assert not _ref_matches_doc(
        "clause", "4.2", "4.1. В случае выявления признаков.", True
    )


@pytest.mark.unit
def test_gap_fill_bridges_single_missing_chunk_between_neighbors():
    """If chunks k and k+2 from the same source are present, pull k+1 (e.g. 342н п.4.2)."""
    from src.v7.cross_ref import expand_cross_references

    p13 = {
        "text": "4.1. В случае выявления признаков психического расстройства.",
        "chunk_id": 13,
        "score": 0.6,
        "metadata": {"source": "342н.md", "chunk_id": 13},
    }
    p15 = {
        "text": "5. Повторное прохождение освидетельствования не требуется.",
        "chunk_id": 15,
        "score": 0.55,
        "metadata": {"source": "342н.md", "chunk_id": 15},
    }
    source_docs = [
        Document(
            page_content=p13["text"],
            metadata={"source": "342н.md", "chunk_id": 13},
        ),
        Document(
            page_content="4.2. Гражданин может быть временно (на срок не более пяти лет) признан непригодным.",
            metadata={"source": "342н.md", "chunk_id": 14},
        ),
        Document(
            page_content=p15["text"],
            metadata={"source": "342н.md", "chunk_id": 15},
        ),
        Document(
            page_content="6. В направлении указываются реквизиты.",
            metadata={"source": "342н.md", "chunk_id": 16},
        ),
    ]
    bm25_tail = [
        {
            "text": f"Шум BM25 {i}",
            "chunk_id": 40 + i,
            "score": 0.3,
            "metadata": {"source": "342н.md", "chunk_id": 40 + i},
        }
        for i in range(5)
    ]

    backend = MagicMock()
    backend.get_by_filter.return_value = source_docs

    result = expand_cross_references(
        [p13, p15],
        backend,
        query="психиатрическое освидетельствование 5 лет 342н",
        bm25_fn=lambda *a, **k: bm25_tail,
    )
    ids = [p.get("chunk_id") for p in result]
    assert 14 in ids
    assert 16 not in ids
    # Gap-filled chunk must appear before BM25 mech2 tail so [:30] cutoff keeps it.
    assert ids.index(14) < ids.index(40)


@pytest.mark.unit
def test_gap_fill_skips_catalog_and_respects_cap():
    """Catalog chunks are never gap-filled and total gap-fill additions stay capped at 4."""
    from src.v7.cross_ref import _CAP_MECH5_TOTAL, expand_cross_references

    core_anchors = [
        {
            "text": f"Пункт {cid}",
            "chunk_id": cid,
            "score": 0.5,
            "metadata": {"source": "doc.md", "chunk_id": cid},
        }
        for cid in (10, 12, 20, 22, 30, 32, 40, 42, 50, 52)
    ]
    cat_anchors = [
        {
            "text": f"Строка каталога {cid}",
            "chunk_id": cid,
            "score": 0.5,
            "metadata": {
                "source": "767н.md",
                "chunk_id": cid,
                "corpus_role": "catalog",
            },
        }
        for cid in (100, 102)
    ]
    doc_pool = [
        Document(
            page_content=f"Пропущенный пункт {cid}",
            metadata={"source": "doc.md", "chunk_id": cid},
        )
        for cid in (11, 21, 31, 41, 51)
    ]
    cat_pool = [
        Document(
            page_content="Пропущенная строка каталога 101",
            metadata={"source": "767н.md", "chunk_id": 101, "corpus_role": "catalog"},
        )
    ]

    def _get_by_filter(where, limit=500):
        if where.get("source") == "doc.md":
            return doc_pool
        if where.get("source") == "767н.md":
            return cat_pool
        return []

    backend = MagicMock()
    backend.get_by_filter.side_effect = _get_by_filter

    result = expand_cross_references(
        core_anchors + cat_anchors,
        backend,
        bm25_fn=lambda *a, **k: [],
    )
    added = [p for p in result if p.get("cross_ref")]
    assert len(added) == _CAP_MECH5_TOTAL == 4
    assert all(p["metadata"]["source"] == "doc.md" for p in added)


@pytest.mark.unit
def test_mech1_prefers_same_appendix_clause_over_earlier_appendix():
    """In multi-appendix docs (e.g. 1120.md), 'в пункте 1 настоящего приложения'
    inside Приложение № 4 must pull clause 1 of Приложение № 4, not Приложение № 1.
    """
    from src.v7.cross_ref import expand_cross_references

    anchor = {
        "text": (
            "2. Категории лиц, проходящих переподготовку:\n"
            "1) лица, указанные в пункте 1 настоящего приложения, не имеющие профильного образования."
        ),
        "chunk_id": 101,
        "score": 0.75,
        "metadata": {"source": "1120.md", "chunk_id": 101},
    }
    pool = [
        Document(
            page_content="Приложение № 1 к приказу МЧС № 1120",
            metadata={"source": "1120.md", "chunk_id": 4},
        ),
        Document(
            page_content="1. Лица допускаются к работе после противопожарного инструктажа.",
            metadata={"source": "1120.md", "chunk_id": 5},
        ),
        Document(
            page_content="Приложение № 4 к приказу МЧС № 1120 Категории лиц ДПО",
            metadata={"source": "1120.md", "chunk_id": 93},
        ),
        Document(
            page_content="1. Категории лиц, проходящих повышение квалификации в области ПБ:",
            metadata={"source": "1120.md", "chunk_id": 94},
        ),
        Document(
            page_content=anchor["text"],
            metadata={"source": "1120.md", "chunk_id": 101},
        ),
    ]
    backend = MagicMock()
    backend.get_by_filter.return_value = pool

    result = expand_cross_references(
        [anchor],
        backend,
        bm25_fn=lambda *a, **k: [],
    )
    added_cids = [p.get("chunk_id") for p in result if p.get("cross_ref")]
    assert 94 in added_cids
    assert 5 not in added_cids


@pytest.mark.unit
def test_mech6_forward_alias_pulls_next_clause_29n():
    """Clause 9 defining '(далее - список лиц)' pulls clause 10 '10. В списке лиц указываются:'."""
    from src.v7.cross_ref import expand_cross_references

    anchor = {
        "text": (
            "9. Направление заполняется на основании утвержденного работодателем "
            "списка лиц, поступающих на работу (далее - список лиц)."
        ),
        "chunk_id": 22,
        "score": 0.72,
        "metadata": {"source": "29н.pdf", "chunk_id": 22},
    }
    pool = [
        Document(
            page_content=anchor["text"],
            metadata={"source": "29н.pdf", "chunk_id": 22},
        ),
        Document(
            page_content="наименование медицинской организации и вид осмотра;",
            metadata={"source": "29н.pdf", "chunk_id": 23},
        ),
        Document(
            page_content="10. В списке лиц указываются: наименование профессии и вредные факторы.",
            metadata={"source": "29н.pdf", "chunk_id": 26},
        ),
        Document(
            page_content="11. Для прохождения осмотра представляется направление.",
            metadata={"source": "29н.pdf", "chunk_id": 27},
        ),
    ]
    backend = MagicMock()
    backend.get_by_filter.return_value = pool

    result = expand_cross_references(
        [anchor],
        backend,
        query="список кандидатов для предварительного медосмотра",
        bm25_fn=lambda *a, **k: [],
    )
    added_cids = [p.get("chunk_id") for p in result if p.get("cross_ref")]
    assert 26 in added_cids
    assert 23 not in added_cids


@pytest.mark.unit
def test_mech6_backward_alias_pulls_definition_1479():
    """Clause 9 using 'объект защиты с массовым пребыванием людей' pulls its definition in clause 5."""
    from src.v7.cross_ref import expand_cross_references

    anchor = {
        "text": (
            "9. На объекте защиты с массовым пребыванием людей руководитель организации "
            "обеспечивает проведение не реже 1 раза в полугодие практических тренировок."
        ),
        "chunk_id": 18,
        "score": 0.75,
        "metadata": {"source": "1479 ппр.pdf", "chunk_id": 18},
    }
    pool = [
        Document(
            page_content=(
                "5. В отношении здания, в котором могут одновременно находиться 50 и более человек "
                "(далее - объект защиты с массовым пребыванием людей), разрабатываются планы эвакуации."
            ),
            metadata={"source": "1479 ппр.pdf", "chunk_id": 12},
        ),
        Document(
            page_content=anchor["text"],
            metadata={"source": "1479 ппр.pdf", "chunk_id": 18},
        ),
    ]
    backend = MagicMock()
    backend.get_by_filter.return_value = pool

    result = expand_cross_references(
        [anchor],
        backend,
        query="периодичность тренировок по эвакуации",
        bm25_fn=lambda *a, **k: [],
    )
    added_cids = [p.get("chunk_id") for p in result if p.get("cross_ref")]
    assert 12 in added_cids


@pytest.mark.unit
def test_mech6_ignores_act_and_generic_aliases():
    """Act aliases ('Федеральный закон № 123-ФЗ') and generic subjects ('руководитель организации') are skipped."""
    from src.v7.cross_ref import _extract_defined_aliases

    text = (
        "В соответствии с законом (далее - Федеральный закон № 123-ФЗ) "
        "директор (далее - руководитель организации) и граждане (далее - физические лица) "
        "составляют перечень (далее - список лиц)."
    )
    aliases = [raw for raw, _ in _extract_defined_aliases(text)]
    assert aliases == ["список лиц"]
