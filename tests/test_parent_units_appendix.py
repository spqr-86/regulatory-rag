"""Parent units end at «Приложение»: appendix text is not the last clause (29н, 782н)."""

from __future__ import annotations

import pytest

from src.indexing.parents.chunkers import parse_units

pytestmark = pytest.mark.unit


def test_appendix_table_does_not_extend_the_last_item():
    # 29н: the periodicity table followed п. 49 and was labelled «Пункт: 49».
    units = parse_units(
        [
            "49. Последний пункт Порядка.",
            "Приложение к Порядку проведения медицинских осмотров",
            "18.1 Категории \"A\", \"B\" 1 раз в 2 года",
        ]
    )
    assert [(u.kind, u.number) for u in units] == [("item", "49"), ("appendix", "")]
    assert units[1].paragraphs[-1].startswith("18.1 Категории")


def test_appendix_number_is_kept_and_items_inside_restart_numbering():
    # 342н / 766н: the rules themselves are an appendix to the order.
    units = parse_units(
        [
            "1. Утвердить Порядок.",
            "Приложение № 1",
            "1. Настоящий Порядок устанавливает правила.",
            "2. Освидетельствование проводится.",
        ]
    )
    assert [(u.kind, u.number) for u in units] == [
        ("item", "1"),
        ("appendix", "1"),
        ("item", "1"),
        ("item", "2"),
    ]


def test_reference_to_an_appendix_inside_a_clause_is_not_a_heading():
    units = parse_units(["5. Форма приведена в приложении N 2.", "приложением № 3 к Правилам"])
    assert [(u.kind, u.number) for u in units] == [("item", "5")]
