"""Parent units end at «Приложение»: appendix text is not the last clause (29н, 782н)."""

from __future__ import annotations

import pytest

from src.indexing.parents.chunkers import paragraphs_from_text, parse_units

pytestmark = pytest.mark.unit


def test_appendix_table_does_not_extend_the_last_item():
    # 29н: the periodicity table followed п. 49 and was labelled «Пункт: 49».
    units = parse_units(
        [
            "49. Последний пункт Порядка.",
            "Приложение к Порядку проведения медицинских осмотров",
            '18.1 Категории "A", "B" 1 раз в 2 года',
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
    units = parse_units(
        ["5. Форма приведена в приложении N 2.", "приложением № 3 к Правилам"]
    )
    assert [(u.kind, u.number) for u in units] == [("item", "5")]


def test_pdf_reconstruction_does_not_swallow_next_appendix():
    # The old wrapped-line merger absorbed this marker before parse_units saw it.
    text = "11. Работа выполнена.\nНаряд-допуск закрыт\nПриложение N 3\nк Правилам по охране труда\nУДОСТОВЕРЕНИЕ\nСведения о работнике"
    units = parse_units(paragraphs_from_text(text, wrapped=True))
    assert [(u.kind, u.number) for u in units] == [("item", "11"), ("appendix", "3")]
    assert "Приложение" not in "\n".join(units[0].paragraphs)
    assert "УДОСТОВЕРЕНИЕ" in "\n".join(units[1].paragraphs)


def test_pdf_appendix_reference_in_running_sentence_does_not_split():
    text = "7. Работодатель обязан заполнить форму согласно\nприложению N 2 к настоящим Правилам."
    units = parse_units(paragraphs_from_text(text, wrapped=True))
    assert len(units) == 1 and units[0].number == "7"


@pytest.mark.parametrize(
    "heading",
    ["Статья 5.27.1. Нарушение требований", "УК РФ Статья 143. Нарушение требований"],
)
def test_single_article_extract_keeps_parts_inside_the_article(heading):
    units = parse_units(
        [heading, "1. Нарушение работодателем.", "2. Исключение из правила."]
    )
    assert len(units) == 1 and units[0].kind == "article"
    assert units[0].paragraphs[-1] == "2. Исключение из правила."
