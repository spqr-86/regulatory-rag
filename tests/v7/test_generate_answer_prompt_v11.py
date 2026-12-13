"""generate_answer v11: name the clause number the fragment opens with."""

from __future__ import annotations

import pytest

from src.infra.prompt_manager import PromptManager


def _render(monkeypatch) -> str:
    monkeypatch.delenv("PROMPT_GENERATE_ANSWER_VERSION", raising=False)
    prompt = PromptManager().render(
        "generate_answer",
        version="v11",
        query="Q",
        context="[Фрагмент 1] текст",
        passages_count=1,
    )
    return " ".join(prompt.split())


@pytest.mark.unit
def test_v11_is_registered():
    assert "v11" in PromptManager().registry["generate_answer"]["versions"]


@pytest.mark.unit
def test_v11_cites_the_clause_number_the_fragment_opens_with(monkeypatch):
    # G058/G002: «13. Первичный инструктаж…» opens the fragment, the answer cited only [Фрагмент 7].
    prompt = _render(monkeypatch)
    assert "начинается с номера пункта" in prompt
    assert "[Фрагмент N, Док п.X]" in prompt


@pytest.mark.unit
def test_v11_does_not_invent_a_clause_number(monkeypatch):
    # A continuation chunk has no number; a guessed one turns «incomplete» into «wrong».
    prompt = _render(monkeypatch)
    assert "не выдумывай номер" in prompt
    assert "ссылки внутри текста" in prompt
