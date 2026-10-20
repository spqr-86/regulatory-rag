"""generate_answer v9: «прямого ответа нет» only when no norm supports a conclusion."""

from __future__ import annotations

import pytest

from src.infra.prompt_manager import PromptManager


def _render(monkeypatch) -> str:
    monkeypatch.delenv("PROMPT_GENERATE_ANSWER_VERSION", raising=False)
    prompt = PromptManager().render(
        "generate_answer", query="Q", context="[Фрагмент 1] текст", passages_count=1
    )
    return " ".join(prompt.split())


@pytest.mark.unit
def test_v9_is_the_active_generate_answer_version():
    assert PromptManager().registry["generate_answer"]["active_version"] == "v9"


@pytest.mark.unit
def test_v9_separates_conclusion_from_norm_and_no_norm(monkeypatch):
    prompt = _render(monkeypatch)
    assert "Вывод следует из нормы во фрагментах" in prompt
    assert "Это НЕ отказ" in prompt
    assert "норму-основание" in prompt
    assert "# НЕТ НОРМЫ ДЛЯ ВЫВОДА (только случай 3б)" in prompt
    assert "ВОВСЕ НЕТ ОТВЕТА" not in prompt


@pytest.mark.unit
def test_v9_forbids_refusal_opening_when_a_norm_is_cited(monkeypatch):
    prompt = _render(monkeypatch)
    assert "Не начинай Вывод с этой фразы" in prompt


@pytest.mark.unit
def test_v9_negative_questions_answer_by_norm_for_the_asked_object(monkeypatch):
    prompt = _render(monkeypatch)
    assert "категорию, в которую он входит" in prompt
    assert "только если все найденные нормы — про другие объекты" in prompt


@pytest.mark.unit
def test_v9_limits_no_inference_ban_to_facts(monkeypatch):
    prompt = _render(monkeypatch)
    assert "Не достраивай логически то, чего нет в тексте" not in prompt
    assert "Не достраивай факты" in prompt
