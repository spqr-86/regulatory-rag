"""generate_answer v10: silence of the norm is an answer, not a refusal or a ban."""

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
def test_v10_is_the_active_generate_answer_version():
    assert PromptManager().registry["generate_answer"]["active_version"] == "v10"


@pytest.mark.unit
def test_v10_labels_do_not_collide_with_type_3_subcases(monkeypatch):
    prompt = _render(monkeypatch)
    assert "случай 3б" not in prompt
    assert "случай 3а" not in prompt
    assert "# НОРМЫ НЕТ" in prompt
    assert "ВЫВОД ИЗ НОРМЫ" in prompt


@pytest.mark.unit
def test_v10_general_norm_covers_a_special_case(monkeypatch):
    # G079: no rule about the chair's illness, but the general competence rule applies.
    prompt = _render(monkeypatch)
    assert "# МОЛЧАНИЕ НОРМЫ" in prompt
    assert "Общая норма покрывает частный случай" in prompt


@pytest.mark.unit
def test_v10_absent_duty_is_an_answer(monkeypatch):
    # G095: the order requires accounting of referrals, not storing them.
    prompt = _render(monkeypatch)
    assert "Обязанность <Y> нормами не установлена" in prompt


@pytest.mark.unit
def test_v10_no_ban_or_order_without_text(monkeypatch):
    # G088: "должна содержать разделы" is not a mandated order of sections.
    prompt = _render(monkeypatch)
    assert "Отсутствие явного разрешения — не запрет" in prompt
    assert "последовательность" in prompt


@pytest.mark.unit
def test_v10_keeps_v9_rules(monkeypatch):
    prompt = _render(monkeypatch)
    assert "Это НЕ отказ" in prompt
    assert "Не начинай Вывод с этой фразы" in prompt
    assert "только если все найденные нормы — про другие объекты" in prompt
    assert "Не достраивай факты" in prompt
