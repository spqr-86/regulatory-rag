"""generate_answer v12: allow/permissibility deduction from silence of norm."""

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
def test_v12_is_the_active_generate_answer_version():
    assert PromptManager().registry["generate_answer"]["active_version"] == "v12"


@pytest.mark.unit
def test_v12_handles_permissibility_from_silence_of_norm(monkeypatch):
    # G075/G092: "можно ли / допускается ли" when the procedure is regulated without a ban.
    prompt = _render(monkeypatch)
    assert "можно ли / допускается ли" in prompt
    assert "Допустимо (прямого запрета в норме нет)" in prompt
