"""Replay recorded generation outcomes; all LLM calls stay offline."""

from __future__ import annotations

import copy
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from src.v7.bridge import make_generate_fn
from src.v7.nodes.generate_answer import generate_answer
from src.v7.usage import unpack

pytestmark = pytest.mark.unit
_RECORDED = json.loads(
    (
        Path(__file__).parents[1] / "fixtures/generation_length_responses.json"
    ).read_text()
)["responses"]
_PASSAGES = [{"text": "Норма из контекста", "metadata": {}}]


def _response(case_id):
    return SimpleNamespace(**copy.deepcopy(_RECORDED[case_id]))


def _llm(*outcomes):
    llm = MagicMock(spec=["invoke", "model_name"])
    llm.model_name = "deepseek/deepseek-v4.1-flash"
    llm.invoke.side_effect = outcomes
    return llm


@pytest.mark.parametrize("reason", ["length", "MAX_TOKENS"])
def test_length_retries_once_and_keeps_each_bill_in_graph(reason):
    truncated = _response("G066")
    truncated.response_metadata["finish_reason"] = reason
    llm = _llm(truncated, _response("G087"))
    fn = make_generate_fn(llm)
    deps = SimpleNamespace(generate_simple=fn, generate_complex=fn)
    result = generate_answer(
        {"query": "q", "final_context": _PASSAGES}, dependencies=deps
    )

    assert result["answer"] == _RECORDED["G087"]["content"]
    assert result["generation_failed"] is False
    usages = result["llm_usage"]
    assert [u["finish_reason"] for u in usages] == [reason, "stop"]
    assert all(u["stage"] == "simple" for u in usages)
    assert sum(u["completion_tokens"] for u in usages) == 131072 + 6688
    assert sum(u["provider_cost_usd"] for u in usages) == pytest.approx(
        0.1119506052 + 0.0074258436
    )
    assert llm.invoke.call_count == 2
    assert llm.invoke.call_args_list[0] == llm.invoke.call_args_list[1]


def test_two_length_responses_fail_without_a_third_call():
    llm = _llm(_response("G066"), _response("G066"))
    answer, usages = unpack(make_generate_fn(llm)("q", "q", _PASSAGES))

    assert "технического сбоя" in answer
    assert len(usages) == llm.invoke.call_count == 2
    assert not usages[0].get("generation_failed")
    assert usages[1]["generation_failed"] is True
    assert usages[1]["finish_reason"] == "length"
    assert usages[1]["usage_unknown"] is False


def test_visible_but_truncated_text_is_not_returned_as_an_answer():
    truncated = _response("G087")
    truncated.response_metadata["finish_reason"] = "length"
    llm = _llm(truncated, _response("G066"))
    answer, usages = unpack(make_generate_fn(llm)("q", "q", _PASSAGES))

    assert answer != truncated.content
    assert usages[-1]["generation_failed"] is True
    assert llm.invoke.call_count == 2


def test_retry_exception_keeps_first_bill_and_marks_second_unknown():
    llm = _llm(_response("G066"), RuntimeError("transport error"))
    _, usages = unpack(make_generate_fn(llm)("q", "q", _PASSAGES))

    assert len(usages) == 2
    assert usages[0]["provider_cost_usd"] == 0.1119506052
    assert usages[1]["usage_unknown"] is True
    assert "provider_cost_usd" not in usages[1]
    assert usages[1]["generation_failed"] is True


@pytest.mark.parametrize("outcome", [RuntimeError("transport error"), "empty_stop"])
def test_other_failures_do_not_trigger_length_retry(outcome):
    if outcome == "empty_stop":
        outcome = _response("G066")
        outcome.response_metadata["finish_reason"] = "stop"
    llm = _llm(outcome)
    _, usage = make_generate_fn(llm)("q", "q", _PASSAGES)

    assert usage["generation_failed"] is True
    assert llm.invoke.call_count == 1
