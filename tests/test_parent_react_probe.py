"""Offline safety checks using recorded retrieval and its real parent sidecar."""

import json
from pathlib import Path

import pytest
from pydantic import ValidationError

from eval.parent_react_probe import ParentRequest, expand_requested, render_policy
from src.indexing.parent_context import ParentSidecar
from src.v7.context_format import format_generation_context


@pytest.fixture
def recorded():
    path = (
        Path(__file__).parents[1]
        / "eval/runs/parent_react_probe_2026-10-21/fixture.json"
    )
    return json.loads(path.read_text())


def test_rejects_coercion_and_excessive_requests():
    with pytest.raises(ValidationError):
        ParentRequest(fragment_ids=["1"])
    with pytest.raises(ValidationError):
        ParentRequest(fragment_ids=list(range(1, 26)))


def test_tool_keeps_original_evidence_and_uses_stable_fragment_numbers(recorded):
    original = recorded["passages"]
    sidecar = ParentSidecar.model_validate(recorded["sidecar"])
    expanded, events = expand_requested(original, [1], sidecar, max_passages=30)
    assert expanded[: len(original)] == original
    assert len(expanded) > len(original)
    assert format_generation_context(expanded).startswith(
        format_generation_context(original)
    )
    assert events[0]["status"] == "loaded"
    repeated, events = expand_requested(expanded, [1], sidecar, max_passages=30)
    assert repeated == expanded
    assert events[0]["status"] == "already_present"


def test_unknown_fragment_and_capacity_are_explicit(recorded):
    original = recorded["passages"]
    sidecar = ParentSidecar.model_validate(recorded["sidecar"])
    expanded, events = expand_requested(original, [999], sidecar, max_passages=30)
    assert expanded == original
    assert events[0]["status"] == "unknown_fragment"
    expanded, events = expand_requested(
        original, [1], sidecar, max_passages=len(original)
    )
    assert expanded == original
    assert events[0]["status"] == "budget_exceeded"


def test_policy_template_contract():
    text = render_policy(rounds=1, max_fragments=24)
    assert "get_parent" in text
    assert "24" in text
    assert "{{" not in text
