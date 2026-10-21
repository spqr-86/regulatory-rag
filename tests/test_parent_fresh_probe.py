"""Offline contract checks for the two-call fresh-context parent probe."""

# ANCHOR: recorded fixed8 passages + v3 sidecar → first-pass contract, fresh context, guard.
import json
from pathlib import Path
from types import SimpleNamespace

import pytest
from pydantic import ValidationError

from eval.parent_fresh_probe import (
    FirstPass,
    ProviderCostCalls,
    build_fresh,
    parse_first_pass,
    remap_draft,
    render_stage,
)
from src.indexing.parent_context import ParentSidecar, replace_from_sidecar

RUN = Path(__file__).parents[1] / "eval/runs/parent_all_vs_react_fixed8_2026-10-21"
pytestmark = pytest.mark.skipif(
    not (RUN / "sidecar.json").exists(), reason="local fixed8 artifacts absent"
)


@pytest.fixture(scope="module")
def sidecar():
    return ParentSidecar.model_validate_json((RUN / "sidecar.json").read_bytes())


@pytest.fixture(scope="module")
def g005(sidecar):
    frozen = json.loads((RUN / "frozen.json").read_text())
    row = next(r for r in frozen["cases"] if r["case_id"] == "G005")
    return replace_from_sidecar(row["passages"], sidecar, mode="rule")


def test_first_pass_contract_is_strict():
    ok = parse_first_pass(
        '```json\n{"draft": "Ответ [Фрагмент 2]", "keep_fragment_ids": [2],'
        ' "needs": [{"fragment_id": 2, "reason": "нет перечня"}]}\n```'
    )
    assert ok.needs[0].fragment_id == 2
    for bad in (
        '{"draft": "", "keep_fragment_ids": [], "needs": []}',
        '{"draft": "x", "keep_fragment_ids": ["1"], "needs": []}',
        '{"draft": "x", "keep_fragment_ids": [], "needs": [], "extra": 1}',
        '{"draft": "x", "keep_fragment_ids": [], "needs": [{"fragment_id": 1}]}',
        "не JSON",
    ):
        with pytest.raises((ValidationError, ValueError)):
            parse_first_pass(bad)


def test_fresh_context_keeps_selected_evidence_and_renumbers(g005, sidecar):
    first = FirstPass(
        draft="Основания [Фрагмент 10] и [Фрагмент 2].",
        keep_fragment_ids=[10, 2],
        needs=[{"fragment_id": 2, "reason": "нужен перечень п.16"}],
    )
    fresh = build_fresh(g005, first, sidecar)
    # Originals first, in the original order, untouched; parents follow.
    assert fresh.passages[:2] == [g005[1], g005[9]]
    assert fresh.numbering == {2: 1, 10: 2}
    loaded = [e for e in fresh.events if e["status"] == "loaded"]
    assert loaded and len(fresh.passages) == 2 + len(loaded)
    assert all(p["metadata"].get("parent_id") for p in fresh.passages[2:])
    assert remap_draft(first.draft, fresh.numbering) == (
        "Основания [Фрагмент 2] и [Фрагмент 1]."
    )


def test_need_outside_keep_is_kept_and_unknown_is_reported(g005, sidecar):
    first = FirstPass(
        draft="x",
        keep_fragment_ids=[999],
        needs=[{"fragment_id": 2, "reason": "r"}],
    )
    fresh = build_fresh(g005, first, sidecar)
    assert fresh.passages[0] == g005[1]
    assert {"fragment_id": 999, "status": "unknown_fragment"} in fresh.events


def test_parent_already_inside_kept_chunk_is_not_resent(g005, sidecar):
    first = FirstPass(
        draft="x", keep_fragment_ids=[], needs=[{"fragment_id": 2, "reason": "r"}]
    )
    fresh = build_fresh(g005, first, sidecar)
    parent = fresh.passages[1]
    # Same parent text pasted inside a kept original → treated as present.
    doped = [{**g005[0], "text": "Шапка\n" + parent["text"]}, *g005[1:]]
    first = FirstPass(
        draft="x", keep_fragment_ids=[1], needs=[{"fragment_id": 2, "reason": "r"}]
    )
    again = build_fresh(doped, first, sidecar)
    assert parent["text"] not in [p["text"] for p in again.passages[2:]]
    assert any(e["status"] == "contained_in_evidence" for e in again.events)


def test_remap_marks_dropped_fragments_and_lists():
    text = "см. [Фрагмент 3], Фрагменты 1, 4 и 7"
    assert remap_draft(text, {1: 1, 7: 2}) == "см. [Фрагмент ?], Фрагменты 1, ? и 2"


def test_stage_templates_render_without_placeholders():
    one = render_stage("parent_fresh_stage1.j2", max_fragments=24)
    two = render_stage("parent_fresh_stage2.j2")
    assert "keep_fragment_ids" in one and "24" in one and "{{" not in one
    assert "черновик" in two.lower() and "{{" not in two
    with pytest.raises(ValueError):
        render_stage("parent_fresh_stage2.j2", max_fragments=1)


class _Reply(SimpleNamespace):
    pass


def _model(cost):
    def invoke(messages):
        return _Reply(
            content="ok",
            tool_calls=[],
            invalid_tool_calls=[],
            usage_metadata={"input_tokens": 10, "output_tokens": 2},
            response_metadata={"token_usage": {"cost": cost}, "finish_reason": "stop"},
        )

    return SimpleNamespace(invoke=invoke)


def test_guard_counts_provider_cost_and_reserves_before_send(tmp_path):
    calls = ProviderCostCalls(tmp_path, ceiling=0.05, reserve=0.02)
    calls.invoke(_model(0.03), [], "G1", "stage1")
    record = json.loads((tmp_path / "G1-stage1.json").read_text())
    assert record["provider_cost_usd"] == 0.03
    # 0.03 spent + 0.02 reservation reaches the ceiling → refused before sending.
    with pytest.raises(RuntimeError, match="ceiling"):
        calls.invoke(_model(0.0), [], "G2", "stage1")
    assert not (tmp_path / "G2-stage1.json").exists()
    with pytest.raises(RuntimeError, match="Duplicate"):
        ProviderCostCalls(tmp_path, ceiling=1, reserve=0).invoke(
            _model(0.0), [], "G1", "stage1"
        )


def test_guard_treats_unknown_cost_as_full_reservation(tmp_path):
    calls = ProviderCostCalls(tmp_path, ceiling=0.05, reserve=0.03)
    no_cost = _model(None)
    calls.invoke(no_cost, [], "G1", "stage1")
    assert json.loads((tmp_path / "G1-stage1.json").read_text())["cost_unknown"]
    with pytest.raises(RuntimeError, match="ceiling"):
        calls.invoke(no_cost, [], "G2", "stage1")
