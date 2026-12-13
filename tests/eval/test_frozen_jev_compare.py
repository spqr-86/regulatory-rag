"""Offline invariants for the frozen All/Jev experiment."""

import copy
import json
from pathlib import Path

import pytest

from eval.frozen_jev_compare import Budget, PendingCall, choose_units, split_context

pytestmark = pytest.mark.unit
FIXTURE = Path(__file__).parents[1] / "fixtures/frozen_jev_g098.json"


def recorded():
    return json.loads(FIXTURE.read_text())


def test_saved_context_roundtrips_without_losing_separators():
    data = recorded()
    units = split_context(data["context"])
    assert len(units) == 30
    assert "\n\n".join(u.block for u in units) == data["context"]


def test_recorded_scores_keep_all_available_article_blocks():
    data = recorded()
    units = split_context(data["context"])
    selected = choose_units(units, data["scores"], 0.35)
    assert [u.number for u in selected] == data["selected_ids"]
    assert 19 in [u.number for u in selected]  # below cutoff, same article


def test_incomplete_scores_are_not_a_valid_empty_selection():
    data = recorded()
    scores = copy.deepcopy(data["scores"])
    del scores["1"]
    with pytest.raises(ValueError, match="scores"):
        choose_units(split_context(data["context"]), scores, 0.35)


def test_empty_selection_does_not_restore_all():
    units = split_context(recorded()["context"])
    assert choose_units(units, {str(u.number): 0.0 for u in units}, 0.35) == []


def test_budget_reserves_pending_calls_and_refuses_duplicates(tmp_path):
    budget = Budget(tmp_path, ceiling=0.1)
    assert budget.reserve("one", "hash", 0.06)
    with pytest.raises(RuntimeError, match="ceiling"):
        budget.reserve("two", "other", 0.06)
    with pytest.raises(PendingCall):
        budget.reserve("one", "hash", 0.06)


def test_completed_call_replays_but_changed_input_is_refused(tmp_path):
    budget = Budget(tmp_path, ceiling=0.1)
    budget.reserve("one", "hash", 0.06)
    budget.finish("one", cost=0.01, unknown=False)
    assert budget.reserve("one", "hash", 0.06) is False
    assert budget.spent() == pytest.approx(0.01)
    with pytest.raises(ValueError, match="changed"):
        budget.reserve("one", "changed", 0.06)


def test_unknown_bill_keeps_reservation(tmp_path):
    budget = Budget(tmp_path, ceiling=0.1)
    budget.reserve("one", "hash", 0.06)
    budget.finish("one", cost=None, unknown=True)
    assert budget.spent() == pytest.approx(0.06)
    with pytest.raises(PendingCall):
        budget.reserve("one", "hash", 0.06)


@pytest.mark.parametrize("cost", [None, -0.1, float("nan"), float("inf"), True])
def test_invalid_reported_cost_cannot_release_reservation(tmp_path, cost):
    budget = Budget(tmp_path, ceiling=0.1)
    budget.reserve("one", "hash", 0.06)
    with pytest.raises(ValueError, match="cost"):
        budget.finish("one", cost=cost, unknown=False)
    assert budget.spent() == pytest.approx(0.06)
