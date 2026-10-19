"""Offline structure evidence: incomplete lists/tables versus complete provisions."""

# ANCHOR: build-time evidence and runtime opt-in rule; no retrieval/model clients.
import hashlib

import pytest

from src.indexing.parent_rule import RuleDecision, build_rule_features, rule_decision
from src.indexing.parents.norms import Norm


def evidence(child, paragraphs, meta=None, window=None):
    norm = Norm("law", "item", "53", tuple(paragraphs), 0)
    return build_rule_features(meta or {}, child, norm, window or norm.text)


INTRO = "53. Обучению требованиям охраны труда подлежат следующие категории работников:"
ITEM = (
    "а) работодатель (руководитель организации), заместители руководителя организации, "
    "на которых приказом работодателя возложены обязанности по охране труда;"
)
LAST = "б) руководители структурных подразделений организации."


def test_list_fragment_has_missing_intro_even_when_metadata_says_text():
    features = evidence(ITEM, [INTRO, ITEM, LAST], {"element_type": "text"})
    assert features.missing_list_intro
    assert features.preserves_child
    assert features.child_sha256 == hashlib.sha256(ITEM.encode()).hexdigest()


def test_complete_numbered_provision_and_complete_list_are_not_fragments():
    text = "31. Повторный инструктаж проводится не реже одного раза в шесть месяцев."
    assert not evidence(text, [text]).missing_list_intro
    features = evidence("\n".join([INTRO, ITEM, LAST]), [INTRO, ITEM, LAST])
    assert not features.missing_list_intro
    assert not features.list_boundary


def test_list_cut_at_chunk_boundary_includes_intro_but_omits_end():
    features = evidence("\n".join([INTRO, ITEM]), [INTRO, ITEM, LAST])
    assert not features.missing_list_intro
    assert features.list_boundary


def test_table_row_needs_header_and_complete_table_does_not():
    paragraphs = ["| Категория | Срок |", "| --- | --- |", "| Работники | 3 года |"]
    features = evidence(
        paragraphs[-1], paragraphs, {"element_type": "table", "table_row_id": "1"}
    )
    assert features.missing_table_header
    assert not evidence(
        "\n".join(paragraphs), paragraphs, {"element_type": "table"}
    ).missing_table_header


@pytest.mark.parametrize("window", [ITEM, ITEM + "\n" + LAST])
def test_window_without_required_intro_cannot_fix_fragment(window):
    assert not evidence(ITEM, [INTRO, ITEM, LAST], window=window).missing_list_intro


def test_window_losing_child_and_approximate_alignment_fail_closed():
    features = evidence(ITEM + " Unrelated provision.", [INTRO, ITEM, LAST])
    assert not features.preserves_child
    assert not features.missing_list_intro


def test_bare_list_item_type_is_insufficient():
    features = evidence(
        "Самодостаточное требование.",
        ["Самодостаточное требование."],
        {"element_type": "list_item"},
    )
    assert not features.missing_list_intro
    assert not features.list_boundary


def test_heading_prefix_does_not_supply_list_intro():
    meta = {"parent_section": "VI. Обучение", "element_type": "text"}
    assert evidence(
        "VI. Обучение\n" + ITEM, [INTRO, ITEM, LAST], meta
    ).missing_list_intro


def test_continuation_of_a_list_item_is_a_fragment():
    assert evidence(ITEM[3:80], [INTRO, ITEM, LAST]).missing_list_intro


PART3 = (
    "3. В случае изменения наименования рабочего места, не повлекших за собой "
    "наступления оснований для проведения внеплановой специальной оценки условий "
    "труда, внеплановая специальная оценка условий труда может не проводиться."
)
PART4 = "4. Решение о непроведении оценки принимается комиссией. Оно оформляется протоколом."


def test_child_starting_mid_sentence_has_missing_sentence_start():
    child = PART3[PART3.index("для проведения") :]
    features = evidence(child, [PART3, PART4])
    assert features.missing_sentence_start
    decision = rule_decision(features, {}, child, len(PART3 + PART4))
    assert decision == RuleDecision(True, "missing_sentence_start")


@pytest.mark.parametrize(
    "child", [PART3, PART4, PART4[PART4.index("Оно") :]], ids=["part", "next", "sentence"]
)
def test_child_starting_at_paragraph_or_sentence_is_not_cut(child):
    assert not evidence(child, [PART3, PART4]).missing_sentence_start


def test_window_without_sentence_start_cannot_fix_cut():
    child = PART3[PART3.index("для проведения") :]
    assert not evidence(child, [PART3, PART4], window=child).missing_sentence_start


def test_list_item_missing_only_its_marker_is_not_a_cut_sentence():
    item = "8) стоимость проезда работников к месту проведения отпуска и обратно;"
    child = item[3:]
    assert not evidence(child, ["7) расходы на лечение;", item]).missing_sentence_start
