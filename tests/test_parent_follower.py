"""Next norm that explicitly qualifies the current one joins its parents (G005)."""

# ANCHOR: item 16 → item 17 («по основанию ... пункта 16 настоящих Правил»).
import pytest

from scripts.build_parent_sidecar import build_entry
from src.indexing.parents.links import referencing_follower
from src.indexing.parents.norms import Norm


def norm(number, text, ordinal, kind="item", doc="doc.md"):
    return Norm(doc, kind, number, (text,), ordinal)


BASE = norm("16", "16. Внеплановый инструктаж проводится в случаях, обусловленных:", 0)


@pytest.mark.parametrize(
    "text",
    [
        '17. Инструктаж по основанию, предусмотренному подпунктом "в" пункта 16 '
        "настоящих Правил, может не проводиться.",
        "17. Требования пунктов 15 и 16 настоящих Правил не применяются.",
        "17. Положения пункта 16 настоящего Порядка не распространяются на стажёров.",
    ],
)
def test_follower_referencing_current_item_is_linked(text):
    follower = norm("17", text, 1)
    assert referencing_follower(BASE, [BASE, follower]) == follower


@pytest.mark.parametrize(
    "text",
    [
        "17. Инструктаж проводится в объеме, указанном в локальном акте.",
        "17. В соответствии с пунктом 16 Правил, утвержденных приказом № 1, ...",
        "17. Требования пункта 16.1 настоящих Правил не применяются.",
        "17. Требования подпункта 16 настоящих Правил не применяются.",
        "17. Требования пункта 160 настоящих Правил не применяются.",
    ],
)
def test_unrelated_follower_is_not_linked(text):
    assert referencing_follower(BASE, [BASE, norm("17", text, 1)]) is None


def test_only_next_norm_of_same_kind_and_document():
    later = norm("18", "18. Положения пункта 16 настоящих Правил ...", 2)
    middle = norm("17", "17. Иное.", 1)
    assert referencing_follower(BASE, [BASE, middle, later]) is None
    other_doc = norm("17", "17. По пункту 16 настоящих Правил ...", 1, doc="x.md")
    assert referencing_follower(BASE, [BASE, other_doc]) is None
    article = norm("17", "Статья 17. По пункту 16 настоящих Правил ...", 1, "article")
    assert referencing_follower(BASE, [BASE, article]) is None


def test_articles_are_not_followed():
    nine = norm("9", "Статья 9. Подготовка.", 0, "article")
    ten = norm(
        "10", "Статья 10. В порядке статьи 9 настоящего Кодекса ...", 1, "article"
    )
    assert referencing_follower(nine, [nine, ten]) is None


def test_build_entry_appends_follower_once():
    follower = norm(
        "17", "17. По основанию пункта 16 настоящих Правил не проводится.", 1
    )
    meta = {"source": "doc.md", "chunk_id": "1", "chroma:document": BASE.text}
    entry = build_entry(meta, [BASE, follower], BASE, "snap")
    assert entry.parent_id == BASE.id
    assert [p.parent_id for p in entry.related_parents] == [follower.id]
