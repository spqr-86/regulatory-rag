"""Rebuild parent all/rule analysis from labelled snapshot chunks, entirely offline."""

from __future__ import annotations

# ANCHOR: read-only snapshot + retrieval labels + bound sidecar → analysis.md/JSON.
# One labelled question is one input batch. Counts precede sanitizing/pack budgets;
# no model, embedding, Chroma client, runtime settings, dotenv or LangSmith imports.
import argparse
import hashlib
import json
import socket
import sqlite3
import sys
from collections import Counter, defaultdict, deque
from dataclasses import asdict, dataclass
from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.indexing.parent_context import (  # noqa: E402
    ParentSidecar,
    ParentStats,
    replace_from_sidecar,
    snapshot_hash,
)
from src.indexing.parent_rule import rule_decision  # noqa: E402
from src.v7.context_format import format_generation_context  # noqa: E402


class Label(BaseModel):
    model_config = ConfigDict(extra="ignore", strict=True)
    question: str = Field(min_length=1)
    relevant_chunk_ids: list[str]


@dataclass
class ModeTotals:
    selected: int = 0
    emitted_parents: int = 0
    children: int = 0
    deduplicated: int = 0
    truncated: int = 0
    output_passages: int = 0
    body_chars: int = 0
    formatted_chars: int = 0


@dataclass(frozen=True)
class PassageDecision:
    source: str
    chunk_id: str
    child: str
    parent: str | None
    replace: bool
    reason: str


def load_cases(snapshot: Path, labels: Path) -> list[list[dict]]:
    """Read only chunk text/metadata, preserving label order within each question.

    Missing/ambiguous chunk IDs are fatal, never excluded from denominators.
    Repeated IDs in one question are counted once; cross-question repeats remain.
    """
    records = [
        Label.model_validate_json(line)
        for line in labels.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    if not records:
        raise ValueError("Empty label file")
    needed = {cid for record in records for cid in record.relevant_chunk_ids}
    rows = defaultdict(dict)
    with sqlite3.connect(
        f"{(snapshot / 'chroma.sqlite3').resolve().as_uri()}?mode=ro", uri=True
    ) as con:
        for i, key, text, integer in con.execute(
            "select id,key,string_value,int_value from embedding_metadata"
        ):
            # Structural signals and formatted headings use text/integer metadata.
            value = text if text is not None else integer
            rows[i][key] = value
    passages = {}
    for meta in rows.values():
        cid = f"{meta.get('source')}#{meta.get('chunk_id')}"
        if cid not in needed:
            continue
        if cid in passages:
            raise ValueError(f"Ambiguous chunk ID: {cid}")
        if not isinstance(meta.get("chroma:document"), str):
            raise ValueError(f"Missing chunk text: {cid}")
        body = meta.pop("chroma:document")
        passages[cid] = {"chunk_id": meta["chunk_id"], "text": body, "metadata": meta}
    missing = needed - passages.keys()
    if missing:
        raise ValueError(f"Missing labelled chunks ({len(missing)}): {sorted(missing)}")
    return [
        [passages[cid] for cid in dict.fromkeys(r.relevant_chunk_ids)] for r in records
    ]


def analyze_cases(
    cases: list[list[dict]], sidecar: ParentSidecar
) -> tuple[dict, list[PassageDecision]]:
    totals = {mode: ModeTotals() for mode in ("all", "rule")}
    decisions = []
    for passages in cases:
        for passage in passages:
            meta = passage["metadata"]
            source, cid = meta["source"], str(passage["chunk_id"])
            entry = sidecar.entries.get(source, {}).get(cid)
            decision = (
                rule_decision(entry.rule, meta, passage["text"], len(entry.text))
                if entry
                else None
            )
            decisions.append(
                PassageDecision(
                    source,
                    cid,
                    passage["text"],
                    entry.text if entry else None,
                    decision.replace if decision else False,
                    decision.reason if decision else "no_parent",
                )
            )
        for mode, total in totals.items():
            stats = ParentStats()
            output = replace_from_sidecar(passages, sidecar, mode=mode, stats=stats)
            total.selected += stats.replaced + stats.deduplicated
            total.emitted_parents += stats.replaced
            total.children += stats.children
            total.deduplicated += stats.deduplicated
            total.truncated += stats.truncated
            total.output_passages += len(output)
            total.body_chars += sum(len(p["text"]) for p in output)
            total.formatted_chars += len(format_generation_context(output))
    input_passages = sum(map(len, cases))
    input_chars = sum(len(p["text"]) for case in cases for p in case)
    summary = {
        "questions": len(cases),
        "nonempty_questions": sum(bool(case) for case in cases),
        "input_passages": input_passages,
        "unique_chunks": len({(d.source, d.chunk_id) for d in decisions}),
        "input_body_chars": input_chars,
        "input_formatted_chars": sum(
            len(format_generation_context(case)) for case in cases
        ),
    }
    for mode, total in totals.items():
        assert total.selected + total.children == input_passages
        summary[mode] = {
            **asdict(total),
            "replacement_fraction": (
                total.selected / input_passages if input_passages else 0.0
            ),
        }
    summary["rule_reasons"] = dict(sorted(Counter(d.reason for d in decisions).items()))
    return summary, decisions


def diverse_examples(
    decisions: list[PassageDecision], replace: bool, count: int = 10
) -> list[PassageDecision]:
    groups = defaultdict(deque)
    seen = set()
    for decision in decisions:
        key = decision.source, decision.chunk_id
        if decision.replace == replace and key not in seen:
            seen.add(key)
            groups[(decision.reason, decision.source)].append(decision)
    by_reason = defaultdict(deque)
    for (reason, _source), group in sorted(groups.items()):
        by_reason[reason].append(group)
    result = []
    while len(result) < count and any(by_reason.values()):
        for sources in by_reason.values():
            if sources and len(result) < count:
                group = sources.popleft()
                result.append(group.popleft())
                if group:
                    sources.append(group)
    return result


def render_report(
    summary: dict, decisions: list[PassageDecision], provenance: dict
) -> str:
    all_mode, rule = summary["all"], summary["rule"]
    reduction = (
        (1 - rule["body_chars"] / all_mode["body_chars"]) * 100
        if all_mode["body_chars"]
        else 0
    )
    lines = [
        "# Родитель по правилу: офлайн-анализ, 18.10.2026",
        "",
        "Вход — чанки из эталонной retrieval-разметки **до подстановки**. "
        "Сохранённый on3 (`build-8cs1plb3`) содержит уже подменённые/упакованные контексты "
        "и относится к другому снимку; для воспроизведения входов активного снимка не использован.",
        "",
        f"Снимок: `{provenance['snapshot']}`; logical SHA-256 `{provenance['snapshot_sha256']}`.",
        f"Разметка: `{provenance['labels']}`; SHA-256 `{provenance['labels_sha256']}`.",
        f"Sidecar: `{provenance['sidecar']}`; SHA-256 `{provenance['sidecar_sha256']}`.",
        f"В sidecar {summary['sidecar_entries']} соответствия, {summary['sidecar_sources']} источников; "
        f"признаки по всем соответствиям: `{summary['sidecar_evidence']}`.",
        "",
        f"В разметке {summary['questions']} вопросов, {summary['nonempty_questions']} с непустыми метками. "
        f"Всего {summary['input_passages']} вхождений пассажей, {summary['unique_chunks']} уникальных чанков. "
        "Один вопрос — один пакет входов; порядок соответствует меткам. "
        "Повтор ID внутри вопроса удаляется, повтор между вопросами учитывается. "
        "Отсутствующий или неоднозначный ID останавливает анализ; скрытого исключения строк нет.",
        "",
        "## Объём на стадии подстановки",
        "",
        "| Показатель | all | rule |",
        "|---|---:|---:|",
        f"| Входных пассажей (знаменатель) | {summary['input_passages']} | {summary['input_passages']} |",
        f"| Выбрано для замены, до дедупликации | {all_mode['selected']} | {rule['selected']} |",
        f"| Доля выбранных для замены | {all_mode['replacement_fraction']:.2%} | {rule['replacement_fraction']:.2%} |",
    ]
    for label, key in [
        ("Выдано родительских окон", "emitted_parents"),
        ("Поглощено дедупликацией", "deduplicated"),
        ("Оставлено детей", "children"),
        ("Всего выходных пассажей", "output_passages"),
        ("Знаки тел после подстановки и дедупликации", "body_chars"),
        ("Знаки с заголовками format_generation_context", "formatted_chars"),
        ("Усечённых окон (сборка/runtime)", "truncated"),
    ]:
        lines.append(f"| {label} | {all_mode[key]} | {rule[key]} |")
    lines += [
        "",
        f"Исходные тела: {summary['input_body_chars']} знаков; с заголовками: {summary['input_formatted_chars']}. "
        f"Тела rule короче all на {reduction:.2f}%.",
        "",
        "Размер измерен **после замены и дедупликации, до sanitize и лимитов pack_context**. "
        "Использована та же чистая функция замены, что и в pack_context. "
        "Оценки score не восстанавливаются (для форматирования заголовков используется LOW). "
        "Это анализ релевантных чанков, а не настоящий retrieval/expansion: ранжирование, "
        "нерелевантные кандидаты и частоты production-входов здесь не представлены. "
        "Вопросы без меток дают ноль входов, это не оценка отказов системы.",
        "",
        "## Правило и ограничения",
        "",
        "Признаки вычисляются при сборке sidecar из структуры source_docs и точного лексического "
        "выравнивания ребёнка с нормой/ограниченным окном. Runtime проверяет только метаданные и "
        "sidecar; SHA-256 текста и разрешённых метаданных связывает признаки с исходным входом.",
        "",
        "- `missing_list_intro`: ребёнок содержит часть перечня, но не вводный абзац с двоеточием; окно его возвращает.",
        "- `list_boundary`: вводная часть есть, конец перечня отсутствует; окно вмещает перечень целиком.",
        "- `missing_table_header`: строка таблицы без заголовка; окно возвращает заголовок Markdown-таблицы.",
        "- `missing_sentence_start`: ребёнок начинается со строчной буквы внутри абзаца нормы; "
        "окно возвращает начало этого абзаца.",
        "- Точное положение неоднозначно, окно теряет ребёнка, контекст не восстановлен, "
        "сниженный runtime-лимит режет окно, признаки устарели или отсутствуют → ребёнок остаётся.",
        "",
        "Проверка сохранения ребёнка лексическая: игнорирует оформление и пунктуацию. "
        "Самостоятельность по смыслу не оценивается. Обнаруживаются списки с маркерами `а)`/`1)` "
        "и явной вводной частью; распавшиеся PDF-таблицы без распознанного заголовка сохраняются. "
        "Окно с восстановленной вводной частью всё ещё может быть усечённым: это отражено в счётчике, "
        "полнота нормы не гарантируется.",
        "",
        "Причины решений (вхождения):",
        "",
    ]
    lines += [
        f"- `{reason}`: {count}." for reason, count in summary["rule_reasons"].items()
    ]
    lines += [
        "",
        "`child_not_preserved` означает, что точное включение ребёнка не подтверждено; "
        "это не доказательство потери текста во всех таких окнах. "
        "На этой выборке нет срабатываний `missing_table_header`: проверка таблиц здесь не даёт оценки покрытия.",
    ]
    for replace, title in [(True, "10 замен"), (False, "10 отказов от замены")]:
        examples = diverse_examples(decisions, replace)
        lines += [
            "",
            f"## {title}",
            "",
            "Примеры выбраны детерминированно с чередованием причин и источников; тексты детей приведены целиком.",
        ]
        for i, example in enumerate(examples, 1):
            lines += [
                "",
                f"### {i}. {example.source}#{example.chunk_id} — {example.reason}",
                "",
                f"Ребёнок: {len(example.child)} знаков; окно: {len(example.parent) if example.parent else 0}.",
                "",
                *["> " + line for line in example.child.splitlines()],
            ]
            if replace:
                lines += [
                    "",
                    "Начало окна:",
                    "",
                    *["> " + line for line in example.parent[:600].splitlines()],
                ]
    lines += [
        "",
        "## Воспроизведение и открытые вопросы",
        "",
        "```bash",
        provenance["command"],
        "```",
        "",
        "Результат зависит от указанных версий снимка, разметки и sidecar; их хеши проверены. "
        "Платных вызовов и чтения .env нет, SQLite открыт mode=ro. Дефолты режима не менялись: "
        "`V7_PARENT_CONTEXT_ENABLE=false`, `V7_PARENT_CONTEXT_MODE=all`. Для rule с внешним sidecar: "
        "`V7_PARENT_CONTEXT_ENABLE=true V7_PARENT_CONTEXT_MODE=rule "
        f"V7_PARENT_SIDECAR_PATH={provenance['sidecar']}`.",
        "",
        "Открыто: ручная разметка обрывков и проверка precision/recall эвристики; "
        "покрытие PDF-таблиц; сохранение исходных ranked/expanded входов pack_context; "
        "сравнение off/all/rule на одних 82 verified-кейсах после калибровки судей. "
        "Этот анализ не измеряет correctness, полноту нормативных ссылок, latency или цену API; "
        "сокращение символов не доказывает улучшение качества и не равно экономии денег.",
        "",
    ]
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--snapshot", type=Path, required=True)
    parser.add_argument("--labels", type=Path, required=True)
    parser.add_argument("--sidecar", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()

    def offline(*args, **kwargs):
        raise RuntimeError("Network is disabled during parent rule analysis")

    socket.socket = offline
    socket.create_connection = offline
    digest = snapshot_hash(args.snapshot)
    sidecar_bytes = args.sidecar.read_bytes()
    sidecar = ParentSidecar.model_validate_json(sidecar_bytes)
    if (
        sidecar.version != 2
        or sidecar.snapshot_sha256 != digest
        or any(
            entry.snapshot_sha256 != digest
            for entries in sidecar.entries.values()
            for entry in entries.values()
        )
    ):
        raise ValueError("Sidecar snapshot/version mismatch")
    labels_hash = hashlib.sha256(args.labels.read_bytes()).hexdigest()
    cases = load_cases(args.snapshot, args.labels)
    summary, decisions = analyze_cases(cases, sidecar)
    summary["sidecar_sources"] = len(sidecar.entries)
    summary["sidecar_entries"] = sum(
        len(entries) for entries in sidecar.entries.values()
    )
    summary["sidecar_evidence"] = dict(
        sorted(
            Counter(
                field
                for entries in sidecar.entries.values()
                for entry in entries.values()
                if entry.rule is not None
                for field in (
                    "preserves_child",
                    "missing_list_intro",
                    "missing_table_header",
                    "list_boundary",
                    "missing_sentence_start",
                )
                if getattr(entry.rule, field)
            ).items()
        )
    )
    if (
        snapshot_hash(args.snapshot) != digest
        or hashlib.sha256(args.labels.read_bytes()).hexdigest() != labels_hash
    ):
        raise RuntimeError("Snapshot/labels changed during analysis")
    import shlex

    provenance = {
        "snapshot": str(args.snapshot),
        "snapshot_sha256": digest,
        "labels": str(args.labels),
        "labels_sha256": labels_hash,
        "sidecar": str(args.sidecar),
        "sidecar_sha256": hashlib.sha256(sidecar_bytes).hexdigest(),
        "command": "python scripts/analyze_parent_rule.py "
        + " ".join(shlex.quote(x) for x in sys.argv[1:]),
    }
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "analysis.md").write_text(
        render_report(summary, decisions, provenance), encoding="utf-8"
    )
    result = {"provenance": provenance, **summary}
    (args.output_dir / "analysis.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(summary, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
