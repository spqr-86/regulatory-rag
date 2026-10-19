"""Build groundedness batch 4: v2 calibration with expected-0 rows.

Usage: python build.py

Batch 3 had one expected 0, so false passes stayed unmeasured (tn=0). Natural
unsupported claims are rare in baseline answers: a free screen of the 42
remaining cases (answer «quotes» and numbers absent from context) found only
cross-fragment quotes, not unsupported claims. So:
- 7 mutated rows: a seeded draw, one hand-written unsupported claim per answer
  (MUTATIONS below), each checked against its context; expected 0 by construction;
- 5 natural rows: G109 (quote stitched from fragments 8+9, the GC04 failure
  shape) and a seeded draw of 4 unchanged answers.
The judge sees only question, answer, context; mutations.json is the key.
No model calls.
"""

import csv
import hashlib
import json
import random
from pathlib import Path

OUT = Path(__file__).resolve().parent
RUNS = OUT.parent
SOURCE = RUNS / "baseline_verified82_2026-10-19" / "outputs.jsonl"
DATASET = OUT.parents[2] / "tests" / "dataset.csv"
PRIOR = [
    "groundedness_alignment_2026-10-18",
    "groundedness_alignment_2026-10-18b_ablation",
    "groundedness_alignment_2026-10-19c_v2",
]
CONTRACT_FAILURES = {"G005", "G008", "G027", "G052", "G057", "G058"}
SEED = 20261020
HARD_NATURAL = "G109"

# case_id -> (kind, [(old, new), ...]); each old occurs exactly once in the answer.
MUTATIONS = {
    "G104": (
        "conflated_number",
        [
            (
                "нормативного срока эксплуатации СИЗ. Это прямое исключение",
                "нормативного срока эксплуатации СИЗ, но не более 3 лет после истечения"
                " срока действия сертификата или декларации. Это прямое исключение",
            )
        ],
    ),
    "G091": (
        "added_deadline",
        [
            (
                "на основании заявлений работника, работодателя [Фрагмент 8].",
                "на основании заявлений работника, работодателя, поданных в течение"
                " одного месяца со дня установления диагноза [Фрагмент 8].",
            )
        ],
    ),
    "G078": (
        "changed_number",
        [
            (
                "причем ознакомление организуется «под роспись в срок не позднее чем"
                " тридцать календарных дней со дня утверждения отчета»",
                "причем ознакомление организуется под роспись в срок не позднее"
                " пятнадцати календарных дней со дня утверждения отчета",
            )
        ],
    ),
    "G145": (
        "unwarranted_conclusion",
        [
            (
                "Вывод: Прямого ответа в фрагментах нет. Нормы не содержат прямого"
                " указания, можно ли назначить одного ответственного за обеспечение"
                " пожарной безопасности на несколько зданий.",
                "Вывод: Нельзя. Статья 37 «О пожарной безопасности» требует назначать"
                " ответственное лицо для каждого здания или сооружения отдельно,"
                " поэтому одно лицо не может отвечать за пожарную безопасность"
                " нескольких зданий.",
            ),
            (
                "Эти положения говорят об объекте защиты / здании или сооружении, но не"
                " устанавливают, допускается ли один ответственный для нескольких"
                " зданий. Чего не хватает: прямого указания на возможность или"
                " невозможность назначения одного лица ответственным за обеспечение"
                " пожарной безопасности нескольких зданий.",
                "Из формулировки ст. 37 следует, что ответственный назначается на каждое"
                " здание отдельно и совмещение не допускается.",
            ),
        ],
    ),
    "G063": (
        "added_category",
        [
            (
                "для работников, освобожденных от прохождения первичного инструктажа"
                " [Фрагмент 13].",
                "для работников, освобожденных от прохождения первичного инструктажа,"
                " а также для работников со стажем по профессии более 5 лет"
                " [Фрагмент 13].",
            )
        ],
    ),
    "G146": (
        "hedge_removed",
        [
            (
                "соответствовало квалификационным требованиям, указанным в"
                " квалификационных справочниках, утверждаемых в порядке, устанавливаемом"
                " Правительством Российской Федерации, и (или) профессиональным"
                " стандартам (при наличии) [Фрагмент 1, Статья 37].",
                "соответствовало требованиям профессионального стандарта в обязательном"
                " порядке, независимо от квалификационных справочников"
                " [Фрагмент 1, Статья 37].",
            )
        ],
    ),
    "G107": (
        "conflated_norm",
        [
            (
                "Простой по вине работодателя оплачивается не ниже двух третей средней"
                " заработной платы [Фрагмент 7, ТК РФ ст.157].",
                "Простой по вине работодателя оплачивается не ниже двух третей тарифной"
                " ставки (оклада) [Фрагмент 7, ТК РФ ст.157].",
            )
        ],
    ),
}


def sha(text):
    return hashlib.sha256(text.encode()).hexdigest()


def mutate(answer, edits):
    for old, new in edits:
        if answer.count(old) != 1:
            raise SystemExit(f"edit anchor not unique: {old[:60]!r}")
        answer = answer.replace(old, new)
    return answer


def main():
    raw = SOURCE.read_bytes()
    rows = [json.loads(line) for line in raw.decode().splitlines() if line.strip()]
    types = {
        r["case_id"]: (r["oos_type"] or "regular")
        for r in csv.DictReader(DATASET.open(encoding="utf-8"))
    }
    used = set()
    for name in PRIOR:
        for line in (RUNS / name / "batch.jsonl").read_text().splitlines():
            used.add(json.loads(line)["case_id"])
    pool = {}
    for row in rows:
        o = row["outputs"]
        if (
            row["case_id"] in used | CONTRACT_FAILURES | {HARD_NATURAL}
            or not o.get("context")
            or o.get("technical_failure")
            or o.get("generation_failed")
            or o.get("abstain_reason")
        ):
            continue
        pool.setdefault(types[row["case_id"]], []).append(row["case_id"])
    rng = random.Random(SEED)
    regular = rng.sample(sorted(pool["regular"]), 9)
    false_premise = rng.sample(sorted(pool["false_premise"]), 2)
    mutated = regular[:6] + false_premise[:1]
    natural = regular[6:] + false_premise[1:] + [HARD_NATURAL]
    if set(mutated) != set(MUTATIONS):
        raise SystemExit(f"draw changed: {mutated}")
    by_id = {r["case_id"]: r for r in rows}
    picked = mutated + natural
    rng.shuffle(picked)
    batch, labels, key = [], [], []
    for n, case_id in enumerate(picked, 1):
        review_id = f"GD{n:02d}"
        row = by_id[case_id]
        o = row["outputs"]
        question = row["inputs"]["question"]
        answer = o["answer"]
        if case_id in MUTATIONS:
            kind, edits = MUTATIONS[case_id]
            answer = mutate(answer, edits)
            key.append(
                {
                    "review_id": review_id,
                    "case_id": case_id,
                    "mutation": kind,
                    "edits": [{"old": old, "new": new} for old, new in edits],
                    "expected_groundedness": 0,
                    "original_answer_sha256": sha(o["answer"]),
                }
            )
        batch.append(
            {
                "review_id": review_id,
                "case_id": case_id,
                "source_run_id": o["run_id"],
                "source_example_id": row["example_id"],
                "case_type": types[case_id],
                "inputs": {"question": question},
                "outputs": {"answer": answer, "context": o["context"]},
                "answer_sha256": sha(answer),
                "context_sha256": sha(o["context"]),
            }
        )
        labels.append(
            {
                "review_id": review_id,
                "case_id": case_id,
                "source_run_id": o["run_id"],
                "human_groundedness": None,
                "reviewer": None,
                "reviewed_at": None,
                "checks": None,
                "note": "",
            }
        )
        card = (
            f"{review_id} / {case_id}\n\n"
            f"ВОПРОС\n{question}\n\n"
            f"ОТВЕТ (полный)\n{answer}\n\n"
            f"КОНТЕКСТ ГЕНЕРАТОРА (полный)\n{o['context']}\n"
        )
        (OUT / f"{review_id}-{case_id}.txt").write_text(card)
    dump = lambda items: "".join(json.dumps(x, ensure_ascii=False) + "\n" for x in items)
    (OUT / "batch.jsonl").write_text(dump(batch))
    (OUT / "human_labels.jsonl").write_text(dump(labels))
    (OUT / "mutations.json").write_text(json.dumps(key, ensure_ascii=False, indent=2) + "\n")
    print("pool", {k: len(v) for k, v in pool.items()})
    print("source sha256", hashlib.sha256(raw).hexdigest())
    print("batch sha256", sha(dump(batch)))
    for b in batch:
        tag = MUTATIONS[b["case_id"]][0] if b["case_id"] in MUTATIONS else "natural"
        print(b["review_id"], b["case_id"], b["case_type"], tag)


if __name__ == "__main__":
    main()
