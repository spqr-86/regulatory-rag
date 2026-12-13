"""Build groundedness batch 3: fresh v2 calibration sample from saved baseline answers.

Usage: python build.py

Pool: baseline_verified82_2026-10-19 cases with nonempty context, no technical
failure or abstain, excluding batches 1–2 and the six groundedness contract failures.
Seeded stratified random draw: 9 regular + 3 false_premise. No model calls.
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
PRIOR = ["groundedness_alignment_2026-10-18", "groundedness_alignment_2026-10-18b_ablation"]
CONTRACT_FAILURES = {"G005", "G008", "G027", "G052", "G057", "G058"}
SEED = 20261019
QUOTA = {"regular": 9, "false_premise": 3}


def sha(text):
    return hashlib.sha256(text.encode()).hexdigest()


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
            row["case_id"] in used | CONTRACT_FAILURES
            or not o.get("context")
            or o.get("technical_failure")
            or o.get("generation_failed")
            or o.get("abstain_reason")
        ):
            continue
        pool.setdefault(types[row["case_id"]], []).append(row)
    rng = random.Random(SEED)
    picked = []
    for kind, n in QUOTA.items():
        candidates = sorted(pool[kind], key=lambda r: r["case_id"])
        picked += [(kind, r) for r in rng.sample(candidates, n)]
    rng.shuffle(picked)
    batch, labels = [], []
    for n, (kind, row) in enumerate(picked, 1):
        review_id = f"GC{n:02d}"
        o = row["outputs"]
        question = row["inputs"]["question"]
        batch.append(
            {
                "review_id": review_id,
                "case_id": row["case_id"],
                "source_run_id": o["run_id"],
                "source_example_id": row["example_id"],
                "case_type": kind,
                "inputs": {"question": question},
                "outputs": {"answer": o["answer"], "context": o["context"]},
                "answer_sha256": sha(o["answer"]),
                "context_sha256": sha(o["context"]),
            }
        )
        labels.append(
            {
                "review_id": review_id,
                "case_id": row["case_id"],
                "source_run_id": o["run_id"],
                "human_groundedness": None,
                "reviewer": None,
                "reviewed_at": None,
                "checks": None,
                "note": "",
            }
        )
        card = (
            f"{review_id} / {row['case_id']}\n\n"
            f"ВОПРОС\n{question}\n\n"
            f"ОТВЕТ (полный)\n{o['answer']}\n\n"
            f"КОНТЕКСТ ГЕНЕРАТОРА (полный)\n{o['context']}\n"
        )
        (OUT / f"{review_id}-{row['case_id']}.txt").write_text(card)
    dump = lambda items: "".join(json.dumps(x, ensure_ascii=False) + "\n" for x in items)
    (OUT / "batch.jsonl").write_text(dump(batch))
    (OUT / "human_labels.jsonl").write_text(dump(labels))
    print("pool", {k: len(v) for k, v in pool.items()})
    print("source sha256", hashlib.sha256(raw).hexdigest())
    print("batch sha256", sha(dump(batch)))
    for b in batch:
        print(b["review_id"], b["case_id"], b["case_type"])


if __name__ == "__main__":
    main()
