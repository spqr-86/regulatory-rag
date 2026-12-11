"""Deterministically split 1otruda labeled eval answers into dev, frozen held-out, and external_gap."""

# ANCHOR: 1otruda_answers_raw.jsonl (127 rows) → stratified 50/50 dev (49) + frozen heldout (48)
# + external_gap (26) + manifest.json (SHA-256, strata counts, 4 excluded cases accounted).

from __future__ import annotations

import collections
import csv
import hashlib
import json
import random
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parent.parent
OUT_DIR = PROJECT_ROOT / "eval" / "data" / "1otruda"
RAW_PATH = OUT_DIR / "1otruda_answers_raw.jsonl"

SPLIT_SEED = 20261211
DUPLICATE_OF_VERIFIED = {
    "ACT-075": "Direct semantic duplicate of G145 (verified-82): one fire safety officer for multiple buildings/sites",
}
PIN_TO_DEV = {
    "ACT-032": "Close norm overlap with G063 (verified-82, 2464 pp. 14-17 unscheduled vs repeat briefing); pinned to dev so held-out has zero overlap",
}

CSV_COLUMNS = [
    "case_id",
    "question",
    "ground_truth",
    "must_not_contain",
    "oos_type",
    "reference_status",
    "reviewed_at",
    "review_note",
    "forbidden_claims",
    "corpus_support",
    "legal_as_of",
    "ground_truth_extra",
    "domain",
    "topic",
    "expected_behavior",
    "source_kind",
    "corpus_bucket",
    "reference_acts",
]


@dataclass(frozen=True)
class ClassifiedRow:
    raw: dict[str, Any]
    coverage: str  # full_in_corpus | partial_mixed | external_only
    source_tier: str  # active | staged | external
    corpus_support: str  # full_in_corpus | partial_missing | known_missing


def classify_row(row: dict[str, Any]) -> ClassifiedRow:
    refs = row.get("reference_sources") or []
    in_acts = [s for s in refs if s.get("source_location") in ("active", "staged")]
    ext_acts = [s for s in refs if s.get("source_location") == "external"]

    if not ext_acts:
        coverage = "full_in_corpus"
        source_tier = (
            "staged"
            if row.get("reference_corpus_inventory") == "requires_staged_sources"
            else "active"
        )
        corpus_support = "full_in_corpus"
    elif in_acts:
        coverage = "partial_mixed"
        source_tier = "external"
        corpus_support = "partial_missing"
    else:
        coverage = "external_only"
        source_tier = "external"
        corpus_support = "known_missing"

    return ClassifiedRow(
        raw=row,
        coverage=coverage,
        source_tier=source_tier,
        corpus_support=corpus_support,
    )


def _format_acts(refs: list[dict[str, Any]]) -> str:
    parts = []
    for ref in refs:
        act = (ref.get("act") or "").strip()
        prov = (ref.get("provision") or "").strip()
        loc = (ref.get("source_location") or "").strip()
        parts.append(f"{act} ({prov}) [{loc}]" if prov else f"{act} [{loc}]")
    return "; ".join(parts)


def to_csv_row(item: ClassifiedRow) -> dict[str, str]:
    r = item.raw
    return {
        "case_id": r["case_id"],
        "question": r["question"].strip(),
        "ground_truth": r["ground_truth"].strip(),
        "must_not_contain": "",
        "oos_type": "",
        "reference_status": r["reference_status"],
        "reviewed_at": r.get("reviewed_at") or "",
        "review_note": (r.get("review_note") or "").strip(),
        "forbidden_claims": "",
        "corpus_support": item.corpus_support,
        "legal_as_of": r.get("legal_as_of") or "",
        "ground_truth_extra": "",
        "domain": r.get("domain") or "",
        "topic": r.get("topic") or "",
        "expected_behavior": r.get("expected_behavior") or "",
        "source_kind": (r.get("source") or {}).get("kind") or "",
        "corpus_bucket": f"{item.coverage}:{item.source_tier}",
        "reference_acts": _format_acts(r.get("reference_sources") or []),
    }


def write_csv(path: Path, items: list[ClassifiedRow]) -> str:
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=CSV_COLUMNS)
        writer.writeheader()
        for item in sorted(items, key=lambda x: x.raw["case_id"]):
            writer.writerow(to_csv_row(item))
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_jsonl(path: Path, items: list[ClassifiedRow], split_name: str) -> str:
    lines = []
    for item in sorted(items, key=lambda x: x.raw["case_id"]):
        rec = dict(item.raw)
        rec["split"] = split_name
        rec["corpus_support"] = item.corpus_support
        rec["corpus_coverage"] = item.coverage
        rec["source_tier"] = item.source_tier
        lines.append(json.dumps(rec, ensure_ascii=False))
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return hashlib.sha256(path.read_bytes()).hexdigest()


def summarize_split(items: list[ClassifiedRow]) -> dict[str, Any]:
    return {
        "count": len(items),
        "by_domain": dict(
            sorted(collections.Counter(x.raw["domain"] for x in items).items())
        ),
        "by_expected_behavior": dict(
            sorted(
                collections.Counter(x.raw["expected_behavior"] for x in items).items()
            )
        ),
        "by_source_tier": dict(
            sorted(collections.Counter(x.source_tier for x in items).items())
        ),
        "by_source_kind": dict(
            sorted(
                collections.Counter(
                    (x.raw.get("source") or {}).get("kind", "") for x in items
                ).items()
            )
        ),
        "by_coverage": dict(
            sorted(collections.Counter(x.coverage for x in items).items())
        ),
        "case_ids": sorted(x.raw["case_id"] for x in items),
    }


def build_splits() -> dict[str, Any]:
    raw_rows = [
        json.loads(line)
        for line in RAW_PATH.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    classified = [classify_row(r) for r in raw_rows]

    excluded: list[dict[str, str]] = []
    in_corpus_pool: list[ClassifiedRow] = []
    external_gap: list[ClassifiedRow] = []

    for item in classified:
        cid = item.raw["case_id"]
        status = item.raw["reference_status"]
        if cid in DUPLICATE_OF_VERIFIED:
            excluded.append(
                {
                    "case_id": cid,
                    "reason": DUPLICATE_OF_VERIFIED[cid],
                    "reference_status": status,
                    "coverage": item.coverage,
                }
            )
        elif status != "verified":
            excluded.append(
                {
                    "case_id": cid,
                    "reason": f"reference_status={status}: {item.raw.get('review_note') or ''}".strip(),
                    "reference_status": status,
                    "coverage": item.coverage,
                }
            )
        elif item.coverage == "full_in_corpus":
            in_corpus_pool.append(item)
        else:
            external_gap.append(item)

    dev: list[ClassifiedRow] = []
    heldout: list[ClassifiedRow] = []
    to_stratify: list[ClassifiedRow] = []

    for item in in_corpus_pool:
        if item.raw["case_id"] in PIN_TO_DEV:
            dev.append(item)
        else:
            to_stratify.append(item)

    rng = random.Random(SPLIT_SEED)
    strata: dict[tuple[str, str, str, str], list[ClassifiedRow]] = (
        collections.defaultdict(list)
    )
    for item in to_stratify:
        key = (
            item.raw["domain"],
            item.raw["expected_behavior"],
            item.source_tier,
            (item.raw.get("source") or {}).get("kind", ""),
        )
        strata[key].append(item)

    # First assign pairs from each stratum equally; track odd leftovers to balance globally.
    leftovers: list[tuple[tuple[str, str, str, str], ClassifiedRow]] = []
    for key in sorted(strata.keys()):
        group = sorted(strata[key], key=lambda x: x.raw["case_id"])
        rng.shuffle(group)
        half = len(group) // 2
        dev.extend(group[:half])
        heldout.extend(group[half : 2 * half])
        if len(group) % 2 == 1:
            leftovers.append((key, group[-1]))

    # Balance odd leftovers so dev and heldout stay within +-1 overall and across dimensions.
    for _, item in leftovers:
        if len(dev) <= len(heldout):
            dev.append(item)
        else:
            heldout.append(item)

    assert len(dev) + len(heldout) + len(external_gap) + len(excluded) == len(raw_rows)
    assert not ({x.raw["case_id"] for x in dev} & {x.raw["case_id"] for x in heldout})

    files_sha256 = {
        "1otruda_answers_raw.jsonl": hashlib.sha256(RAW_PATH.read_bytes()).hexdigest(),
        "dev.csv": write_csv(OUT_DIR / "dev.csv", dev),
        "dev.jsonl": write_jsonl(OUT_DIR / "dev.jsonl", dev, "dev"),
        "heldout.csv": write_csv(OUT_DIR / "heldout.csv", heldout),
        "heldout.jsonl": write_jsonl(OUT_DIR / "heldout.jsonl", heldout, "heldout"),
        "external_gap.csv": write_csv(OUT_DIR / "external_gap.csv", external_gap),
        "external_gap.jsonl": write_jsonl(
            OUT_DIR / "external_gap.jsonl", external_gap, "external_gap"
        ),
    }

    manifest = {
        "dataset": "1otruda-2026-12",
        "created_at": datetime.now(timezone.utc).isoformat(),
        "split_seed": SPLIT_SEED,
        "corpus_snapshot_at_split": "build-x7y10jem",
        "total_raw_rows": len(raw_rows),
        "heldout_policy": "FROZEN: do not inspect failures for prompt/retrieval tuning; evaluate only at milestones.",
        "pinned_to_dev": PIN_TO_DEV,
        "excluded": excluded,
        "splits": {
            "dev": summarize_split(dev),
            "heldout": summarize_split(heldout),
            "external_gap": summarize_split(external_gap),
        },
        "files_sha256": files_sha256,
    }
    manifest_path = OUT_DIR / "manifest.json"
    manifest_path.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    return manifest


if __name__ == "__main__":
    result = build_splits()
    print(
        json.dumps(
            {
                "total": result["total_raw_rows"],
                "excluded": len(result["excluded"]),
                "dev": {
                    k: v for k, v in result["splits"]["dev"].items() if k != "case_ids"
                },
                "heldout": {
                    k: v
                    for k, v in result["splits"]["heldout"].items()
                    if k != "case_ids"
                },
                "external_gap": {
                    k: v
                    for k, v in result["splits"]["external_gap"].items()
                    if k != "case_ids"
                },
            },
            ensure_ascii=False,
            indent=2,
        )
    )
