"""Compare Jev selection before or after parent expansion on frozen retrieval.

ANCHOR: fixed8 raw candidates, one independent Noul per candidate in one API request;
scores are replayable at any threshold without paying again. All and selection use
identical parent/sanitize/pack rules. No draft, dialogue history, search or embeddings.
Actions prepare/report are offline; select/generate require --paid. Production unchanged.
Expanded stage filters the exact All context and never re-expands selected units.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import importlib.resources
import json
import math
import os
from dataclasses import dataclass
from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field

from eval.jev_client import (
    JevClient,
    JevRequest,
    JevResponse,
    JevSettings,
    NoulQuestion,
)
from eval.parent_fresh_probe import FIXED8, ProviderCostCalls, _load_fixed8, _prompt
from eval.parent_react_probe import bootstrap, model_for, sha, write_json
from src.indexing.parent_context import ParentSidecar, ParentStats, replace_from_sidecar
from src.v7.context_format import format_generation_context
from src.v7.hard_gates import sanitize_for_llm
from src.v7.pack_context import passage_cost

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUT = ROOT / "eval/runs/parent_jev_openrouter_probe_2026-10-21"
EXPANDED_OUT = ROOT / "eval/runs/parent_jev_expanded_probe_2026-10-21"
DEFAULT_MODEL = "typesafe/jev-1.14"


class Candidate(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    fragment_id: int = Field(ge=1, le=30)
    source: str
    chunk_id: str
    heading: str
    text: str
    parent_complete: bool | None = None


@dataclass(frozen=True)
class SelectedContext:
    passages: list[dict]
    dropped: int
    parents: ParentStats


def policy(stage="raw") -> str:
    if stage not in ("raw", "expanded"):
        raise ValueError("Unknown selector stage")
    name = (
        "parent_jev_expanded_relevance.txt"
        if stage == "expanded"
        else "parent_jev_relevance.txt"
    )
    return importlib.resources.files("eval").joinpath("prompts/" + name).read_text()


def make_request(
    query: str, passages: list[dict], model: str, *, stage="raw"
) -> JevRequest:
    instructions = policy(stage)
    cap = 30 if stage == "expanded" else 24
    if not query.strip() or not 1 <= len(passages) <= cap:
        raise ValueError(f"A query and 1–{cap} candidate passages are required")
    questions = {}
    for index, passage in enumerate(passages, 1):
        metadata = passage.get("metadata") or {}
        candidate = Candidate(
            fragment_id=index,
            source=metadata.get("source", ""),
            chunk_id=str(passage.get("chunk_id", metadata.get("chunk_id", ""))),
            heading=(
                (metadata.get("parent_id") or metadata.get("heading_path", ""))
                if stage == "expanded"
                else metadata.get("heading_path", "")
            ),
            text=sanitize_for_llm(passage.get("text", "")),
            parent_complete=(
                metadata.get("parent_complete") if stage == "expanded" else None
            ),
        )
        questions[f"fragment_{index}"] = NoulQuestion(
            instructions={
                "task": instructions,
                "passage": candidate.model_dump(exclude_none=True),
            }
        )
    # Each question carries only its own chunk; the query is shared state.
    # No relevant_chunk_ids, references or prior answers leave this boundary.
    return JevRequest(model=model, state={"query": query}, questions=questions)


def selected_ids(response: JevResponse, count: int, *, threshold: float) -> list[int]:
    if not math.isfinite(threshold) or not 0 <= threshold <= 1:
        raise ValueError("threshold must be between 0 and 1")
    if set(response.answers) != {f"fragment_{i}" for i in range(1, count + 1)}:
        raise ValueError("Response question ids do not match candidates")
    return [
        i
        for i in range(1, count + 1)
        if response.answers[f"fragment_{i}"].noul >= threshold
    ]


def _choose(passages, ids):
    if len(ids) != len(set(ids)) or any(
        type(i) is not int or not 1 <= i <= len(passages) for i in ids
    ):
        raise ValueError("Selected fragment ids must be unique and within candidates")
    wanted = set(ids)
    return [copy.deepcopy(p) for i, p in enumerate(passages, 1) if i in wanted]


def build_context(passages, ids, sidecar: ParentSidecar) -> SelectedContext:
    chosen = _choose(passages, ids)
    stats = ParentStats()
    parents = replace_from_sidecar(
        chosen, sidecar, max_chars=3000, mode="all", stats=stats
    )
    return _pack(parents, stats)


def _pack(passages, stats=None) -> SelectedContext:
    kept, spent = [], 0
    for p in passages[:30]:
        sanitized = {**p, "text": sanitize_for_llm(p.get("text", ""))}
        cost = passage_cost(sanitized)
        if spent + cost > 60000:
            break
        kept.append(sanitized)
        spent += cost
    return SelectedContext(kept, len(passages) - len(kept), stats or ParentStats())


def selector_candidates(row, sidecar, *, stage="raw"):
    if stage == "raw":
        return copy.deepcopy(row["passages"])
    if stage != "expanded":
        raise ValueError("Unknown selector stage")
    return build_context(
        row["passages"], list(range(1, len(row["passages"]) + 1)), sidecar
    ).passages


def selected_context(row, ids, sidecar, *, stage="raw"):
    if stage == "raw":
        return build_context(row["passages"], ids, sidecar)
    candidates = selector_candidates(row, sidecar, stage=stage)
    # The model judged exactly this text. Never replace/filter it a second time.
    return _pack(_choose(candidates, ids))


def _identity(frozen, model, stage="raw"):
    identity = {
        "frozen_sha256": sha(FIXED8 / "frozen.json"),
        "sidecar_sha256": sha(FIXED8 / "sidecar.json"),
        "snapshot_sha256": frozen["snapshot_sha256"],
        "policy_sha256": hashlib.sha256(policy(stage).encode()).hexdigest(),
        "model": model,
        "parent_mode": "all",
        "parent_max_chars": 3000,
        "max_passages": 30,
        "pack_token_budget": 60000,
    }
    if stage != "raw":
        identity["selector_stage"] = stage
    return identity


def prepare(out: Path, *, model=DEFAULT_MODEL, stage="raw"):
    frozen, sidecar = _load_fixed8()
    requests = {
        row["case_id"]: make_request(
            row["inputs"]["question"],
            selector_candidates(row, sidecar, stage=stage),
            model,
            stage=stage,
        ).model_dump()
        for row in frozen["cases"]
    }
    manifest = {
        "identity": _identity(frozen, model, stage),
        "requests": requests,
        "limitations": [
            "Eight purposively selected development cases, not held out",
            "Frozen raw retrieval; no cross-reference/visual enrichment",
            "Character counts are not tokens or provider cost",
            "OpenRouter usage.cost is billed USD; rate-card estimate remains separate",
            "Threshold is provisional; evaluate recall and final answers",
        ],
    }
    if stage == "expanded":
        manifest["limitations"].extend(
            [
                "Selector sees the exact packed All context (parent windows up to 3000 chars), not guaranteed full norms",
                "Selection only removes passages; there is no parent expansion after scoring",
                "Raw chunk label retention is not comparable after parent replacement; audit actual text and needed norms",
            ]
        )
    out.mkdir(parents=True, exist_ok=True)
    path = out / "manifest.json"
    if path.exists() and json.loads(path.read_text()) != manifest:
        raise ValueError("Existing manifest differs; choose a new --out directory")
    write_json(path, manifest)
    print(
        json.dumps(
            {
                "prepared_cases": len(requests),
                "candidate_chunks": sum(len(r["questions"]) for r in requests.values()),
                "paid_calls": 0,
            }
        )
    )


def load(out):
    manifest = json.loads((out / "manifest.json").read_text())
    frozen, sidecar = _load_fixed8()
    stage = manifest["identity"].get("selector_stage", "raw")
    if manifest["identity"] != _identity(frozen, manifest["identity"]["model"], stage):
        raise ValueError(
            "Frozen input, sidecar or policy changed; use a new experiment"
        )
    if sidecar.snapshot_sha256 != frozen["snapshot_sha256"]:
        raise ValueError("Sidecar belongs to a different frozen snapshot")
    expected_requests = {
        row["case_id"]: make_request(
            row["inputs"]["question"],
            selector_candidates(row, sidecar, stage=stage),
            manifest["identity"]["model"],
            stage=stage,
        ).model_dump()
        for row in frozen["cases"]
    }
    if manifest["requests"] != expected_requests:
        raise ValueError("Prepared requests differ from frozen raw candidates")
    return manifest, frozen, sidecar


def select(out, *, cases, ceiling, reserve):
    manifest, frozen, _ = load(out)
    key_name = (
        "OPENROUTER_API_KEY"
        if manifest["identity"]["model"].startswith("typesafe/")
        else "TYPESAFE_API_KEY"
    )
    key = os.environ.get(key_name, "")
    if not key.strip():
        raise ValueError(f"Set {key_name} in the environment before select")
    settings = JevSettings(
        api_key=key,
        ceiling_usd=ceiling,
        reserve_usd=reserve,
    )
    client = JevClient(settings, out / "jev-calls")
    for row in frozen["cases"]:
        if cases and row["case_id"] not in cases:
            continue
        response = client.invoke(
            JevRequest.model_validate(manifest["requests"][row["case_id"]]),
            row["case_id"],
        )
        print(
            json.dumps(
                {
                    "case_id": row["case_id"],
                    "scored": len(response.answers),
                    "model": response.model,
                }
            ),
            flush=True,
        )


def report(out, *, threshold):
    manifest, frozen, sidecar = load(out)
    stage = manifest.get("identity", {}).get("selector_stage", "raw")
    rows = []
    for row in frozen["cases"]:
        case = row["case_id"]
        path = out / f"jev-calls/{case}.json"
        result = {"case_id": case, "status": "not_scored"}
        generation = {}
        for arm in ("all", "jev"):
            answer_path = out / f"answers-{threshold}/{case}-{arm}.json"
            call_path = out / f"generation-calls/{case}-t{threshold}-{arm}-answer.json"
            call = json.loads(call_path.read_text()) if call_path.exists() else {}
            generation[arm] = {
                "answered": answer_path.exists(),
                "call_present": bool(call),
                "provider_cost_usd": call.get("provider_cost_usd"),
                "cost_unknown": bool(call) and call.get("provider_cost_usd") is None,
            }
        result["generation"] = generation
        if path.exists():
            call = json.loads(path.read_text())
            result["status"] = call["status"]
            if call["status"] == "ok":
                request = JevRequest.model_validate(manifest["requests"][case])
                expected_hash = hashlib.sha256(
                    json.dumps(
                        request.model_dump(mode="json"),
                        sort_keys=True,
                        ensure_ascii=False,
                    ).encode()
                ).hexdigest()
                if call["request_sha256"] != expected_hash:
                    raise ValueError(f"{case}: response belongs to a different request")
                response = JevClient._validate(call["raw_response"], request)
                candidates = selector_candidates(row, sidecar, stage=stage)
                ids = selected_ids(response, len(candidates), threshold=threshold)
                chosen = selected_context(row, ids, sidecar, stage=stage)
                all_context = build_context(
                    row["passages"], list(range(1, len(row["passages"]) + 1)), sidecar
                )
                gold = set(row["reference"].get("relevant_chunk_ids", []))

                def labelled(passages):
                    return {
                        f"{(p.get('metadata') or {}).get('source', '')}#{p.get('chunk_id')}"
                        for p in passages
                    } & gold

                eligible = labelled(row["passages"])
                retained = (
                    labelled([row["passages"][i - 1] for i in ids])
                    if stage == "raw"
                    else None
                )
                result |= {
                    "status": "ok" if ids else "empty_selection",
                    "selected_ids": ids,
                    "scores": {
                        key: answer.noul for key, answer in response.answers.items()
                    },
                    "initial_chunks": len(candidates),
                    "raw_chunks": len(row["passages"]),
                    "final_chunks": len(chosen.passages),
                    "all_prompt_chars": len(_prompt(frozen, row, all_context.passages)),
                    "selected_prompt_chars": len(_prompt(frozen, row, chosen.passages)),
                    "labelled_raw_hits_before": sorted(eligible),
                    "labelled_raw_hits_kept": (
                        sorted(retained) if retained is not None else None
                    ),
                    "labelled_raw_hits_dropped": (
                        sorted(eligible - retained) if retained is not None else None
                    ),
                    "selected_parent_ids": [
                        p["metadata"].get("parent_id") for p in chosen.passages
                    ],
                    "rate_card_cost_usd": call["rate_card_cost_usd"],
                    "provider_cost_usd": call["provider_cost_usd"],
                    "context_dropped_by_pack": chosen.dropped,
                }
        rows.append(result)
    scored = [r for r in rows if r["status"] in ("ok", "empty_selection")]
    usable = [r for r in rows if r["status"] == "ok"]
    summary = {
        "selector_stage": stage,
        "threshold": threshold,
        "requested_cases": len(rows),
        "scored_cases": len(scored),
        "comparable_nonempty_cases": len(usable),
        "failed_cases": sum(r["status"] == "error" for r in rows),
        "empty_selections": sum(r["status"] == "empty_selection" for r in rows),
        "missing_cases": sum(r["status"] == "not_scored" for r in rows),
        "pending_cases": sum(r["status"] == "pending" for r in rows),
        "all_prompt_chars_on_nonempty": sum(r["all_prompt_chars"] for r in usable),
        "selected_prompt_chars_on_nonempty": sum(
            r["selected_prompt_chars"] for r in usable
        ),
        "cost_incomplete": any(r.get("provider_cost_usd") is None for r in rows),
        "jev_provider_usd_on_scored": sum(r["provider_cost_usd"] or 0 for r in scored),
        "jev_rate_card_usd_on_scored": sum(
            r["rate_card_cost_usd"] or 0 for r in scored
        ),
        "quality_measured": False,
        "paired_answer_cases": sum(
            all(r["generation"][arm]["answered"] for arm in ("all", "jev"))
            for r in rows
        ),
        "generation_provider_cost_usd": {
            arm: sum(r["generation"][arm]["provider_cost_usd"] or 0 for r in rows)
            for arm in ("all", "jev")
        },
        "generation_unknown_cost_calls": {
            arm: sum(r["generation"][arm]["cost_unknown"] for r in rows)
            for arm in ("all", "jev")
        },
    }
    write_json(out / f"report-{threshold}.json", {"summary": summary, "cases": rows})
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return rows


def generate(out, *, cases, threshold, ceiling, reserve, arms=("all", "jev")):
    from langchain_core.messages import HumanMessage

    from src.infra.parsers import extract_text

    manifest, frozen, sidecar = load(out)
    stage = manifest.get("identity", {}).get("selector_stage", "raw")
    scores = {r["case_id"]: r for r in report(out, threshold=threshold)}
    if not arms or set(arms) - {"all", "jev"} or len(arms) != len(set(arms)):
        raise ValueError("Choose unique generation arms: all, jev")
    responses = out / f"answers-{threshold}"
    responses.mkdir(exist_ok=True)
    calls = ProviderCostCalls(
        out / "generation-calls", ceiling=ceiling, reserve=reserve
    )
    chosen_rows = [
        row for row in frozen["cases"] if not cases or row["case_id"] in cases
    ]
    # Validate the whole requested batch before the first paid generator call.
    for row in chosen_rows:
        status = scores[row["case_id"]]["status"]
        if "jev" in arms and status != "ok":
            raise ValueError(
                f"{row['case_id']}: cannot generate with selection status {status}"
            )
    model = None
    for index, row in enumerate(chosen_rows):
        case = row["case_id"]
        score = scores[case]
        # Alternate control/selection order to avoid always warming the same arm.
        for arm in (arms if index % 2 == 0 else tuple(reversed(arms))):
            path = responses / f"{case}-{arm}.json"
            if path.exists():
                continue
            ids = (
                score["selected_ids"]
                if arm == "jev"
                else list(range(1, len(row["passages"]) + 1))
            )
            context = (
                selected_context(row, ids, sidecar, stage=stage)
                if arm == "jev"
                else build_context(row["passages"], ids, sidecar)
            )
            if not context.passages:
                raise ValueError(f"{case}: empty packed context")
            if model is None:
                model = model_for()
                settings = {
                    "model": model.model_name,
                    "temperature": model.temperature,
                    "extra_body": model.extra_body,
                }
                model_path = out / "generation-settings.json"
                if (
                    model_path.exists()
                    and json.loads(model_path.read_text()) != settings
                ):
                    raise ValueError("Generator settings changed; use a new experiment")
                write_json(model_path, settings)
            # A fresh answer call with the same v11 prompt, no selector history/draft.
            reply = calls.invoke(
                model,
                [HumanMessage(content=_prompt(frozen, row, context.passages))],
                f"{case}-t{threshold}-{arm}",
                "answer",
            )
            answer = extract_text(reply.content).strip()
            if not answer:
                raise ValueError(f"{case}: empty answer")
            write_json(
                path,
                {
                    "case_id": case,
                    "arm": arm,
                    "threshold": threshold,
                    "inputs": row["inputs"],
                    "selected_ids": ids,
                    "answer": answer,
                    "context": format_generation_context(context.passages),
                    "final_passages": context.passages,
                    "generation_calls": 1,
                },
            )
            print(
                json.dumps({"case_id": case, "arm": arm, "status": "answered"}),
                flush=True,
            )
    report(out, threshold=threshold)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("prepare", "select", "report", "generate"))
    parser.add_argument("--out", type=Path)
    parser.add_argument("--stage", choices=("raw", "expanded"), default="raw")
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--threshold", type=float, default=0.35)
    parser.add_argument("--cases", nargs="+")
    parser.add_argument(
        "--arms", choices=("all", "jev"), nargs="+", default=("all", "jev")
    )
    parser.add_argument("--paid", action="store_true")
    parser.add_argument("--ceiling", type=float, default=0.02)
    parser.add_argument("--reserve", type=float, default=0.012)
    args = parser.parse_args()
    args.out = args.out or (EXPANDED_OUT if args.stage == "expanded" else DEFAULT_OUT)
    if not math.isfinite(args.threshold) or not 0 <= args.threshold <= 1:
        parser.error("threshold must be between 0 and 1")
    if any(not math.isfinite(v) or v <= 0 for v in (args.ceiling, args.reserve)):
        parser.error("ceiling and reserve must be finite and positive")
    if args.action == "prepare":
        prepare(args.out, model=args.model, stage=args.stage)
    elif args.action == "report":
        report(args.out, threshold=args.threshold)
    else:
        if not args.paid:
            parser.error("Live calls require --paid")
        bootstrap()
        manifest, _, _ = load(args.out)
        if args.cases and set(args.cases) - set(manifest["requests"]):
            parser.error("Unknown case id")
        if args.action == "select":
            select(
                args.out, cases=args.cases, ceiling=args.ceiling, reserve=args.reserve
            )
        else:
            generate(
                args.out,
                cases=args.cases,
                threshold=args.threshold,
                ceiling=args.ceiling,
                reserve=args.reserve,
                arms=args.arms,
            )


if __name__ == "__main__":
    main()
