"""Compare All/Jev generation on recorded contexts, without retrieval or judges."""

# ANCHOR: immutable recorded contexts -> per-block Jev scores -> grouped subset
# -> fresh paired v11 answers. One generation per arm, no semantic retries;
# source-bound titles, append-only request journals, shared reservation budget,
# resumable completed calls and explicit unknown bills. OOS rows are replayed.

from __future__ import annotations

import argparse
import concurrent.futures
import fcntl
import hashlib
import json
import math
import os
import re
import statistics
import threading
import time
from dataclasses import asdict, dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SOURCE = ROOT / "eval/runs/candidate_all_v39_verified82_2026-10-22"
DEFAULT_OUT = ROOT / "eval/runs/jev_all_verified82_2026-10-22"
_threads = threading.local()


def sha(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


def read(path: Path):
    return json.loads(path.read_text())


def write(path: Path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n")
    temp.replace(path)


def freeze(path: Path, value):
    value = json.loads(json.dumps(value, ensure_ascii=False))
    if path.exists():
        if read(path) != value:
            raise ValueError(f"Frozen input changed: {path}")
    else:
        write(path, value)


def field(header: str, name: str):
    match = re.search(rf"(?:\[|; ){name}: ([^;\]]+)", header)
    return match.group(1) if match else None


@dataclass(frozen=True)
class Unit:
    number: int
    block: str
    source: str
    heading: str
    group: str
    complete: bool | None

    @property
    def text(self):
        return self.block.partition("\n")[2]


def split_context(context: str) -> list[Unit]:
    if not context:
        return []
    pieces = [p for p in re.split(r"(?m)(?=^\[\d+\] \()", context) if p]
    blocks = [p[:-2] if i < len(pieces) - 1 else p for i, p in enumerate(pieces)]
    if "\n\n".join(blocks) != context or len(blocks) > 30:
        raise ValueError("Context cannot be split losslessly")
    units = []
    for i, block in enumerate(blocks, 1):
        if not block.startswith(f"[{i}] (") or "\n" not in block:
            raise ValueError("Unexpected context header or numbering")
        header = block.partition("\n")[0]
        source = field(header, "Источник")
        if not source:
            raise ValueError("Missing source")
        heading = field(header, "Раздел") or ""
        article, point = field(header, "Статья"), field(header, "Пункт")
        address = (
            f"article:{article}"
            if article
            else (f"point:{point}" if point else f"fragment:{i}")
        )
        complete_label = field(header, "Полнота")
        complete = (
            True
            if complete_label == "полная норма"
            else (False if complete_label == "часть нормы" else None)
        )
        units.append(
            Unit(i, block, source, heading, f"{source}:{heading}:{address}", complete)
        )
    return units


def choose_units(units: list[Unit], scores: dict, threshold: float) -> list[Unit]:
    if not math.isfinite(threshold) or not 0 <= threshold <= 1:
        raise ValueError("Invalid threshold")
    if set(scores) != {str(u.number) for u in units}:
        raise ValueError("Incomplete or mismatched scores")
    if any(
        type(v) not in (int, float) or not math.isfinite(v) or not 0 <= v <= 1
        for v in scores.values()
    ):
        raise ValueError("Invalid scores")
    groups = {u.group for u in units if scores[str(u.number)] >= threshold}
    return [u for u in units if u.group in groups]


def context_for(units: list[Unit]) -> str:
    return "\n\n".join(
        re.sub(r"^\[\d+\]", f"[{i}]", u.block, count=1) for i, u in enumerate(units, 1)
    )


class PendingCall(RuntimeError):
    pass


class Budget:
    def __init__(self, directory: Path, *, ceiling: float):
        self.directory, self.ceiling = directory, ceiling
        directory.mkdir(parents=True, exist_ok=True)
        self.lock = threading.RLock()

    def spent(self):
        with self.lock:
            return sum(
                r["reserve"] if r.get("unknown", True) else r["cost"]
                for r in (read(p) for p in self.directory.glob("*.json"))
            )

    def reserve(self, key: str, fingerprint: str, reserve: float) -> bool:
        if not re.fullmatch(r"[A-Za-z0-9_-]+", key):
            raise ValueError("Invalid journal key")
        with self.lock, (self.directory / ".lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            path = self.directory / f"{key}.json"
            if path.exists():
                old = read(path)
                if old["fingerprint"] != fingerprint:
                    raise ValueError("Paid input changed")
                if old["unknown"]:
                    raise PendingCall(f"{key}: inspect unknown/pending earlier call")
                return False
            if self.spent() + reserve > self.ceiling:
                raise RuntimeError("Accounted-cost ceiling reached")
            write(
                path,
                {
                    "fingerprint": fingerprint,
                    "reserve": reserve,
                    "unknown": True,
                    "cost": None,
                },
            )
            return True

    def finish(self, key, *, cost, unknown):
        if not unknown and (
            type(cost) not in (int, float) or not math.isfinite(cost) or cost < 0
        ):
            raise ValueError("Invalid provider cost")
        with self.lock, (self.directory / ".lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            path = self.directory / f"{key}.json"
            old = read(path)
            old.update(cost=cost, unknown=unknown)
            write(path, old)


def bootstrap():
    from dotenv import load_dotenv

    load_dotenv(ROOT / ".env")
    for key in ("LANGCHAIN_TRACING_V2", "LANGSMITH_TRACING", "LANGSMITH_OTEL_ENABLED"):
        os.environ[key] = "false"
    os.environ["SIMPLE_LLM_PROVIDER"] = "openrouter"
    os.environ["SIMPLE_REASONING_EFFORT"] = "low"
    os.environ["OPENROUTER_MAX_TOKENS"] = "16000"


def render(pm, case, units):
    return pm.render(
        "generate_answer",
        version="v11",
        query=case["query"],
        context=context_for(units),
        passages_count=len(units),
    )


def prepare(source: Path, out: Path):
    from src.infra.prompt_manager import PromptManager

    source_manifest = read(source / "manifest.json")
    template = ROOT / "prompts/agents/generate_answer_v11.j2"
    template_hash = hashlib.sha256(template.read_bytes()).hexdigest()
    if (
        template_hash
        != source_manifest["prompt_sha256"]["prompts/agents/generate_answer_v11.j2"]
    ):
        raise ValueError("Source v11 template has changed")
    titles = read(
        ROOT / "eval/runs/parent_jev_evidence_v1_2026-10-21/document-titles.json"
    )
    aliases = {}
    for source_name, title in titles.items():
        label = source_name.split(" - ")[0].replace(".pdf", "").strip()
        if label in aliases:
            raise ValueError("Ambiguous source title")
        aliases[label] = source_name
        source_path = ROOT.parent / "regulatory-rag/source_docs" / source_name
        if (
            hashlib.sha256(source_path.read_bytes()).hexdigest()
            != title["source_sha256"]
        ):
            raise ValueError(f"Source title hash changed: {source_name}")
    pm = PromptManager(str(ROOT / "prompts"))
    cases = []
    for row in map(json.loads, (source / "outputs.jsonl").read_text().splitlines()):
        units = split_context(row["outputs"].get("context") or "")
        if any(u.source not in aliases for u in units):
            raise ValueError(f"Unbound title in {row['case_id']}")
        case = {
            "case_id": row["case_id"],
            "query": row["inputs"]["question"],
            "units": [asdict(u) for u in units],
            "replayed_no_context_answer": (
                row["outputs"].get("answer", "") if not units else None
            ),
        }
        case["all_prompt"] = render(pm, case, units) if units else None
        cases.append(case)
    if len(cases) != 82 or len({c["case_id"] for c in cases}) != 82:
        raise ValueError("Expected 82 distinct frozen cases")
    policy = (ROOT / "eval/prompts/parent_jev_evidence_relevance.txt").read_text()
    manifest = {
        "schema_version": 1,
        "source": str(source.resolve()),
        "source_outputs_sha256": hashlib.sha256(
            (source / "outputs.jsonl").read_bytes()
        ).hexdigest(),
        "template_sha256": template_hash,
        "policy": policy,
        "threshold": 0.35,
        "jev_model": "typesafe/jev-1.14-20261014",
        "generator": {
            "model": "deepseek/deepseek-v4.1-flash",
            "provider": "fireworks",
            "reasoning": "low",
            "cap": 16000,
            "temperature": 0.0,
            "timeout_sec": 120,
            "retries": 0,
        },
        "titles": titles,
        "aliases": aliases,
        "cases": cases,
    }
    freeze(out / "manifest.json", manifest)
    print(
        json.dumps(
            {
                "prepared": len(cases),
                "generation_cases": sum(bool(c["units"]) for c in cases),
                "replayed_no_context": sum(not c["units"] for c in cases),
                "selector_requests": sum(len(c["units"]) for c in cases),
                "fresh_generator_calls": sum(bool(c["units"]) for c in cases) * 2,
            }
        ),
        flush=True,
    )
    return manifest


def request_for(manifest, case, unit):
    from eval.jev_client import JevRequest, NoulQuestion

    source = manifest["aliases"][unit.source]
    return JevRequest(
        model=manifest["jev_model"],
        state={
            "query": case["query"],
            "passage": {
                "source": source,
                "document_title": manifest["titles"][source]["title"],
                "heading": unit.heading,
                "parent_complete": unit.complete,
                "text": unit.text,
            },
        },
        questions={"relevant": NoulQuestion(instructions=manifest["policy"])},
    )


def select_case(manifest, case, out, budget):
    from eval.jev_client import JevClient, JevSettings
    from src.infra.prompt_manager import PromptManager

    cid = case["case_id"]
    path = out / "selection" / f"{cid}.json"
    fingerprint = sha(
        json.dumps(case, sort_keys=True, ensure_ascii=False)
        + manifest["policy"]
        + str(manifest["threshold"])
    )
    if path.exists():
        result = read(path)
        if result["fingerprint"] != fingerprint:
            raise ValueError("Selection input changed")
        return result
    units = [Unit(**u) for u in case["units"]]
    if not units:
        result = {
            "case_id": cid,
            "fingerprint": fingerprint,
            "status": "replayed_no_context",
            "selected_ids": [],
            "provider_cost_usd": 0.0,
            "elapsed_sec": 0.0,
        }
        write(path, result)
        return result
    key = f"selector-{cid}"
    if not budget.reserve(key, fingerprint, 0.008):
        raise PendingCall(f"{cid}: budget complete but missing selection artifact")
    client = JevClient(
        JevSettings(
            api_key=os.environ["OPENROUTER_API_KEY"],
            ceiling_usd=0.008,
            reserve_usd=0.001,
        ),
        out / "jev-calls" / cid,
    )
    started = time.perf_counter()
    try:
        scores = {}
        for unit in units:
            reply = client.invoke(
                request_for(manifest, case, unit), f"{cid}P{unit.number:04d}"
            )
            scores[str(unit.number)] = reply.answers["relevant"].noul
        chosen = choose_units(units, scores, manifest["threshold"])
        result = {
            "case_id": cid,
            "fingerprint": fingerprint,
            "status": "ok" if chosen else "empty_selection",
            "scores": scores,
            "selected_ids": [u.number for u in chosen],
            "all_chars": len(context_for(units)),
            "jev_chars": len(context_for(chosen)),
            "all_fragments": len(units),
            "jev_fragments": len(chosen),
            "provider_cost_usd": client.accounted_cost(),
            "elapsed_sec": time.perf_counter() - started,
        }
        result["jev_prompt"] = (
            render(PromptManager(str(ROOT / "prompts")), case, chosen)
            if chosen
            else None
        )
        records = [read(p) for p in (out / "jev-calls" / cid).glob("*.json")]
        unknown = any(r.get("cost_unknown", True) for r in records)
        result["cost_unknown"] = unknown
        write(path, result)
        budget.finish(key, cost=result["provider_cost_usd"], unknown=unknown)
        return result
    except Exception:
        # Leave the shared reservation held. The per-request journals decide
        # whether any future manual recovery is safe; never repeat blindly.
        raise


def model():
    if not hasattr(_threads, "llm"):
        from src.infra.llm_factory import get_simple_llm

        llm = get_simple_llm(
            model_name="deepseek/deepseek-v4.1-flash",
            thinking_budget=4096,
            max_tokens=16000,
            temperature=0.0,
        )
        llm.extra_body = {
            **(llm.extra_body or {}),
            "provider": {
                "only": ["fireworks"],
                "allow_fallbacks": False,
                "require_parameters": True,
            },
        }
        llm.max_retries = 0
        llm.root_client = llm.root_client.with_options(max_retries=0, timeout=120)
        llm.client = llm.root_client.chat.completions
        _threads.llm = llm
    return _threads.llm


def generate_case(manifest, case, index, out, budget):
    from langchain_core.messages import HumanMessage

    from src.infra.parsers import extract_text
    from src.v7.usage import usage_from_response

    cid = case["case_id"]
    selection_path = out / "selection" / f"{cid}.json"
    selection = read(selection_path) if selection_path.exists() else None
    for arm in (("all", "jev") if index % 2 == 0 else ("jev", "all")):
        path = out / "answers" / f"{cid}-{arm}.json"
        if path.exists():
            continue
        if not case["units"]:
            write(
                path,
                {
                    "case_id": cid,
                    "arm": arm,
                    "status": "replayed_no_context",
                    "answer": case["replayed_no_context_answer"],
                    "provider_cost_usd": 0.0,
                    "generation_calls": 0,
                },
            )
            continue
        if arm == "jev" and (selection is None or selection["status"] != "ok"):
            write(
                path,
                {
                    "case_id": cid,
                    "arm": arm,
                    "status": "selection_unavailable",
                    "answer": "",
                    "generation_calls": 0,
                },
            )
            continue
        prompt = case["all_prompt"] if arm == "all" else selection["jev_prompt"]
        fingerprint = sha(prompt + json.dumps(manifest["generator"], sort_keys=True))
        key = f"generation-{cid}-{arm}"
        if not budget.reserve(key, fingerprint, 0.04):
            raise PendingCall(
                f"{cid}/{arm}: budget complete but missing reply artifact"
            )
        llm = model()
        messages = [HumanMessage(content=prompt)]
        freeze(
            out / "requests" / f"{cid}-{arm}.json", llm._get_request_payload(messages)
        )
        started = time.perf_counter()
        try:
            reply = llm.invoke(messages)
        except Exception as exc:
            write(
                path,
                {
                    "case_id": cid,
                    "arm": arm,
                    "status": "provider_error",
                    "error_type": type(exc).__name__,
                    "usage_unknown": True,
                    "answer": "",
                    "generation_calls": 1,
                    "elapsed_sec": time.perf_counter() - started,
                },
            )
            continue
        usage = usage_from_response(reply, llm.model_name, "generate")
        finish = reply.response_metadata.get("finish_reason")
        answer = extract_text(reply.content).strip()
        cost = usage.get("provider_cost_usd")
        result = {
            "case_id": cid,
            "arm": arm,
            "status": (
                "answered" if answer and finish == "stop" else "generation_failed"
            ),
            "generation_calls": 1,
            "answer": answer,
            "finish_reason": finish,
            "elapsed_sec": time.perf_counter() - started,
            "usage": usage,
            "provider_cost_usd": cost,
            "prompt_sha256": sha(prompt),
            "response": reply.model_dump(mode="json"),
        }
        if usage.get("provider") != "Fireworks":
            result["status"] = "provider_mismatch"
        write(path, result)
        budget.finish(key, cost=cost, unknown=cost is None)
        if usage.get("provider") != "Fireworks":
            raise RuntimeError("Serving provider mismatch")


def summarize(manifest, out, budget=None):
    selections = [read(p) for p in (out / "selection").glob("*.json")]
    answers = [read(p) for p in (out / "answers").glob("*.json")]
    summary = {
        "assigned": len(manifest["cases"]),
        "generation_cases": sum(bool(c["units"]) for c in manifest["cases"]),
        "selector_cases_completed": sum(s["status"] == "ok" for s in selections),
        "selector_empty": sum(s["status"] == "empty_selection" for s in selections),
        "selector_provider_cost_usd": sum(
            s.get("provider_cost_usd", 0) for s in selections
        ),
        "quality_measured": False,
        "judge_calls": 0,
        "embedding_calls": 0,
        "arms": {},
    }
    for arm in ("all", "jev"):
        rows = [r for r in answers if r["arm"] == arm]
        generated = [r for r in rows if r.get("generation_calls")]
        times = sorted(r["elapsed_sec"] for r in generated)
        summary["arms"][arm] = {
            "recorded_rows": len(rows),
            "replayed_no_context": sum(
                r["status"] == "replayed_no_context" for r in rows
            ),
            "generated": len(generated),
            "answered": sum(r["status"] == "answered" for r in rows),
            "statuses": {
                s: sum(r["status"] == s for r in rows)
                for s in sorted({r["status"] for r in rows})
            },
            "provider_cost_usd": sum(r.get("provider_cost_usd") or 0 for r in rows),
            "prompt_tokens": sum(
                r.get("usage", {}).get("prompt_tokens", 0) for r in rows
            ),
            "completion_tokens": sum(
                r.get("usage", {}).get("completion_tokens", 0) for r in rows
            ),
            "reasoning_tokens": sum(
                r.get("usage", {}).get("reasoning_tokens", 0) for r in rows
            ),
            "latency_p50_sec": statistics.median(times) if times else None,
            "latency_p95_sec": (
                times[math.ceil(len(times) * 0.95) - 1] if times else None
            ),
            "failed_case_ids": [
                r["case_id"]
                for r in rows
                if r["status"]
                in (
                    "generation_failed",
                    "provider_error",
                    "provider_mismatch",
                    "selection_unavailable",
                )
            ],
            "unknown_cost_calls": sum(
                r.get("generation_calls", 0) and r.get("provider_cost_usd") is None
                for r in rows
            ),
        }
    if budget:
        summary["accounted_cost_with_reservations_usd"] = budget.spent()
    summary["all_context_chars"] = sum(s.get("all_chars", 0) for s in selections)
    summary["jev_context_chars"] = sum(s.get("jev_chars", 0) for s in selections)
    write(out / "summary.json", summary)
    return summary


def compare_markdown(manifest, out):
    lines = [
        "# Frozen All/Jev answers — no LLM judge",
        "",
        "Seven no-context rows replay the source graph; all other rows are fresh generation attempts.",
        "",
    ]
    for case in manifest["cases"]:
        cid = case["case_id"]
        lines += [f"## {cid}", "", case["query"], ""]
        for arm in ("all", "jev"):
            p = out / "answers" / f"{cid}-{arm}.json"
            r = read(p) if p.exists() else {"status": "pending", "answer": ""}
            lines += [
                f"### {arm} — {r['status']}",
                "",
                r["answer"] or "[No visible answer]",
                "",
            ]
    (out / "comparison.md").write_text("\n".join(lines))


def run(manifest, out, *, ceiling, selector_workers, generation_workers):
    budget = Budget(out / "budget", ceiling=ceiling)
    failures = []
    with (out / ".pipeline.lock").open("a") as process_lock:
        fcntl.flock(process_lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        for stage, workers in (
            ("select", selector_workers),
            ("generate", generation_workers),
        ):
            with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
                futures = {}
                for index, case in enumerate(manifest["cases"]):
                    fn = (
                        (lambda c=case: select_case(manifest, c, out, budget))
                        if stage == "select"
                        else (
                            lambda c=case, i=index: generate_case(
                                manifest, c, i, out, budget
                            )
                        )
                    )
                    futures[pool.submit(fn)] = case["case_id"]
                for future in concurrent.futures.as_completed(futures):
                    cid = futures[future]
                    try:
                        future.result()
                        print(stage, cid, "completed", flush=True)
                    except Exception as exc:
                        failures.append(
                            {
                                "stage": stage,
                                "case_id": cid,
                                "error_type": type(exc).__name__,
                                "detail": (
                                    str(exc)
                                    if isinstance(exc, (PendingCall, ValueError))
                                    else "inspect local journals"
                                ),
                            }
                        )
                        print(stage, cid, "failed", type(exc).__name__, flush=True)
                    summarize(manifest, out, budget)
            write(out / "stage-errors.json", failures)
        summary = summarize(manifest, out, budget)
        compare_markdown(manifest, out)
        print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)
        return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("prepare", "run", "report"))
    parser.add_argument("--source", type=Path, default=DEFAULT_SOURCE)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--paid", action="store_true")
    parser.add_argument("--ceiling", type=float, default=1.5)
    parser.add_argument("--selector-workers", type=int, default=4)
    parser.add_argument("--generation-workers", type=int, default=4)
    args = parser.parse_args()
    if args.action == "run" and not args.paid:
        parser.error("run requires --paid")
    if (
        not math.isfinite(args.ceiling)
        or args.ceiling <= 0
        or min(args.selector_workers, args.generation_workers) < 1
    ):
        parser.error("Invalid budget/workers")
    bootstrap()
    manifest = prepare(args.source, args.out)
    if args.action == "run":
        run(
            manifest,
            args.out,
            ceiling=args.ceiling,
            selector_workers=args.selector_workers,
            generation_workers=args.generation_workers,
        )
    elif args.action == "report":
        print(
            json.dumps(
                summarize(
                    manifest,
                    args.out,
                    Budget(args.out / "budget", ceiling=args.ceiling),
                ),
                ensure_ascii=False,
                indent=2,
            )
        )
        compare_markdown(manifest, args.out)


if __name__ == "__main__":
    main()
