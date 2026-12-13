"""Frozen-retrieval pilot: current all/rule versus one optional parent tool round.

ANCHOR: recorded raw retrieval + snapshot-bound sidecar → three fresh answer arms.
No search, embeddings, route changes, production writes, or LangSmith publication.
The pilot tests generation only, not integration into the terminal graph contract.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import importlib.resources
import json
import os
import random
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from jinja2 import Environment, StrictUndefined, meta
from pydantic import BaseModel, ConfigDict, Field, PositiveInt

from src.indexing.parent_context import (
    ParentSidecar,
    parent_text_passage,
    read_parent_texts,
    replace_from_sidecar,
)
from src.v7.context_format import format_generation_context

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "eval/runs/v11_parent_clause_verified82_2026-10-21"
DEFAULT_OUT = ROOT / "eval/runs/parent_react_probe_2026-10-21"
CASES = ("G002", "G043", "G044", "G058", "G005", "G020", "G079", "G080")
ARMS = ("all", "rule", "react")


class ParentRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    fragment_ids: list[PositiveInt] = Field(min_length=1, max_length=24)


class PolicyVariables(BaseModel):
    rounds: int
    max_fragments: int


def render_policy(template_name="parent_react_probe.j2", **kwargs) -> str:
    variables = PolicyVariables(**kwargs)
    template = (
        importlib.resources.files("eval")
        .joinpath("prompts/" + template_name)
        .read_text()
    )
    env = Environment(undefined=StrictUndefined, autoescape=False)
    if meta.find_undeclared_variables(env.parse(template)) != set(
        PolicyVariables.model_fields
    ):
        raise ValueError("Policy template/variables contract mismatch")
    return env.from_string(template).render(**variables.model_dump())


def expand_requested(passages, fragment_ids, sidecar, *, max_passages=30):
    """Append parents without changing any previously supplied evidence or numbering."""
    if sidecar.version == 3:
        return _expand_full_requested(
            passages, fragment_ids, sidecar, max_passages=max_passages
        )
    result = copy.deepcopy(passages)
    events = []
    seen = {(p.get("metadata", {}).get("source"), p.get("text")) for p in result}
    for fragment_id in dict.fromkeys(fragment_ids):
        if not 1 <= fragment_id <= len(passages):
            events.append({"fragment_id": fragment_id, "status": "unknown_fragment"})
            continue
        child = passages[fragment_id - 1]
        parent = replace_from_sidecar([child], sidecar, mode="all")[0]
        key = (parent.get("metadata", {}).get("source"), parent.get("text"))
        if not parent.get("metadata", {}).get("parent_id"):
            status = "parent_unavailable"
        elif key in seen:
            status = "already_present"
        elif (
            len(result) >= max_passages
            or sum(len(p["text"]) for p in result) + len(parent["text"]) > 220000
        ):
            status = "budget_exceeded"
        else:
            result.append(parent)
            seen.add(key)
            status = "loaded"
        events.append(
            {
                "fragment_id": fragment_id,
                "status": status,
                "parent_id": parent.get("metadata", {}).get("parent_id"),
            }
        )
    return result, events


def _expand_full_requested(passages, fragment_ids, sidecar, *, max_passages):
    result = copy.deepcopy(passages)
    events = []
    seen = {(p.get("metadata", {}).get("source"), p.get("text")) for p in result}
    for fragment_id in dict.fromkeys(fragment_ids):
        if not 1 <= fragment_id <= len(passages):
            events.append({"fragment_id": fragment_id, "status": "unknown_fragment"})
            continue
        passage = passages[fragment_id - 1]
        meta = passage.get("metadata") or {}
        reads = read_parent_texts(
            sidecar,
            meta.get("source", ""),
            str(passage.get("chunk_id", meta.get("chunk_id"))),
        )
        if not reads:
            events.append(
                {
                    "fragment_id": fragment_id,
                    "status": "parent_unavailable",
                    "complete": False,
                }
            )
        for read in reads:
            parent = parent_text_passage(passage, read)
            key = (read.source, read.text)
            if key in seen:
                status = "already_present"
            elif (
                len(result) >= max_passages
                or sum(len(p["text"]) for p in result) + len(read.text) > 220000
            ):
                status = "budget_exceeded"
            else:
                result.append(parent)
                seen.add(key)
                status = "loaded"
            events.append(
                {
                    "fragment_id": fragment_id,
                    "status": status,
                    "parent_id": read.parent_id,
                    "complete": read.complete
                    and status in ("loaded", "already_present"),
                    "read_status": read.reason,
                }
            )
    return result, events


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_json(path, value):
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2, default=str) + "\n")
    temp.replace(path)


def bootstrap():
    from dotenv import load_dotenv

    load_dotenv(ROOT / ".env", override=True)
    # No trace upload, shared telemetry or active-index mutation in this experiment.
    for name in ("LANGCHAIN_TRACING_V2", "LANGSMITH_TRACING", "LANGSMITH_OTEL_ENABLED"):
        os.environ[name] = "false"
    os.environ["V7_TELEMETRY_ENABLED"] = "false"


def prepare(out, *, sidecar_override=None, cases=None):
    from src.indexing.parent_context import snapshot_hash
    from src.infra.prompt_manager import PromptManager

    manifest = json.loads((SOURCE / "manifest.json").read_text())
    snapshot = Path(manifest["index_path"])
    sidecar_path = sidecar_override or snapshot / "parent_context.json"
    sidecar = ParentSidecar.model_validate_json(sidecar_path.read_bytes())
    if snapshot_hash(snapshot) != sidecar.snapshot_sha256:
        raise ValueError("Source snapshot fingerprint mismatch")
    recorded = {
        r["case_id"]: r
        for r in map(json.loads, (SOURCE / "outputs.jsonl").read_text().splitlines())
    }
    references = {r["inputs"]["case_id"]: r["outputs"] for r in manifest["references"]}
    pm = PromptManager(str(ROOT / "prompts"))
    rows = []
    entries = {}
    chosen = cases or CASES
    if set(chosen) - set(CASES):
        raise ValueError("Requested case is outside the frozen pilot selection")
    for case_id in chosen:
        r = recorded[case_id]
        # Same last-attempt ranked top-24 in every arm. No route-dependent reselection.
        raw = r["outputs"]["retrieval_attempts"][-1]["passages"][:24]
        for p in raw:
            source = p["metadata"]["source"]
            cid = str(p["chunk_id"])
            if entry := sidecar.entries.get(source, {}).get(cid):
                entries.setdefault(source, {})[cid] = entry
        rows.append(
            {
                "case_id": case_id,
                "inputs": r["inputs"],
                "reference": references[case_id],
                "passages": raw,
                "source_path": r["outputs"]["path"],
                "plan": r["outputs"]["retrieval_attempts"][-1]["attempt_plan"],
            }
        )
    selected = ParentSidecar(
        version=sidecar.version,
        snapshot_sha256=sidecar.snapshot_sha256,
        entries=entries,
        norms=(
            {
                source: {
                    pid: sidecar.norms[source][pid]
                    for entry in source_entries.values()
                    for pid in [
                        entry.parent_id,
                        *(w.parent_id for w in entry.related_parents),
                    ]
                }
                for source, source_entries in entries.items()
            }
            if sidecar.version == 3
            else {}
        ),
        source_sha256={
            source: digest
            for source, digest in sidecar.source_sha256.items()
            if source in entries
        },
    )
    write_json(out / "sidecar.json", selected.model_dump())
    frozen = {
        "cases": rows,
        "source_sha256": sha(SOURCE / "outputs.jsonl"),
        "source_manifest_sha256": sha(SOURCE / "manifest.json"),
        "snapshot": str(snapshot),
        "snapshot_sha256": sidecar.snapshot_sha256,
        "sidecar_sha256": sha(sidecar_path),
        "prompt": pm.render(
            "generate_answer",
            version="v11",
            query="__QUESTION__",
            context="__CONTEXT__",
            passages_count="__COUNT__",
        ),
        "policy": render_policy(
            template_name=(
                "parent_react_full_norm.j2"
                if sidecar.version == 3
                else "parent_react_probe.j2"
            ),
            rounds=1,
            max_fragments=24,
        ),
        "limitations": [
            "8 purposively selected development cases; one sample per arm",
            "Frozen last-attempt top-24 before cross-reference/visual enrichment",
            "Generation-only: production validation/routing is not exercised",
            "Initial parents are <=3000-character windows; v3 tool reads complete linked norms up to 12000 characters, otherwise marks incomplete",
            "react appends parents, preserves original evidence, max 30 fragments",
            "Shared query expansion/search cost and time excluded from comparison",
        ],
    }
    write_json(out / "frozen.json", frozen)
    print(
        json.dumps(
            {
                "prepared_cases": len(rows),
                "parent_entries": sum(map(len, entries.values())),
            }
        ),
        flush=True,
    )


class Calls:
    """Use the project's factory, record every paid reply, bound transport attempts."""

    def __init__(self, model, model_name, directory, ceiling=1.5):
        self.model, self.model_name, self.directory = model, model_name, directory
        self.ceiling = ceiling
        self.directory.mkdir(exist_ok=True)
        self.lock = threading.Lock()

    def invoke(self, model, messages, key, node):
        from src.pricing import cost_for_usages
        from src.v7.usage import usage_from_response

        known = sum(
            json.loads(p.read_text()).get("estimated_cost_usd", 0)
            for p in self.directory.glob("*.json")
        )
        if known >= self.ceiling:
            raise RuntimeError("Experiment accounted-cost ceiling reached")
        started = time.perf_counter()
        path = self.directory / f"{key}-{node}.json"
        if path.exists():
            raise RuntimeError(f"Duplicate paid call refused: {path.name}")
        try:
            reply = model.invoke(messages)
        except Exception as exc:
            write_json(
                path,
                {
                    "error": type(exc).__name__,
                    "usage_unknown": True,
                    "elapsed_sec": time.perf_counter() - started,
                },
            )
            raise
        usage = usage_from_response(reply, self.model_name, node)
        record = {
            "usage": usage,
            "estimated_cost_usd": cost_for_usages([usage])["cost_usd"],
            "elapsed_sec": time.perf_counter() - started,
            "content": reply.content,
            "tool_calls": reply.tool_calls,
            "invalid_tool_calls": reply.invalid_tool_calls,
            "response_metadata": reply.response_metadata,
        }
        write_json(path, record)
        if reply.response_metadata.get("finish_reason") == "length":
            raise RuntimeError("Model response reached output cap")
        return reply


def model_for(judge=False):
    from src.infra.llm_factory import get_judge_llm, get_simple_llm

    cap = 32000 if judge else 8192
    model = (get_judge_llm if judge else get_simple_llm)(
        thinking_budget=4096, max_tokens=cap
    )
    model.extra_body = {**(model.extra_body or {}), "max_tokens": cap}
    model.root_client = model.root_client.with_options(max_retries=0, timeout=300)
    model.client = model.root_client.chat.completions
    return model


def generate(out, frozen, *, only=None):
    from langchain_core.messages import HumanMessage, SystemMessage, ToolMessage

    from src.infra.parsers import extract_text
    from src.v7.hard_gates import sanitize_for_llm

    sidecar = ParentSidecar.model_validate_json((out / "sidecar.json").read_bytes())
    llm = model_for()
    name = llm.model_name
    calls = Calls(llm, name, out / "calls")
    tool = {
        "type": "function",
        "function": {
            "name": "get_parent",
            "description": (
                "Прочитать полные связанные нормы выбранных фрагментов из этого же корпуса. Полнота указана в complete. Один раунд, можно несколько номеров сразу."
                if sidecar.version == 3
                else "Дочитать родительские окна выбранных фрагментов из этого же корпуса. Один раунд, можно несколько номеров сразу."
            ),
            "parameters": ParentRequest.model_json_schema(),
        },
    }
    runnable = llm.bind_tools([tool], tool_choice="auto", parallel_tool_calls=False)

    def task(row, arm):
        key = f"{row['case_id']}-{arm}"
        destination = out / f"{key}.json"
        if destination.exists():
            return
        start = time.perf_counter()
        raw = copy.deepcopy(row["passages"])
        initial = replace_from_sidecar(
            raw, sidecar, mode="all" if arm == "all" else "rule"
        )
        initial = [{**p, "text": sanitize_for_llm(p["text"])} for p in initial]
        context = format_generation_context(initial)
        prompt = (
            frozen["prompt"]
            .replace("__QUESTION__", row["inputs"]["question"])
            .replace("__COUNT__", str(len(initial)))
            .replace("__CONTEXT__", context)
        )
        messages = (
            [SystemMessage(content=frozen["policy"])] if arm == "react" else []
        ) + [HumanMessage(content=prompt)]
        final = initial
        events = []
        used = 0
        try:
            reply = calls.invoke(
                runnable if arm == "react" else llm, messages, key, "generate0"
            )
            used += 1
            if arm == "react" and reply.tool_calls:
                messages.append(reply)
                for tc in reply.tool_calls:
                    try:
                        if tc["name"] != "get_parent":
                            raise ValueError("Unknown tool")
                        request = ParentRequest.model_validate(tc["args"])
                        before = len(final)
                        final, ev = expand_requested(
                            final, request.fragment_ids, sidecar
                        )
                        # Sanitize the source text before it enters messages or judge context.
                        final = [
                            {**p, "text": sanitize_for_llm(p["text"])} for p in final
                        ]
                        events.extend(ev)
                        # Full prefix formatting supplies stable new fragment IDs.
                        added = format_generation_context(final)[
                            len(format_generation_context(final[:before])) :
                        ].strip()
                        body = json.dumps(
                            {
                                "events": ev,
                                "new_fragments": added,
                                "note": (
                                    "Полнота каждой нормы указана в complete/read_status. Раунд чтения завершён."
                                    if sidecar.version == 3
                                    else "Окна до 3000 символов; полная статья не гарантирована. Раунд раскрытия завершён."
                                ),
                            },
                            ensure_ascii=False,
                        )
                    except (ValueError, TypeError) as exc:
                        body = json.dumps(
                            {"error": str(exc), "note": "Раунд раскрытия завершён"},
                            ensure_ascii=False,
                        )
                        events.append({"status": "tool_error", "error": str(exc)})
                    messages.append(ToolMessage(content=body, tool_call_id=tc["id"]))
                messages.append(
                    HumanMessage(
                        content="Дай окончательный ответ. Дополнительных раундов инструментов нет."
                    )
                )
                reply = calls.invoke(
                    llm.bind_tools([tool], tool_choice="none"),
                    messages,
                    key,
                    "generate1",
                )
                used += 1
            if reply.invalid_tool_calls or reply.tool_calls:
                raise ValueError("Invalid or unfinished tool call")
            answer = extract_text(reply.content).strip()
            if not answer:
                raise ValueError("Empty answer")
            record = {
                "case_id": row["case_id"],
                "arm": arm,
                "inputs": row["inputs"],
                "answer": answer,
                "context": format_generation_context(final),
                "initial_context_chars": len(context),
                "context_chars": len(format_generation_context(final)),
                "initial_passages": initial,
                "final_passages": final,
                "events": events,
                "generation_calls": used,
                "elapsed_sec": time.perf_counter() - start,
            }
        except Exception as exc:
            record = {
                "case_id": row["case_id"],
                "arm": arm,
                "error": str(exc),
                "generation_failed": True,
                "events": events,
                "elapsed_sec": time.perf_counter() - start,
            }
        write_json(destination, record)
        print(
            json.dumps(
                {
                    k: record.get(k)
                    for k in (
                        "case_id",
                        "arm",
                        "generation_calls",
                        "elapsed_sec",
                        "error",
                    )
                }
            ),
            flush=True,
        )

    jobs = [
        (r, a)
        for r in frozen["cases"]
        for a in ARMS
        if not only or r["case_id"] in only
    ]
    random.Random(20261021).shuffle(jobs)
    with ThreadPoolExecutor(max_workers=3) as executor:
        for future in as_completed([executor.submit(task, r, a) for r, a in jobs]):
            future.result()


def judge(out, frozen, *, workers=6):
    from eval.ls.groundedness import make_groundedness_evaluator
    from eval.ls.judge import make_citations_evaluator, make_correctness_evaluator

    llm = model_for(judge=True)
    calls = Calls(llm, llm.model_name, out / "calls")
    references = {r["case_id"]: r["reference"] for r in frozen["cases"]}

    def task(path, kind):
        record = json.loads(path.read_text())
        dest = out / f"{path.stem}-{kind}.json"
        if dest.exists() or record.get("generation_failed"):
            return

        class Model:
            n = 0

            def invoke(self, messages):
                self.n += 1
                return calls.invoke(llm, messages, path.stem, f"{kind}{self.n}")

        evaluator = {
            "correctness": make_correctness_evaluator,
            "citations": make_citations_evaluator,
            "groundedness": make_groundedness_evaluator,
        }[kind](Model())
        start = time.perf_counter()
        try:
            result = evaluator(record["inputs"], record, references[record["case_id"]])
            value = {
                "case_id": record["case_id"],
                "arm": record["arm"],
                "scores": result,
            }
        except Exception as exc:
            value = {
                "case_id": record["case_id"],
                "arm": record["arm"],
                "error": type(exc).__name__,
            }
        value["elapsed_sec"] = time.perf_counter() - start
        write_json(dest, value)
        print(
            json.dumps(
                {
                    "judged": path.stem,
                    "kind": kind,
                    "elapsed_sec": value["elapsed_sec"],
                    "error": value.get("error"),
                }
            ),
            flush=True,
        )

    jobs = [
        (out / f"{r['case_id']}-{a}.json", k)
        for r in frozen["cases"]
        for a in ARMS
        for k in ("correctness", "citations", "groundedness")
    ]
    random.Random(21102026).shuffle(jobs)
    with ThreadPoolExecutor(max_workers=workers) as executor:
        for future in as_completed([executor.submit(task, p, k) for p, k in jobs]):
            future.result()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("prepare", "generate", "judge"))
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--paid", action="store_true")
    parser.add_argument("--cases", nargs="*")
    parser.add_argument("--sidecar", type=Path)
    parser.add_argument("--workers", type=int, choices=range(1, 25), default=6)
    args = parser.parse_args()
    if args.action != "prepare" and not args.paid:
        parser.error("Live calls require --paid")
    args.out.mkdir(exist_ok=True, parents=True)
    bootstrap()
    if args.action == "prepare":
        prepare(args.out, sidecar_override=args.sidecar, cases=args.cases)
    else:
        frozen = json.loads((args.out / "frozen.json").read_text())
        if args.action == "generate":
            generate(args.out, frozen, only=args.cases)
        else:
            judge(args.out, frozen, workers=args.workers)


if __name__ == "__main__":
    main()
