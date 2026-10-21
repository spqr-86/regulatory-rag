"""Two-call parent probe: draft + needs → code reads parents → fresh second context.

ANCHOR: fixed8 frozen retrieval + v3 sidecar → stage1 JSON (draft, keep, needs) →
kept originals + complete linked norms, renumbered, no first-call history → stage2.
At most two generator calls per question; empty needs returns the draft.
`measure` is offline (no API): stage-2 sizes from recorded ReAct requests.
Live calls need --paid and stop on provider-reported cost, not the local rate card.
"""

from __future__ import annotations

import argparse
import copy
import importlib.resources
import json
import re
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path

from jinja2 import Environment, StrictUndefined, meta
from pydantic import BaseModel, ConfigDict, Field, PositiveInt

from eval.parent_react_probe import bootstrap, expand_requested, model_for, write_json
from src.indexing.parent_context import ParentSidecar, replace_from_sidecar
from src.v7.context_format import format_generation_context

ROOT = Path(__file__).resolve().parents[1]
FIXED8 = ROOT / "eval/runs/parent_all_vs_react_fixed8_2026-10-21"
DEFAULT_OUT = ROOT / "eval/runs/parent_fresh_probe_2026-10-21"
STAGE_VARIABLES = {
    "parent_fresh_stage1.j2": {"max_fragments"},
    "parent_fresh_stage2.j2": set(),
}


class Need(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    fragment_id: PositiveInt
    reason: str = Field(min_length=1, max_length=500)


class FirstPass(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    draft: str = Field(min_length=1)
    keep_fragment_ids: list[PositiveInt] = Field(max_length=30)
    needs: list[Need] = Field(max_length=24)


@dataclass(frozen=True)
class FreshContext:
    passages: list[dict]
    numbering: dict[int, int]
    events: list[dict] = field(default_factory=list)


def render_stage(template_name: str, **variables) -> str:
    template = (
        importlib.resources.files("eval")
        .joinpath("prompts/" + template_name)
        .read_text()
    )
    env = Environment(undefined=StrictUndefined, autoescape=False)
    declared = meta.find_undeclared_variables(env.parse(template))
    if declared != STAGE_VARIABLES[template_name] or set(variables) != declared:
        raise ValueError("Stage template/variables contract mismatch")
    return env.from_string(template).render(**variables)


def parse_first_pass(content: str) -> FirstPass:
    text = content.strip()
    if fenced := re.fullmatch(r"```(?:json)?\s*(.*?)\s*```", text, re.S):
        text = fenced.group(1)
    return FirstPass.model_validate_json(text)


def _normalized(text: str) -> str:
    return re.sub(r"[\W_]+", " ", text).strip().lower()


def build_fresh(initial, first: FirstPass, sidecar, *, max_passages=30) -> FreshContext:
    """Selected originals keep their order; complete parents of needs follow them."""
    events = []
    wanted = []
    for fragment_id in dict.fromkeys(
        [*first.keep_fragment_ids, *(n.fragment_id for n in first.needs)]
    ):
        if 1 <= fragment_id <= len(initial):
            wanted.append(fragment_id)
        else:
            events.append({"fragment_id": fragment_id, "status": "unknown_fragment"})
    kept_ids = sorted(wanted)
    numbering = {old: new for new, old in enumerate(kept_ids, start=1)}
    kept = [copy.deepcopy(initial[i - 1]) for i in kept_ids]
    expanded, expansion = expand_requested(
        kept,
        [numbering[n.fragment_id] for n in first.needs if n.fragment_id in numbering],
        sidecar,
        max_passages=max_passages,
    )
    # Exact dedup misses a norm already pasted inside a kept chunk under its heading.
    evidence = [_normalized(p.get("text", "")) for p in kept]
    added = iter(expanded[len(kept) :])
    result = list(kept)
    for event in expansion:
        if event["status"] != "loaded":
            events.append(event)
            continue
        parent = next(added)
        body = _normalized(parent.get("text", ""))
        if body and any(body in text for text in evidence):
            events.append({**event, "status": "contained_in_evidence"})
        else:
            result.append(parent)
            events.append(event)
    return FreshContext(result, numbering, events)


def remap_draft(draft: str, numbering: dict[int, int]) -> str:
    """Rewrite draft fragment numbers to the fresh list; removed ones become «?»."""

    def numbers(match):
        return match.group(1) + re.sub(
            r"\d+",
            lambda n: str(numbering.get(int(n.group()), "?")),
            match.group(2),
        )

    return re.sub(r"(Фрагмент\w*\s+)(\d+(?:\s*(?:,|и|–|-)\s*\d+)*)", numbers, draft)


class ProviderCostCalls:
    """Stop on provider-reported cost; pending or unknown cost counts as the reserve."""

    def __init__(self, directory: Path, *, ceiling: float, reserve: float):
        self.directory, self.ceiling, self.reserve = directory, ceiling, reserve
        self.directory.mkdir(parents=True, exist_ok=True)
        self.lock = threading.Lock()

    def spent(self) -> float:
        total = 0.0
        for path in self.directory.glob("*.json"):
            cost = json.loads(path.read_text()).get("provider_cost_usd")
            total += self.reserve if cost is None else cost
        return total

    def invoke(self, model, messages, key, node):
        path = self.directory / f"{key}-{node}.json"
        with self.lock:
            if path.exists():
                raise RuntimeError(f"Duplicate paid call refused: {path.name}")
            if self.spent() + self.reserve >= self.ceiling:
                raise RuntimeError("Provider-cost ceiling reached")
            # The pending record holds the reservation for concurrent callers.
            write_json(path, {"pending": True, "provider_cost_usd": None})
        started = time.perf_counter()
        try:
            reply = model.invoke(messages)
        except Exception as exc:
            write_json(
                path,
                {
                    "error": type(exc).__name__,
                    "provider_cost_usd": None,
                    "cost_unknown": True,
                    "elapsed_sec": time.perf_counter() - started,
                },
            )
            raise
        cost = ((reply.response_metadata or {}).get("token_usage") or {}).get("cost")
        write_json(
            path,
            {
                "provider_cost_usd": cost,
                "cost_unknown": cost is None,
                "usage_metadata": getattr(reply, "usage_metadata", None),
                "elapsed_sec": time.perf_counter() - started,
                "content": reply.content,
                "response_metadata": reply.response_metadata,
            },
        )
        if reply.response_metadata.get("finish_reason") == "length":
            raise RuntimeError("Model response reached output cap")
        return reply


def _prompt(frozen, row, passages):
    return (
        frozen["prompt"]
        .replace("__QUESTION__", row["inputs"]["question"])
        .replace("__COUNT__", str(len(passages)))
        .replace("__CONTEXT__", format_generation_context(passages))
    )


def _stage1_messages(frozen, row, initial, policy):
    from langchain_core.messages import HumanMessage, SystemMessage

    return [
        SystemMessage(content=policy),
        HumanMessage(content=_prompt(frozen, row, initial)),
    ]


def _stage2_messages(frozen, row, fresh: FreshContext, draft, policy):
    from langchain_core.messages import HumanMessage, SystemMessage

    return [
        SystemMessage(content=policy),
        HumanMessage(content=_prompt(frozen, row, fresh.passages)),
        HumanMessage(content="Черновик первого шага:\n" + draft),
    ]


def _initial(row, sidecar):
    from src.v7.hard_gates import sanitize_for_llm

    rule = replace_from_sidecar(copy.deepcopy(row["passages"]), sidecar, mode="rule")
    return [{**p, "text": sanitize_for_llm(p["text"])} for p in rule]


def _load_fixed8():
    frozen = json.loads((FIXED8 / "frozen.json").read_text())
    sidecar = ParentSidecar.model_validate_json((FIXED8 / "sidecar.json").read_bytes())
    return frozen, sidecar


def measure(out: Path):
    """Offline: stage-2 size if stage 1 asked what recorded ReAct asked, two keep bounds."""
    frozen, sidecar = _load_fixed8()
    stage1 = render_stage("parent_fresh_stage1.j2", max_fragments=24)
    stage2 = render_stage("parent_fresh_stage2.j2")
    rows = []
    for row in frozen["cases"]:
        case = row["case_id"]
        react = json.loads((FIXED8 / f"{case}-react.json").read_text())
        g0 = json.loads((FIXED8 / f"calls/{case}-react-generate0.json").read_text())
        g1_path = FIXED8 / f"calls/{case}-react-generate1.json"
        g1 = json.loads(g1_path.read_text()) if g1_path.exists() else None
        initial = _initial(row, sidecar)
        first_chars = sum(
            len(m.content) for m in _stage1_messages(frozen, row, initial, stage1)
        )
        # Chars→tokens ratio of this case's own first ReAct call (same text family).
        ratio = g0["usage"]["prompt_tokens"] / first_chars
        requested = [e["fragment_id"] for e in react["events"] if "fragment_id" in e]
        record = {
            "case_id": case,
            "react_requested": requested,
            "react_stage2_input_tokens": g1["usage"]["prompt_tokens"] if g1 else None,
            "stage1_chars": first_chars,
        }
        if requested:
            needs = [
                {"fragment_id": i, "reason": "recorded ReAct request"}
                for i in dict.fromkeys(requested)
            ]
            draft = react["answer"]  # length proxy for a real draft
            for bound, keep in (
                ("keep_all", list(range(1, len(initial) + 1))),
                ("keep_needs", []),
            ):
                first = FirstPass(draft=draft, keep_fragment_ids=keep, needs=needs)
                fresh = build_fresh(initial, first, sidecar)
                messages = _stage2_messages(
                    frozen, row, fresh, remap_draft(draft, fresh.numbering), stage2
                )
                chars = sum(len(m.content) for m in messages)
                record[bound] = {
                    "passages": len(fresh.passages),
                    "stage2_chars": chars,
                    "stage2_tokens_est": round(chars * ratio),
                    "statuses": [e["status"] for e in fresh.events],
                }
        rows.append(record)
    summary = {
        "react_stage2_tokens": sum(
            r["react_stage2_input_tokens"] or 0 for r in rows if r["react_requested"]
        ),
        **{
            f"fresh_{bound}_tokens_est": sum(
                r[bound]["stage2_tokens_est"] for r in rows if bound in r
            )
            for bound in ("keep_all", "keep_needs")
        },
        "limitations": [
            "needs = recorded ReAct get_parent ids; a real stage 1 may ask differently",
            "draft = recorded ReAct final answer, used only as a length proxy",
            "tokens estimated from each case's own ReAct first-call chars→tokens ratio",
            "stage-1 JSON instruction not exercised against a model",
        ],
    }
    out.mkdir(parents=True, exist_ok=True)
    write_json(out / "offline-measure.json", {"cases": rows, "summary": summary})
    print(json.dumps(summary, ensure_ascii=False, indent=2))


def generate(out: Path, *, cases, ceiling: float, reserve: float):
    from src.infra.parsers import extract_text

    frozen, sidecar = _load_fixed8()
    llm = model_for()
    calls = ProviderCostCalls(out / "calls", ceiling=ceiling, reserve=reserve)
    stage1 = render_stage("parent_fresh_stage1.j2", max_fragments=24)
    stage2 = render_stage("parent_fresh_stage2.j2")
    for row in frozen["cases"]:
        case = row["case_id"]
        destination = out / f"{case}-fresh.json"
        if (cases and case not in cases) or destination.exists():
            continue
        initial = _initial(row, sidecar)
        record = {"case_id": case, "arm": "fresh", "inputs": row["inputs"]}
        try:
            reply = calls.invoke(
                llm, _stage1_messages(frozen, row, initial, stage1), case, "stage1"
            )
            first = parse_first_pass(extract_text(reply.content))
            record["first_pass"] = first.model_dump()
            final, answer = initial, first.draft
            if first.needs:
                fresh = build_fresh(initial, first, sidecar)
                draft = remap_draft(first.draft, fresh.numbering)
                reply = calls.invoke(
                    llm,
                    _stage2_messages(frozen, row, fresh, draft, stage2),
                    case,
                    "stage2",
                )
                answer = extract_text(reply.content).strip()
                final = fresh.passages
                record |= {"events": fresh.events, "numbering": fresh.numbering}
            if not answer:
                raise ValueError("Empty answer")
            record |= {
                "answer": answer,
                "context": format_generation_context(final),
                "final_passages": final,
                "generation_calls": 2 if first.needs else 1,
            }
        except Exception as exc:
            record |= {
                "error": f"{type(exc).__name__}: {exc}",
                "generation_failed": True,
            }
        write_json(destination, record)
        print(
            json.dumps(
                {k: record.get(k) for k in ("case_id", "generation_calls", "error")}
            ),
            flush=True,
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("measure", "generate"))
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--paid", action="store_true")
    parser.add_argument("--cases", nargs="*")
    parser.add_argument("--ceiling", type=float, default=0.10)
    parser.add_argument("--reserve", type=float, default=0.01)
    args = parser.parse_args()
    if args.action == "measure":
        measure(args.out)
        return
    if not args.paid:
        parser.error("Live calls require --paid")
    bootstrap()
    generate(args.out, cases=args.cases, ceiling=args.ceiling, reserve=args.reserve)


if __name__ == "__main__":
    main()
