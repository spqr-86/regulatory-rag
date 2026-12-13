"""Frozen G098 All/Jev diagnostic; prepare is offline, select/generate need --paid."""

# ANCHOR: exact saved 30-fragment context -> independent query/passage Jev scores
# -> unchanged blocks, retaining all available blocks of a selected numbered norm.
# Fresh All/Jev generation uses v11, low, Fireworks, cap 16000, no retries. This
# tests removal from existing partial windows, not reconstruction of full sources.

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import time
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[3]
OUT = Path(__file__).resolve().parent
SOURCE = ROOT / "eval/runs/generation_cap_probe2_2026-10-22"


def digest(text):
    return hashlib.sha256(text.encode()).hexdigest()


def write(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n")


def frozen(path, value):
    value = json.loads(json.dumps(value, ensure_ascii=False))
    if path.exists():
        assert json.loads(path.read_text()) == value, f"Frozen artifact changed: {path}"
    else:
        write(path, value)


def field(header, name):
    match = re.search(rf"(?:\[|; ){name}: ([^;\]]+)", header)
    return match.group(1) if match else None


def prepare():
    from eval.jev_client import JevRequest, NoulQuestion
    from src.infra.prompt_manager import PromptManager

    row = next(
        r
        for r in map(json.loads, (SOURCE / "outputs.jsonl").read_text().splitlines())
        if r["case_id"] == "G098"
    )
    context = row["outputs"]["context"]
    pieces = [p for p in re.split(r"(?m)(?=^\[\d+\] \()", context) if p]
    blocks = [p[:-2] if i < len(pieces) - 1 else p for i, p in enumerate(pieces)]
    assert len(blocks) == 30 and "\n\n".join(blocks) == context
    titles_path = (
        ROOT / "eval/runs/parent_jev_evidence_v1_2026-10-21/document-titles.json"
    )
    titles = json.loads(titles_path.read_text())
    policy = (ROOT / "eval/prompts/parent_jev_evidence_relevance.txt").read_text()
    units, requests = [], {}
    for i, block in enumerate(blocks, 1):
        header, text = block.split("\n", 1)
        source_label = field(header, "Источник")
        source = next(
            k
            for k in titles
            if k.removesuffix(".pdf").removesuffix(".md")
            == source_label.removesuffix(".md")
        )
        source_path = ROOT.parent / "regulatory-rag/source_docs" / source
        assert (
            hashlib.sha256(source_path.read_bytes()).hexdigest()
            == titles[source]["source_sha256"]
        )
        article, point = field(header, "Статья"), field(header, "Пункт")
        group = (
            f"{source}:article:{article}"
            if article
            else (f"{source}:point:{point}" if point else f"fragment:{i}")
        )
        completeness = field(header, "Полнота")
        complete = (
            True
            if completeness == "полная норма"
            else (False if completeness == "часть нормы" else None)
        )
        unit = {
            "id": i,
            "source": source,
            "group": group,
            "block": block,
            "text_sha256": digest(text),
            "parent_complete": complete,
        }
        units.append(unit)
        request = JevRequest(
            model="typesafe/jev-1.14-20261014",
            state={
                "query": row["inputs"]["question"],
                "passage": {
                    "source": source,
                    "document_title": titles[source]["title"],
                    "heading": field(header, "Раздел") or "",
                    "parent_complete": complete,
                    "text": text,
                },
            },
            questions={"relevant": NoulQuestion(instructions=policy)},
        )
        requests[str(i)] = request.model_dump(mode="json")
    prompt = PromptManager(str(ROOT / "prompts")).render(
        "generate_answer",
        version="v11",
        query=row["inputs"]["question"],
        context=context,
        passages_count=30,
    )
    assert digest(prompt).startswith("914bced7")
    source_manifest = json.loads((SOURCE / "manifest.json").read_text())
    template_sha = hashlib.sha256(
        (ROOT / "prompts/agents/generate_answer_v11.j2").read_bytes()
    ).hexdigest()
    assert (
        template_sha
        == source_manifest["prompt_sha256"]["prompts/agents/generate_answer_v11.j2"]
    )
    manifest = {
        "case_id": "G098",
        "source_outputs_sha256": hashlib.sha256(
            (SOURCE / "outputs.jsonl").read_bytes()
        ).hexdigest(),
        "query": row["inputs"]["question"],
        "context": context,
        "all_prompt": prompt,
        "all_prompt_sha256": digest(prompt),
        "template_sha256": template_sha,
        "policy_sha256": digest(policy),
        "threshold": 0.35,
        "units": units,
        "requests": requests,
        "limitations": [
            "Selector sees saved partial windows, not reconstructed full norms",
            "Tables may be removed as whole saved blocks in this diagnostic; production protection is unchanged",
            "No full legal-dependency closure; post-selection audit is required",
            "No reference answers or relevance labels are sent to Jev",
        ],
    }
    frozen(OUT / "manifest.json", manifest)
    print(
        "Prepared 30 source-bound requests, threshold 0.35, unchanged v11", flush=True
    )
    return manifest


def select(manifest):
    from eval.jev_client import JevClient, JevRequest, JevSettings
    from src.infra.prompt_manager import PromptManager

    client = JevClient(
        JevSettings(
            api_key=os.environ["OPENROUTER_API_KEY"],
            ceiling_usd=0.005,
            reserve_usd=0.001,
        ),
        OUT / "jev-calls",
    )
    scores = {}
    for unit in manifest["units"]:
        i = unit["id"]
        reply = client.invoke(
            JevRequest.model_validate(manifest["requests"][str(i)]), f"G098P{i:04d}"
        )
        scores[i] = reply.answers["relevant"].noul
        print("Jev", i, scores[i], flush=True)
    keep_groups = {
        u["group"]
        for u in manifest["units"]
        if scores[u["id"]] >= manifest["threshold"]
    }
    chosen = [u for u in manifest["units"] if u["group"] in keep_groups]
    assert chosen, "Empty selection"
    context = "\n\n".join(
        re.sub(r"^\[\d+\]", f"[{i}]", u["block"], count=1)
        for i, u in enumerate(chosen, 1)
    )
    prompt = PromptManager(str(ROOT / "prompts")).render(
        "generate_answer",
        version="v11",
        query=manifest["query"],
        context=context,
        passages_count=len(chosen),
    )
    selection = {
        "threshold": manifest["threshold"],
        "scores": scores,
        "selected_ids": [u["id"] for u in chosen],
        "all_context_chars": len(manifest["context"]),
        "selected_context_chars": len(context),
        "all_prompt_chars": len(manifest["all_prompt"]),
        "selected_prompt_chars": len(prompt),
        "context": context,
        "prompt": prompt,
        "prompt_sha256": digest(prompt),
        "jev_accounted_usd": client.accounted_cost(),
    }
    frozen(OUT / "selection.json", selection)
    print(
        "Selected",
        selection["selected_ids"],
        "chars",
        len(context),
        "Jev USD",
        client.accounted_cost(),
        flush=True,
    )


def generate(manifest):
    from langchain_core.messages import HumanMessage

    from src.infra.llm_factory import get_simple_llm
    from src.infra.parsers import extract_text
    from src.v7.usage import usage_from_response

    selection = json.loads((OUT / "selection.json").read_text())
    review = json.loads((OUT / "review.json").read_text())
    assert (
        review["selection_sha256"]
        == hashlib.sha256((OUT / "selection.json").read_bytes()).hexdigest()
        and review["ready"] is True
    )
    assert not any(
        OUT.glob("*.result.json")
    ), "Inspect prior paid journals before any new call"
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
    for arm, prompt in (("all", manifest["all_prompt"]), ("jev", selection["prompt"])):
        messages = [HumanMessage(content=prompt)]
        frozen(OUT / f"{arm}.request.json", llm._get_request_payload(messages))
        path = OUT / f"{arm}.result.json"
        with path.open("x") as stream:
            json.dump({"pending": True}, stream)
        started = time.perf_counter()
        try:
            reply = llm.invoke(messages)
        except Exception as exc:
            write(
                path,
                {
                    "error_type": type(exc).__name__,
                    "usage_unknown": True,
                    "elapsed_sec": time.perf_counter() - started,
                },
            )
            raise
        usage = usage_from_response(reply, llm.model_name, "generate")
        result = {
            "arm": arm,
            "prompt_sha256": digest(prompt),
            "elapsed_sec": time.perf_counter() - started,
            "usage": usage,
            "finish_reason": reply.response_metadata.get("finish_reason"),
            "answer": extract_text(reply.content).strip(),
            "response": reply.model_dump(mode="json"),
        }
        write(path, result)
        print(
            arm,
            result["finish_reason"],
            "reasoning",
            usage["reasoning_tokens"],
            "answer_chars",
            len(result["answer"]),
            "USD",
            usage.get("provider_cost_usd"),
            flush=True,
        )
        assert (
            usage["provider"] == "Fireworks"
            and usage.get("provider_cost_usd") is not None
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("prepare", "select", "generate"))
    parser.add_argument("--paid", action="store_true")
    args = parser.parse_args()
    if args.stage != "prepare" and not args.paid:
        parser.error("select/generate require --paid")
    load_dotenv(ROOT / ".env")
    for name in ("LANGCHAIN_TRACING_V2", "LANGSMITH_TRACING", "LANGSMITH_OTEL_ENABLED"):
        os.environ[name] = "false"
    os.environ["SIMPLE_LLM_PROVIDER"] = "openrouter"
    os.environ["SIMPLE_REASONING_EFFORT"] = "low"
    os.environ["OPENROUTER_MAX_TOKENS"] = "16000"
    manifest = prepare()
    if args.stage == "select":
        select(manifest)
    elif args.stage == "generate":
        generate(manifest)


if __name__ == "__main__":
    main()
