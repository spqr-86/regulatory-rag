"""Frozen G098 prompt: exactly one low and one off call through the shared client."""

# ANCHOR: saved G098 context + unchanged v11 -> identical request bodies except
# reasoning, pinned Fireworks, cap 16000, no transport/bridge retries. Default
# invocation prepares local artifacts; --paid performs the authorized two calls.

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import os
import time
from datetime import datetime, timezone
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[3]
OUT = Path(__file__).resolve().parent
SOURCE = ROOT / "eval/runs/generation_cap_probe2_2026-10-22"


def digest(text):
    return hashlib.sha256(text.encode()).hexdigest()


def write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--paid", action="store_true")
    args = parser.parse_args()
    load_dotenv(ROOT / ".env")
    for key in ("LANGCHAIN_TRACING_V2", "LANGSMITH_TRACING", "LANGSMITH_OTEL_ENABLED"):
        os.environ[key] = "false"
    os.environ["SIMPLE_LLM_PROVIDER"] = "openrouter"
    os.environ["SIMPLE_REASONING_EFFORT"] = "low"
    os.environ["OPENROUTER_MAX_TOKENS"] = "16000"

    from langchain_core.messages import HumanMessage

    from src.infra.llm_factory import get_simple_llm
    from src.infra.parsers import extract_text
    from src.infra.prompt_manager import PromptManager
    from src.v7.usage import usage_from_response

    source_manifest = json.loads((SOURCE / "manifest.json").read_text())
    row = next(
        r
        for r in map(json.loads, (SOURCE / "outputs.jsonl").read_text().splitlines())
        if r["case_id"] == "G098"
    )
    context = row["outputs"]["context"]
    template = ROOT / "prompts/agents/generate_answer_v11.j2"
    template_digest = hashlib.sha256(template.read_bytes()).hexdigest()
    assert (
        template_digest
        == source_manifest["prompt_sha256"]["prompts/agents/generate_answer_v11.j2"]
    )
    prompt = PromptManager(str(ROOT / "prompts")).render(
        "generate_answer",
        version="v11",
        query=row["inputs"]["question"],
        context=context,
        passages_count=30,
    )
    # Matches the generator render logged in the source two-case run.
    assert digest(prompt).startswith("914bced7")
    messages = [HumanMessage(content=prompt)]
    models, requests = {}, {}
    for arm in ("low", "off"):
        llm = get_simple_llm(
            model_name="deepseek/deepseek-v4.1-flash",
            thinking_budget=4096 if arm == "low" else 0,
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
        models[arm] = llm
        requests[arm] = llm._get_request_payload(messages)
    assert requests["low"]["extra_body"]["reasoning"] == {"effort": "low"}
    assert requests["off"]["extra_body"]["reasoning"] == {"enabled": False}
    normalized = copy.deepcopy(requests)
    for arm in normalized:
        del normalized[arm]["extra_body"]["reasoning"]
    assert normalized["low"] == normalized["off"]
    manifest = {
        "case_id": "G098",
        "source_outputs_sha256": hashlib.sha256(
            (SOURCE / "outputs.jsonl").read_bytes()
        ).hexdigest(),
        "template_sha256": template_digest,
        "context_sha256": digest(context),
        "prompt_sha256": digest(prompt),
        "context_chars": len(context),
        "prompt_chars": len(prompt),
        "calls_per_arm": 1,
        "order": ["low", "off"],
        "transport_retries": 0,
        "timeout_sec": 120,
        "cap": 16000,
        "only_request_difference": "extra_body.reasoning",
    }
    for name, value in {
        "manifest.json": manifest,
        "low.request.json": requests["low"],
        "off.request.json": requests["off"],
    }.items():
        path = OUT / name
        if path.exists():
            assert (
                json.loads(path.read_text()) == value
            ), f"Frozen input changed: {name}"
        else:
            write_json(path, value)
    print(
        "Prepared: same prompt/provider/model/cap; reasoning is the only request difference",
        flush=True,
    )
    if not args.paid:
        return
    # Refuse automatic resume/repeat: unknown prior requests must not be billed twice.
    assert not any(
        OUT.glob("*.result.json")
    ), "Existing paid journals: inspect before any new call"
    for arm in ("low", "off"):
        path = OUT / f"{arm}.result.json"
        with path.open("x") as handle:
            json.dump(
                {"pending": True, "started_at": datetime.now(timezone.utc).isoformat()},
                handle,
            )
        started = time.perf_counter()
        try:
            reply = models[arm].invoke(messages)
        except Exception as exc:
            write_json(
                path,
                {
                    "error_type": type(exc).__name__,
                    "usage_unknown": True,
                    "elapsed_sec": time.perf_counter() - started,
                },
            )
            raise
        usage = usage_from_response(reply, models[arm].model_name, "generate")
        result = {
            "arm": arm,
            "prompt_sha256": digest(prompt),
            "elapsed_sec": time.perf_counter() - started,
            "usage": usage,
            "finish_reason": reply.response_metadata.get("finish_reason"),
            "answer": extract_text(reply.content).strip(),
            "response": reply.model_dump(mode="json"),
        }
        write_json(path, result)
        print(
            arm,
            result["finish_reason"],
            "reasoning",
            usage["reasoning_tokens"],
            "answer_chars",
            len(result["answer"]),
            "provider_usd",
            usage.get("provider_cost_usd"),
            flush=True,
        )
        if usage.get("provider", "").casefold() != "fireworks":
            raise RuntimeError("Unexpected serving provider; comparison stopped")
        if usage.get("provider_cost_usd") is None:
            raise RuntimeError("Unknown billed cost; comparison stopped")


if __name__ == "__main__":
    main()
