"""Three identical G098 calls, preserving the HTTP response before parsing."""

# ANCHOR: frozen request -> three sequential raw OpenRouter responses and local
# parser comparisons. No retrieval/tracing/retries; pending journals forbid a
# second paid execution. A $0.04 reservation per call guards a $0.12 ledger.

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
from pydantic import BaseModel, ConfigDict, Field

ROOT = Path(__file__).resolve().parents[3]
OUT = Path(__file__).resolve().parent
SOURCE = ROOT / "eval/runs/G098_reasoning_low_off_2026-10-22/low.request.json"
RESERVE = 0.04
CEILING = 0.12
COUNT = 3


class Message(BaseModel):
    model_config = ConfigDict(extra="allow")
    content: str | None = None
    reasoning: str | None = None
    reasoning_content: str | None = None
    reasoning_details: list[dict] | None = None


class Choice(BaseModel):
    model_config = ConfigDict(extra="allow")
    finish_reason: str | None
    message: Message


class Usage(BaseModel):
    model_config = ConfigDict(extra="allow")
    prompt_tokens: int
    completion_tokens: int
    cost: float = Field(ge=0, allow_inf_nan=False)


class RawReply(BaseModel):
    model_config = ConfigDict(extra="allow")
    id: str
    model: str
    provider: str
    choices: list[Choice] = Field(min_length=1)
    usage: Usage


def save(path: Path, data: object) -> None:
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--paid", action="store_true")
    args = parser.parse_args()
    frozen_bytes = SOURCE.read_bytes()
    request = json.loads(frozen_bytes)
    assert request["model"] == "deepseek/deepseek-v4.1-flash"
    assert request["extra_body"] == {
        "reasoning": {"effort": "low"},
        "provider": {
            "only": ["fireworks"],
            "allow_fallbacks": False,
            "require_parameters": True,
        },
    }
    assert request["max_completion_tokens"] == 16000
    assert request["temperature"] == 0 and request["stream"] is False
    assert len(request["messages"]) == 1
    assert hashlib.sha256(request["messages"][0]["content"].encode()).hexdigest() == (
        "914bced71625ca447479c6dd56324ab3472eb216e808f86c61e065b654d11459"
    )
    wire_expected = copy.deepcopy(request)
    wire_expected.update(wire_expected.pop("extra_body"))
    manifest = {
        "source": str(SOURCE),
        "source_sha256": hashlib.sha256(frozen_bytes).hexdigest(),
        "request": request,
        "calls": COUNT,
        "transport_retries": 0,
        "timeout_sec": 120,
        "stream": False,
        "ceiling_usd": CEILING,
        "reservation_per_call_usd": RESERVE,
        "reasoning_exclusion": "unchanged; not set in original request",
    }
    manifest_path = OUT / "manifest.json"
    if manifest_path.exists():
        assert json.loads(manifest_path.read_text()) == manifest
    else:
        save(manifest_path, manifest)
    print("Prepared: three identical frozen requests; raw HTTP capture", flush=True)
    if not args.paid:
        return
    load_dotenv(ROOT / ".env")
    for key in ("LANGCHAIN_TRACING_V2", "LANGSMITH_TRACING", "LANGSMITH_OTEL_ENABLED"):
        os.environ[key] = "false"
    os.environ["SIMPLE_LLM_PROVIDER"] = "openrouter"
    os.environ["SIMPLE_REASONING_EFFORT"] = "low"

    from src.infra.llm_factory import get_simple_llm
    from src.infra.parsers import extract_text

    llm = get_simple_llm(model_name=request["model"], max_tokens=16000, temperature=0)
    client = llm.root_client.with_options(max_retries=0, timeout=120)
    assert str(client.base_url).rstrip("/") == "https://openrouter.ai/api/v1"
    with (OUT / "paid-started.json").open("x") as handle:
        json.dump({"started_at": datetime.now(timezone.utc).isoformat()}, handle)
    results = []
    spent = 0.0
    for index in range(1, COUNT + 1):
        if spent + RESERVE > CEILING + 1e-12:
            raise RuntimeError("Budget reservation exceeds ceiling; stopped")
        stem = OUT / f"repeat-{index}"
        save(stem.with_suffix(".pending.json"), {"reserved_usd": RESERVE})
        started = time.perf_counter()
        try:
            raw = client.chat.completions.with_raw_response.create(**request)
            elapsed = time.perf_counter() - started
            # Preserve exact HTTP bytes before SDK/Pydantic/LangChain transforms.
            stem.with_suffix(".raw.json").write_bytes(raw.content)
            actual_wire = json.loads(raw.http_response.request.content)
            save(stem.with_suffix(".request.json"), actual_wire)
            save(
                stem.with_suffix(".http.json"),
                {
                    "status": raw.status_code,
                    "headers": {
                        key: value
                        for key, value in raw.headers.items()
                        if key.lower()
                        in {"content-type", "x-request-id", "x-openrouter-request-id"}
                    },
                },
            )
            assert (
                actual_wire == wire_expected
            ), "Actual request differs from frozen body"
            data = json.loads(raw.content)
            reply = RawReply.model_validate(data)
            assert reply.provider.casefold() == "fireworks"
            spent += reply.usage.cost
            choice = reply.choices[0]
            message = choice.message
            parsed = llm._create_chat_result(raw.parse()).generations[0].message
            parsed_answer = extract_text(parsed.content).strip()
            raw_answer = (message.content or "").strip()
            result = {
                "repeat": index,
                "request_id": reply.id,
                "provider": reply.provider,
                "model": reply.model,
                "elapsed_sec": elapsed,
                "finish_reason": choice.finish_reason,
                "usage": data["usage"],
                "raw_message_keys": list(data["choices"][0]["message"]),
                "raw_content_chars": len(raw_answer),
                "raw_reasoning_chars": len(message.reasoning or ""),
                "raw_reasoning_content_chars": len(message.reasoning_content or ""),
                "reasoning_detail_types": [
                    item.get("type") for item in message.reasoning_details or []
                ],
                "parsed_content_matches_raw": parsed_answer == raw_answer,
                "parsed_message": parsed.model_dump(mode="json"),
                "provider_cost_usd": reply.usage.cost,
            }
            save(stem.with_suffix(".result.json"), result)
            results.append(result)
            save(
                OUT / "summary.json",
                {
                    "completed": len(results),
                    "provider_cost_usd": spent,
                    "results": results,
                },
            )
            print(
                index,
                choice.finish_reason,
                "content_chars",
                len(raw_answer),
                "reasoning_chars",
                result["raw_reasoning_chars"],
                "parser_matches",
                result["parsed_content_matches_raw"],
                "usd",
                reply.usage.cost,
                flush=True,
            )
            if spent > CEILING or reply.usage.cost > RESERVE:
                raise RuntimeError("Cost exceeded reservation; stopped")
        except Exception as exc:
            response = getattr(exc, "response", None)
            if response is not None:
                stem.with_suffix(".error-body.txt").write_bytes(response.content)
            save(stem.with_suffix(".error.json"), {"type": type(exc).__name__})
            raise


if __name__ == "__main__":
    main()
