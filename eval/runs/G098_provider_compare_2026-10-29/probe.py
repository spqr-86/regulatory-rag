"""Six frozen G098 calls comparing Fireworks and Together through OpenRouter."""

# ANCHOR: fixed source prompt -> alternating provider calls -> exact HTTP bytes,
# billed-cost journals and a local summary. No retries, retrieval or tracing;
# unknown cost or a failed invariant stops the run. Paid runs are exclusive.

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import os
import re
import time
import urllib.request
from collections import Counter
from datetime import datetime, timezone
from decimal import Decimal
from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field

ROOT = Path(__file__).resolve().parents[3]
OUT = Path(__file__).resolve().parent
SOURCE = ROOT / "eval/runs/G098_raw_repeats_2026-10-22/repeat-1.request.json"
PROMPT_HASH = "914bced71625ca447479c6dd56324ab3472eb216e808f86c61e065b654d11459"
MODEL = "deepseek/deepseek-v4.1-flash"
PROVIDERS = {"fireworks": "Fireworks", "together": "Together"}
ORDER = ("fireworks", "together", "together", "fireworks", "fireworks", "together")
CEILING = Decimal("0.30")
RESERVE = Decimal("0.05")
METADATA_URL = f"https://openrouter.ai/api/v1/models/{MODEL}/endpoints"


class Message(BaseModel):
    model_config = ConfigDict(extra="allow")
    content: str | None = None
    reasoning: str | None = None
    reasoning_content: str | None = None


class Choice(BaseModel):
    model_config = ConfigDict(extra="allow")
    finish_reason: str | None
    message: Message


class Usage(BaseModel):
    model_config = ConfigDict(extra="allow")
    cost: Decimal | None = Field(default=None, ge=0, allow_inf_nan=False)
    prompt_tokens: int = Field(ge=0)
    completion_tokens: int = Field(ge=0)


class Reply(BaseModel):
    model_config = ConfigDict(extra="allow")
    id: str
    model: str
    provider: str
    usage: Usage
    choices: list[Choice] = Field(min_length=1)


def save(path: Path, value: object) -> None:
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n")


def requests() -> list[dict]:
    source = json.loads(SOURCE.read_bytes())
    assert source["model"] == MODEL
    assert source["max_completion_tokens"] == 16000
    assert source["temperature"] == 0 and source["stream"] is False
    assert source["reasoning"] == {"effort": "low"}
    assert len(source["messages"]) == 1
    prompt = source["messages"][0]["content"]
    assert hashlib.sha256(prompt.encode()).hexdigest() == PROMPT_HASH
    # Conservative token estimate: one token per UTF-8 byte plus message overhead.
    upper_cost = Decimal(len(prompt.encode()) + 1000) * Decimal("0.0000003")
    upper_cost += Decimal(16000) * Decimal("0.0000012")
    assert upper_cost <= RESERVE
    result = []
    for provider in ORDER:
        body = copy.deepcopy(source)
        body["provider"] = {
            "only": [provider],
            "ignore": ["fireworks/us", "fireworks/spot"],
            "allow_fallbacks": False,
            "require_parameters": True,
            "max_price": {"prompt": 0.3, "completion": 1.2},
        }
        result.append(body)
    return result


def prepare(out: Path) -> dict:
    out.mkdir(parents=True, exist_ok=True)
    manifest = {
        "source": str(SOURCE),
        "source_sha256": hashlib.sha256(SOURCE.read_bytes()).hexdigest(),
        "prompt_sha256": PROMPT_HASH,
        "order": list(ORDER),
        "ceiling_usd": str(CEILING),
        "reservation_per_call_usd": str(RESERVE),
        "transport_retries": 0,
        "timeout_sec": 120,
        "requests": requests(),
        "difference_from_historical": "provider routing only: ignore variants and max_price",
        "limitation": "Both arms use OpenRouter; serving revision/effort implementation may differ",
    }
    path = out / "manifest.json"
    if path.exists():
        if json.loads(path.read_text()) != manifest:
            raise RuntimeError("Manifest differs; refusing to overwrite")
    else:
        save(path, manifest)
    return manifest


def check_metadata(out: Path) -> None:
    with urllib.request.urlopen(METADATA_URL, timeout=20) as response:
        payload = json.load(response)
    save(out / "endpoints.json", payload)
    endpoints = payload["data"]["endpoints"]
    for provider in PROVIDERS:
        endpoint = next(item for item in endpoints if item.get("tag") == provider)
        # This is a diagnostic of the pinned path, not a production health gate.
        # The observed -2 snapshot still reports successful recent requests;
        # record it as a confound and let the bounded API request decide.
        if endpoint["status"] not in (0, -2):
            raise RuntimeError(f"Unsupported endpoint status for {provider}")
        print(
            f"Metadata {provider}: status={endpoint['status']}, "
            f"uptime5m={endpoint.get('uptime_last_5m')}",
            flush=True,
        )
        assert {"reasoning", "temperature", "max_tokens"} <= set(
            endpoint["supported_parameters"]
        )
        assert Decimal(endpoint["pricing"]["prompt"]) <= Decimal("0.0000003")
        assert Decimal(endpoint["pricing"]["completion"]) <= Decimal("0.0000012")
    print(
        "Metadata checked: Fireworks and Together support the frozen parameters",
        flush=True,
    )


def run(out: Path, client) -> dict:
    manifest = prepare(out)
    with (out / "paid-started.json").open("x") as handle:
        json.dump({"started_at": datetime.now(timezone.utc).isoformat()}, handle)
    spent = Decimal("0")
    results = []
    by_provider = {
        key: {"calls": 0, "answered": 0, "empty_length": 0, "provider_cost_usd": 0.0}
        for key in PROVIDERS
    }
    for number, (provider, body) in enumerate(
        zip(ORDER, manifest["requests"], strict=True), 1
    ):
        if spent + RESERVE > CEILING:
            raise RuntimeError("Insufficient remaining budget reservation")
        stem = out / f"call-{number:02d}"
        journal = {
            "state": "pending",
            "provider": provider,
            "reserved_usd": float(RESERVE),
        }
        save(stem.with_suffix(".journal.json"), journal)
        started = time.perf_counter()
        try:
            sdk_body = copy.deepcopy(body)
            sdk_body["extra_body"] = {
                key: sdk_body.pop(key) for key in ("reasoning", "provider")
            }
            raw = client.chat.completions.with_raw_response.create(**sdk_body)
            elapsed = time.perf_counter() - started
            stem.with_suffix(".raw.json").write_bytes(raw.content)
            stem.with_suffix(".request-body.json").write_bytes(
                raw.http_response.request.content
            )
            actual = json.loads(raw.http_response.request.content)
            save(stem.with_suffix(".request.json"), actual)
            save(
                stem.with_suffix(".http.json"),
                {
                    "status": raw.status_code,
                    "headers": {
                        k: v
                        for k, v in raw.headers.items()
                        if k.lower()
                        in {"content-type", "x-request-id", "x-openrouter-request-id"}
                    },
                },
            )
            reply = Reply.model_validate_json(raw.content)
            if reply.usage.cost is None:
                raise RuntimeError(
                    "Missing provider cost; preserving reservation and stopping"
                )
            cost = reply.usage.cost
            spent += cost
            journal.update(
                state="billed", provider_cost_usd=float(cost), request_id=reply.id
            )
            save(stem.with_suffix(".journal.json"), journal)
            # Save all known billing before checking route/format invariants.
            if cost > RESERVE or spent > CEILING:
                raise RuntimeError("Provider cost exceeded reservation")
            if (
                actual != body
                or reply.provider.casefold() != PROVIDERS[provider].casefold()
            ):
                raise RuntimeError(
                    "Actual request/provider differs from the prepared arm"
                )
            if not reply.model.startswith(MODEL):
                raise RuntimeError("Unexpected response model")
            choice = reply.choices[0]
            msg = choice.message
            reasoning = msg.reasoning or msg.reasoning_content or ""
            paragraphs = [
                part.strip()
                for part in re.split(r"\n\s*\n", reasoning)
                if len(part.strip()) > 80
            ]
            counts = Counter(paragraphs)
            answer = msg.content or ""
            result = {
                "call": number,
                "arm": provider,
                "request_id": reply.id,
                "actual_provider": reply.provider,
                "response_model": reply.model,
                "finish_reason": choice.finish_reason,
                "elapsed_sec": elapsed,
                "content_chars": len(answer),
                "reasoning_chars": len(reasoning),
                "long_paragraphs": len(paragraphs),
                "unique_long_paragraphs": len(counts),
                "max_exact_paragraph_occurrences": max(counts.values(), default=0),
                "usage": reply.usage.model_dump(mode="json"),
                "provider_cost_usd": float(cost),
                "raw_sha256": hashlib.sha256(raw.content).hexdigest(),
            }
            save(stem.with_suffix(".result.json"), result)
            results.append(result)
            group = by_provider[provider]
            group["calls"] += 1
            group["answered"] += bool(answer.strip())
            group["empty_length"] += (
                not answer.strip() and choice.finish_reason == "length"
            )
            group["provider_cost_usd"] += float(cost)
            summary = {
                "completed": len(results),
                "provider_cost_usd": float(spent),
                "by_provider": by_provider,
                "results": results,
                "quality_evaluated": False,
                "direct_fireworks_tested": False,
            }
            save(out / "summary.json", summary)
            print(
                json.dumps(
                    {
                        key: result[key]
                        for key in (
                            "call",
                            "arm",
                            "finish_reason",
                            "content_chars",
                            "elapsed_sec",
                            "provider_cost_usd",
                        )
                    }
                ),
                flush=True,
            )
        except Exception as exc:
            response = getattr(exc, "response", None)
            if response is not None:
                stem.with_suffix(".error-body.txt").write_bytes(response.content)
            if journal["state"] == "pending":
                journal["state"] = "unknown"
            journal["error_type"] = type(exc).__name__
            save(stem.with_suffix(".journal.json"), journal)
            raise
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--paid", action="store_true")
    args = parser.parse_args()
    prepare(OUT)
    print("Prepared: six G098 calls; ceiling $0.30; no retries", flush=True)
    if not args.paid:
        return
    if (OUT / "paid-started.json").exists():
        raise FileExistsError("Paid run already started; do not replay")
    from dotenv import load_dotenv

    load_dotenv(ROOT / ".env")
    for key in ("LANGCHAIN_TRACING_V2", "LANGSMITH_TRACING", "LANGSMITH_OTEL_ENABLED"):
        os.environ[key] = "false"
    os.environ["SIMPLE_LLM_PROVIDER"] = "openrouter"
    os.environ["SIMPLE_REASONING_EFFORT"] = "low"
    from src.infra.llm_factory import get_simple_llm

    llm = get_simple_llm(model_name=MODEL, max_tokens=16000, temperature=0)
    client = llm.root_client.with_options(max_retries=0, timeout=120)
    assert str(client.base_url).rstrip("/") == "https://openrouter.ai/api/v1"
    check_metadata(OUT)
    run(OUT, client)


if __name__ == "__main__":
    main()
