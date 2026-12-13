"""Twenty interleaved Fireworks requests differing only in temperature."""

# ANCHOR: immutable deduplicated prompt -> temperatures0/.2 -> shared bounded
# raw-capture runner. No retrieval, tracing, judges or automatic repeats.

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import os
import sys
import tempfile
from decimal import Decimal
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
OUT = Path(__file__).resolve().parent
SOURCE = ROOT / "eval/runs/G098_dedup_control_2026-10-30/deduplicated.request.json"
TEMPERATURES = (0, 0.2, 0.2, 0) * 5
spec = importlib.util.spec_from_file_location(
    "temperature_raw_runner",
    ROOT / "eval/runs/G098_provider_compare_2026-10-29/probe.py",
)
runner = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = runner
assert spec.loader
spec.loader.exec_module(runner)
runner.ORDER = ("fireworks",) * 20
runner.PROVIDERS = {"fireworks": "Fireworks"}
runner.CEILING = Decimal("1.00")
runner.SOURCE = SOURCE
runner.PROMPT_HASH = "bc2ce6dc9671163ffd3ac63383ebf2d197c9886d95a93b6fc777c76cc349f4c1"
base_requests = runner.requests


def prepare(out):
    bodies = base_requests()
    for body, temperature in zip(bodies, TEMPERATURES, strict=True):
        body["temperature"] = temperature
    normalized = [
        {k: v for k, v in body.items() if k != "temperature"} for body in bodies
    ]
    assert all(body == normalized[0] for body in normalized)
    manifest = {
        "source": str(SOURCE),
        "source_sha256": hashlib.sha256(SOURCE.read_bytes()).hexdigest(),
        "prompt_sha256": runner.PROMPT_HASH,
        "temperatures": list(TEMPERATURES),
        "requests": bodies,
        "ceiling_usd": "1.00",
        "reserve_per_call_usd": "0.05",
        "timeout_sec": 120,
        "transport_retries": 0,
        "limitation": "Small-sample parameter probe; cache/server state not controlled; correctness not judged",
    }
    out.mkdir(parents=True, exist_ok=True)
    path = out / "manifest.json"
    if path.exists():
        assert json.loads(path.read_text()) == manifest
    else:
        runner.save(path, manifest)
    return manifest


runner.prepare = prepare


def self_test():
    import httpx
    from openai import OpenAI

    captured = []
    fixture = (
        ROOT / "eval/runs/G098_dedup_control_2026-10-30/call-02.raw.json"
    ).read_bytes()

    def handler(request):
        captured.append(json.loads(request.content))
        return httpx.Response(200, content=fixture, request=request)

    client = OpenAI(
        api_key="offline-placeholder",
        base_url="https://openrouter.ai/api/v1",
        max_retries=0,
        http_client=httpx.Client(transport=httpx.MockTransport(handler)),
    )
    with tempfile.TemporaryDirectory(prefix="g098-temperature-test-") as tmp:
        out = Path(tmp)
        summary = runner.run(out, client)
        assert summary["completed"] == 20 and captured == prepare(out)["requests"]
        assert [body["temperature"] for body in captured] == list(TEMPERATURES)
        try:
            runner.run(out, client)
        except FileExistsError:
            pass
        else:
            raise AssertionError("Duplicate run allowed")
        assert len(captured) == 20
    print(
        "Offline OK: twenty requests; only temperature differs; raw capture and duplicate refusal"
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--paid", action="store_true")
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()
    prepare(OUT)
    if args.self_test:
        self_test()
        return
    if not args.paid:
        print("Prepared: temperatures0/.2, twenty calls, ceiling$1.00")
        return
    if (OUT / "paid-started.json").exists():
        raise FileExistsError("Run already started; do not replay")
    from dotenv import load_dotenv

    load_dotenv(ROOT / ".env")
    for key in ("LANGCHAIN_TRACING_V2", "LANGSMITH_TRACING", "LANGSMITH_OTEL_ENABLED"):
        os.environ[key] = "false"
    os.environ["SIMPLE_LLM_PROVIDER"] = "openrouter"
    os.environ["SIMPLE_REASONING_EFFORT"] = "low"
    from src.infra.llm_factory import get_simple_llm

    client = get_simple_llm(
        model_name=runner.MODEL, max_tokens=16000, temperature=0
    ).root_client.with_options(max_retries=0, timeout=120)
    assert str(client.base_url).rstrip("/") == "https://openrouter.ai/api/v1"
    runner.check_metadata(OUT)
    runner.run(OUT, client)


if __name__ == "__main__":
    main()
