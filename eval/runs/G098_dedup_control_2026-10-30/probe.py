"""Three bounded Fireworks calls with only the identified input duplicates removed."""

# ANCHOR: immutable G098 body -> remove four duplicate blocks/renumber -> reuse
# tested raw-capture runner. No retrieval, embeddings, judges, tracing or retries.

from __future__ import annotations

import argparse
import copy
import hashlib
import importlib.util
import json
import os
import re
import sys
import tempfile
from decimal import Decimal
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
OUT = Path(__file__).resolve().parent
PRIOR = ROOT / "eval/runs/G098_provider_compare_2026-10-29"
spec = importlib.util.spec_from_file_location("g098_raw_runner", PRIOR / "probe.py")
runner = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = runner
assert spec.loader
spec.loader.exec_module(runner)
runner.ORDER = ("fireworks",) * 3
runner.PROVIDERS = {"fireworks": "Fireworks"}
runner.CEILING = Decimal("0.15")
runner.SOURCE = OUT / "deduplicated.request.json"


def prepare(out: Path) -> dict:
    prior_budget = json.loads((PRIOR / "validation.json").read_text())
    prior_exposure = Decimal(prior_budget["known_provider_cost_usd"]) + Decimal(
        prior_budget["held_reservation_usd"]
    )
    assert prior_exposure + runner.CEILING <= Decimal("0.30")
    original = json.loads((PRIOR / "manifest.json").read_text())["requests"][0]
    prompt = original["messages"][0]["content"]
    source = ROOT / "eval/runs/generation_cap_probe2_2026-10-22/outputs.jsonl"
    row = next(
        r
        for r in map(json.loads, source.read_text().splitlines())
        if r["case_id"] == "G098"
    )
    context = row["outputs"]["context"]
    assert prompt.count(context) == 1
    blocks = re.split(r"(?m)(?=^\[\d+\] \((?:HIGH|MED|LOW)\))", context)
    blocks = [b.strip() for b in blocks if b.strip()]
    assert len(blocks) == 30
    for left, right in ((24, 27), (24, 29), (25, 28), (25, 30)):
        assert blocks[left - 1].split("\n", 1)[1] == blocks[right - 1].split("\n", 1)[1]
    removed = {27, 28, 29, 30}
    kept = [b for i, b in enumerate(blocks, 1) if i not in removed]
    assert len(kept) == 26
    new_context = "\n\n".join(
        re.sub(r"^\[\d+\]", f"[{i}]", b, count=1) for i, b in enumerate(kept, 1)
    )
    body = copy.deepcopy(original)
    body["messages"][0]["content"] = prompt.replace(context, new_context).replace(
        "Фрагменты (отсортированы по релевантности, 30 шт.):",
        "Фрагменты (отсортированы по релевантности, 26 шт.):",
    )
    assert {k: v for k, v in body.items() if k != "messages"} == {
        k: v for k, v in original.items() if k != "messages"
    }
    runner.PROMPT_HASH = hashlib.sha256(
        body["messages"][0]["content"].encode()
    ).hexdigest()
    out.mkdir(parents=True, exist_ok=True)
    # Runner's SOURCE is deliberately the real immutable preparation file.
    if runner.SOURCE.exists():
        assert json.loads(runner.SOURCE.read_text()) == body
    else:
        runner.save(runner.SOURCE, body)
    manifest = {
        "source": str(PRIOR / "manifest.json"),
        "original_prompt_sha256": hashlib.sha256(prompt.encode()).hexdigest(),
        "prompt_sha256": runner.PROMPT_HASH,
        "removed_original_fragments": sorted(removed),
        "retained_original_fragments": list(range(1, 27)),
        "only_input_change": "Remove exact duplicate blocks and update count/numbering; preserve every unique block",
        "calls": 3,
        "ceiling_usd": "0.15",
        "reserve_per_call_usd": "0.05",
        "prior_known_plus_held_usd": str(prior_exposure),
        "combined_accounting_upper_usd": str(prior_exposure + runner.CEILING),
        "requests": runner.requests(),
        "limitation": "Frozen-input ablation, not a complete fresh pipeline run; historical control is not simultaneous",
    }
    path = out / "manifest.json"
    if path.exists():
        assert json.loads(path.read_text()) == manifest
    else:
        runner.save(path, manifest)
    return manifest


runner.prepare = prepare


def self_test() -> None:
    import httpx
    from openai import OpenAI

    calls = []
    fixture = (
        ROOT / "eval/runs/G098_raw_repeats_2026-10-22/repeat-1.raw.json"
    ).read_bytes()

    def handler(request):
        calls.append(json.loads(request.content))
        return httpx.Response(200, content=fixture, request=request)

    client = OpenAI(
        api_key="offline-placeholder",
        base_url="https://openrouter.ai/api/v1",
        max_retries=0,
        http_client=httpx.Client(transport=httpx.MockTransport(handler)),
    )
    with tempfile.TemporaryDirectory(prefix="g098-dedup-test-") as tmp:
        out = Path(tmp)
        summary = runner.run(out, client)
        assert len(calls) == 3 and summary["completed"] == 3
        assert calls == prepare(out)["requests"]
        try:
            runner.run(out, client)
        except FileExistsError:
            pass
        else:
            raise AssertionError("Duplicate run was allowed")
        assert len(calls) == 3
    print(
        "Offline: all unique fragments retained; unchanged controls; three exact requests; duplicate refusal OK"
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
        print("Prepared: 26 fragments, Fireworks x3, ceiling $0.15")
        return
    if (OUT / "paid-started.json").exists():
        raise FileExistsError("Run already started")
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
