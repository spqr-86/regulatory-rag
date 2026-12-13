"""Offline transport checks using the recorded G098 HTTP replies."""

# ANCHOR: replay real payloads through MockTransport; only the provider label is
# adapted for the simulated Together arm. No fixture is claimed as Together data.

from __future__ import annotations

import importlib.util
import io
import json
import sys
import tempfile
from pathlib import Path
from unittest.mock import patch

import httpx
from openai import OpenAI

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("provider_probe", HERE / "probe.py")
probe = importlib.util.module_from_spec(spec)
assert spec.loader
sys.modules[spec.name] = probe
spec.loader.exec_module(probe)
RECORDED = HERE.parent / "G098_raw_repeats_2026-10-22"
GOOD = json.loads((RECORDED / "repeat-1.raw.json").read_bytes())
LENGTH = json.loads((RECORDED / "repeat-3.raw.json").read_bytes())


def replay_case(mode: str) -> None:
    requests = []
    request_bytes = []
    responses = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        requests.append(body)
        request_bytes.append(request.content)
        provider = body["provider"]["only"][0]
        payload = json.loads(json.dumps(LENGTH if len(requests) == 3 else GOOD))
        payload["provider"] = probe.PROVIDERS[provider]
        if mode == "missing_cost":
            del payload["usage"]["cost"]
        if mode == "wrong_provider":
            payload["provider"] = "Unexpected"
        if mode == "over_reserve":
            payload["usage"]["cost"] = 0.06
        raw = json.dumps(payload, ensure_ascii=False).encode()
        responses.append(raw)
        return httpx.Response(200, content=raw, request=request)

    client = OpenAI(
        api_key="offline-placeholder",
        base_url="https://openrouter.ai/api/v1",
        max_retries=0,
        http_client=httpx.Client(transport=httpx.MockTransport(handler)),
    )
    with tempfile.TemporaryDirectory(prefix="g098-provider-offline-") as tmp:
        out = Path(tmp)
        probe.prepare(out)
        try:
            summary = probe.run(out, client)
        except (RuntimeError, ValueError):
            assert mode != "ok"
            assert len(requests) == 1
            assert (out / "call-01.raw.json").read_bytes() == responses[0]
            journal = json.loads((out / "call-01.journal.json").read_text())
            if mode == "wrong_provider":
                assert journal["provider_cost_usd"] == GOOD["usage"]["cost"]
            elif mode == "missing_cost":
                assert journal["state"] == "unknown"
            else:
                assert journal["provider_cost_usd"] == 0.06
        else:
            assert mode == "ok"
            assert len(requests) == 6
            assert summary["completed"] == 6
            assert summary["by_provider"]["fireworks"]["empty_length"] == 0
            assert summary["by_provider"]["together"]["empty_length"] == 1
            first = {k: v for k, v in requests[0].items() if k != "provider"}
            for i, body in enumerate(requests, 1):
                assert {k: v for k, v in body.items() if k != "provider"} == first
                assert body["provider"]["only"] == [probe.ORDER[i - 1]]
                assert body["provider"]["allow_fallbacks"] is False
                assert body["provider"]["require_parameters"] is True
                assert (out / f"call-{i:02d}.raw.json").read_bytes() == responses[i - 1]
                assert (
                    out / f"call-{i:02d}.request-body.json"
                ).read_bytes() == request_bytes[i - 1]
        before = len(requests)
        try:
            probe.run(out, client)
        except FileExistsError:
            pass
        else:
            raise AssertionError("Paid-started marker failed to prevent rerun")
        assert len(requests) == before
    client.close()


for mode in ("ok", "missing_cost", "wrong_provider", "over_reserve"):
    replay_case(mode)
with tempfile.TemporaryDirectory(prefix="g098-metadata-offline-") as tmp:
    metadata = (HERE / "endpoints-preflight-01.json").read_text()
    with patch.object(
        probe.urllib.request, "urlopen", return_value=io.StringIO(metadata)
    ):
        # Observed status -2 is advisory for this diagnostic, not a price/route
        # failure. The actual pinned request still decides whether it can serve.
        probe.check_metadata(Path(tmp))
print(
    "Offline checks passed: six-call bound, exact bodies/raw bytes, usage, stop guards, duplicate refusal"
)
