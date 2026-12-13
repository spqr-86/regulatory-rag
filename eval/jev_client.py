"""Audited, opt-in TypeSafe client for the frozen-retrieval experiment.

ANCHOR: validated state/questions → one HTTPS request → typed Noul probabilities.
Pinned model, no automatic retries, exclusive per-case journal, usage-based pricing.
Missing billed cost/errors hold the full reservation. OpenRouter usage.cost is
provider_cost_usd; native TypeSafe only exposes usage and a separate rate estimate.
"""

from __future__ import annotations

import fcntl
import hashlib
import json
import re
import time
from pathlib import Path
from typing import Literal

import httpx
from pydantic import BaseModel, ConfigDict, Field, PositiveFloat, SecretStr

from eval.parent_react_probe import write_json

ENDPOINT = "https://api.typesafe.ai/v1/systemone"
OPENROUTER_ENDPOINT = "https://openrouter.ai/api/alpha/decisions"
INPUT_USD_PER_MILLION = 0.042  # https://docs.typesafe.ai/models, 2026-10-21


class JevSettings(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)
    api_key: SecretStr = Field(min_length=1)
    ceiling_usd: PositiveFloat = 0.02
    # Above 262,144 input tokens at the published price ($0.011010048).
    # This is a reservation, not a guarantee about unreported upstream charges.
    reserve_usd: PositiveFloat = 0.012
    timeout_sec: PositiveFloat = 45.0


class NoulQuestion(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    type: Literal["noul"] = "noul"
    instructions: str | dict


class JevRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    model: str = Field(
        pattern=r"^(?:jev-\d+\.\d+\.\d+|typesafe/jev-\d+\.\d+(?:-\d{8})?)$"
    )
    state: dict
    questions: dict[str, NoulQuestion] = Field(min_length=1, max_length=30)


class NoulAnswer(BaseModel):
    model_config = ConfigDict(extra="ignore", strict=True, allow_inf_nan=False)
    type: Literal["noul"]
    noul: float = Field(ge=0, le=1)


class JevUsage(BaseModel):
    model_config = ConfigDict(extra="ignore", strict=True, allow_inf_nan=False)
    input_tokens: int | None = Field(default=None, ge=0)
    output_tokens: int | None = Field(default=None, ge=0)
    cost: float | None = Field(default=None, ge=0)


class JevResponse(BaseModel):
    model_config = ConfigDict(extra="ignore", strict=True)
    model: str = Field(min_length=1)
    answers: dict[str, NoulAnswer]
    usage: JevUsage = Field(default_factory=JevUsage)


class JevError(RuntimeError):
    """Provider/protocol/budget error without upstream response bodies or credentials."""


class JevClient:
    def __init__(self, settings: JevSettings, directory: Path, *, http=None):
        self.settings, self.directory, self.http = settings, directory, http
        directory.mkdir(parents=True, exist_ok=True)

    def accounted_cost(self) -> float:
        total = 0.0
        for path in self.directory.glob("*.json"):
            record = json.loads(path.read_text())
            total += (
                record["reservation_usd"]
                if record.get("cost_unknown", True)
                else record["provider_cost_usd"]
            )
        return total

    def invoke(self, request: JevRequest, key: str) -> JevResponse:
        if not re.fullmatch(r"G[0-9]+(?:P[0-9]{4})?", key):
            raise ValueError("Invalid case id")
        body = request.model_dump(mode="json")
        digest = hashlib.sha256(
            json.dumps(body, sort_keys=True, ensure_ascii=False).encode()
        ).hexdigest()
        path = self.directory / f"{key}.json"
        record = {
            "request_sha256": digest,
            "request": body,
            "endpoint": (
                OPENROUTER_ENDPOINT
                if request.model.startswith("typesafe/")
                else ENDPOINT
            ),
            "status": "pending",
            "reservation_usd": self.settings.reserve_usd,
            "cost_unknown": True,
            "rate_card_cost_usd": None,
            "provider_cost_usd": None,
            "input_usd_per_million": INPUT_USD_PER_MILLION,
        }
        # Serialize budget reservations across processes as well as case IDs.
        with (self.directory / ".budget.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            if path.exists():
                saved = json.loads(path.read_text())
                if saved["request_sha256"] != digest:
                    raise JevError(f"{key}: journal belongs to a different request")
                if saved.get("status") != "ok":
                    raise JevError(
                        f"{key}: Unresolved earlier request; inspect journal"
                    )
                return self._validate(saved["raw_response"], request)
            if (
                self.accounted_cost() + self.settings.reserve_usd
                >= self.settings.ceiling_usd
            ):
                raise JevError("Jev accounted-cost ceiling reached before send")
            with path.open("x") as stream:
                json.dump(record, stream, ensure_ascii=False, indent=2)
        started = time.perf_counter()
        try:
            if self.http is None:
                with httpx.Client(
                    timeout=self.settings.timeout_sec, follow_redirects=False
                ) as http:
                    response = self._post(http, body)
            else:
                response = self._post(self.http, body)
            record["request_id"] = response.headers.get("x-request-id")
            record["http_status"] = response.status_code
            if response.status_code != 200:
                raise JevError(f"Jev {request.model}: HTTP {response.status_code}")
            record["raw_response"] = response.json()
            parsed = self._validate(record["raw_response"], request)
            if parsed.usage.input_tokens is not None:
                record["rate_card_cost_usd"] = (
                    parsed.usage.input_tokens * INPUT_USD_PER_MILLION / 1e6
                )
            record["provider_cost_usd"] = parsed.usage.cost
            record["cost_unknown"] = parsed.usage.cost is None
            record["status"] = "ok"
            return parsed
        except Exception as exc:
            record["status"] = "error"
            record["error_type"] = type(exc).__name__
            if isinstance(exc, JevError):
                raise
            raise JevError(f"Jev {request.model}: {type(exc).__name__}") from None
        finally:
            record["elapsed_sec"] = time.perf_counter() - started
            write_json(path, record)

    @staticmethod
    def _validate(raw, request):
        try:
            parsed = JevResponse.model_validate(raw)
        except ValueError:
            raise JevError(f"Jev {request.model}: Invalid response schema") from None
        if set(parsed.answers) != set(request.questions):
            raise JevError(f"Jev {request.model}: Invalid question ids in response")
        dated_openrouter = request.model.startswith("typesafe/") and re.fullmatch(
            re.escape(request.model) + r"-\d{8}", parsed.model
        )
        if parsed.model != request.model and not dated_openrouter:
            raise JevError(f"Jev {request.model}: Invalid returned model")
        return parsed

    def _post(self, http, body):
        return http.post(
            OPENROUTER_ENDPOINT if body["model"].startswith("typesafe/") else ENDPOINT,
            headers={
                "Authorization": f"Bearer {self.settings.api_key.get_secret_value()}"
            },
            json=body,
        )
