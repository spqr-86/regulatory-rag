"""Compare the cookbook's query/passage state against question-embedded passages.

ANCHOR: same G079, policy and candidate metadata; only request layout changes.
Four small calls share the original diagnostic $0.005 ledger, no answer generation.
The prior controlled variants supply two window/full comparisons at the old layout.
"""

from __future__ import annotations

import argparse
import json
import os

from probe import (
    OUT,
    JevClient,
    JevRequest,
    JevSettings,
    bootstrap,
    variants,
    write_json,
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--paid", action="store_true")
    parser.add_argument("--old-layout-controls", action="store_true")
    args = parser.parse_args()
    source = variants()
    requests = {}
    pairs = (
        (
            ("G07903", "window_id"),
            ("G07904", "full_id"),
            ("G07905", "window_id"),
            ("G07906", "full_id"),
        )
        if not args.old_layout_controls
        else (("G07907", "window_id"), ("G07908", "full_id"))
    )
    for key, variant in pairs:
        instructions = source.questions[variant].instructions
        if args.old_layout_controls:
            request = JevRequest(
                model=source.model,
                state=source.state,
                questions={"relevant": source.questions[variant]},
            )
        else:
            request = JevRequest(
                model=source.model,
                state={**source.state, "passage": instructions["passage"]},
                questions={
                    "relevant": {"type": "noul", "instructions": instructions["task"]}
                },
            )
        assert request.state["query"] == source.state["query"]
        requests[key] = {"variant": variant, "request": request.model_dump()}
    manifest = {
        "source": "https://docs.typesafe.ai/cookbooks/classifying_rag_passages",
        "requests": requests,
        "ceiling_usd": 0.005,
        "reserve_usd": 0.003,
        "ledger_shared_with": "probe.py",
    }
    prefix = "old-layout" if args.old_layout_controls else "placement"
    path = OUT / f"{prefix}-manifest.json"
    if path.exists() and json.loads(path.read_text()) != manifest:
        raise ValueError("Placement manifest changed")
    write_json(path, manifest)
    print(
        json.dumps({"prepared_requests": len(requests), "shared_ceiling_usd": 0.005}),
        flush=True,
    )
    if not args.paid:
        return
    bootstrap()
    client = JevClient(
        JevSettings(
            api_key=os.environ["OPENROUTER_API_KEY"],
            ceiling_usd=0.005,
            reserve_usd=0.003,
        ),
        OUT / "calls",
    )
    results = []
    for key, record in requests.items():
        response = client.invoke(JevRequest.model_validate(record["request"]), key)
        results.append(
            {
                "key": key,
                "variant": record["variant"],
                "model": response.model,
                "score": response.answers["relevant"].noul,
                "usage": response.usage.model_dump(),
            }
        )
        write_json(
            OUT / f"{prefix}-results.json",
            {"results": results, "shared_accounted_cost_usd": client.accounted_cost()},
        )
        print(json.dumps(results[-1]), flush=True)


if __name__ == "__main__":
    main()
