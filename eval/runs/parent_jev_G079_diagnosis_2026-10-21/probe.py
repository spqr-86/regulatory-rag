"""Controlled G079 input ablations; no generator/judge calls or runtime edits.

ANCHOR: saved request + stored article → eight explicit input variants, two fresh
Jev requests under a $0.005 ceiling (also bounded by the previous $0.02 remainder).
All variants share the original query and relevance policy; one field/group changes
at a time. A deliberately false completeness flag is diagnostic only, never deployed.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

from eval.jev_client import JevClient, JevRequest, JevSettings  # noqa: E402
from eval.parent_fresh_probe import _load_fixed8  # noqa: E402
from eval.parent_react_probe import bootstrap, write_json  # noqa: E402

OUT = Path(__file__).resolve().parent
SOURCE = ROOT / "eval/runs/parent_jev_expanded_probe_2026-10-21"


def variants():
    original = json.loads((SOURCE / "jev-calls/G079.json").read_text())["request"]
    frozen, sidecar = _load_fixed8()
    row = next(r for r in frozen["cases"] if r["case_id"] == "G079")
    article = sidecar.norms["426-ФЗ.pdf"]["426-ФЗ.pdf::article:9:9"].text
    title = row["passages"][22]["metadata"]["heading_path"]
    wrong_title = row["passages"][8]["metadata"]["heading_path"]
    base = copy.deepcopy(original["questions"]["fragment_13"])
    bad = copy.deepcopy(original["questions"]["fragment_2"])
    assert base["instructions"]["passage"]["text"] in article
    assert base["instructions"]["passage"]["parent_complete"] is False
    assert len(article) == 4522
    result = {}

    def add(name, question, **changes):
        value = copy.deepcopy(question)
        value["instructions"]["passage"].update(changes)
        result[name] = value

    add("window_id", base)
    add("window_title", base, heading=title)
    add("full_id", base, text=article, parent_complete=True)
    add("full_title", base, text=article, heading=title, parent_complete=True)
    add("wrong_topic_id", bad)
    add("wrong_topic_title", bad, heading=wrong_title)
    add("full_text_only_flag_false", base, text=article)
    add("window_no_flag", base)
    del result["window_no_flag"]["instructions"]["passage"]["parent_complete"]
    # Fixed state and task: no reference answers, hints about expected scores,
    # cross-passage evidence or G079-specific relevance instructions.
    assert all(
        q["instructions"]["task"] == base["instructions"]["task"]
        for q in result.values()
    )
    assert result["window_id"] == original["questions"]["fragment_13"]
    assert result["wrong_topic_id"] == original["questions"]["fragment_2"]
    return JevRequest(
        model=original["model"], state=original["state"], questions=result
    )


def prior_cost():
    total = 0.0
    for directory in (
        "parent_jev_openrouter_probe_2026-10-21",
        "parent_jev_expanded_probe_2026-10-21",
    ):
        manifest = json.loads(
            (ROOT / f"eval/runs/{directory}/manifest.json").read_text()
        )
        for case in manifest["requests"]:
            record = json.loads(
                (ROOT / f"eval/runs/{directory}/jev-calls/{case}.json").read_text()
            )
            if record.get("provider_cost_usd") is None:
                raise ValueError(
                    "Unknown earlier cost; cannot determine remaining budget"
                )
            total += record["provider_cost_usd"]
    return total


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--paid", action="store_true")
    args = parser.parse_args()
    request = variants()
    manifest = {
        "request": request.model_dump(),
        "prior_cost_usd": prior_cost(),
        "source_manifest_sha256": hashlib.sha256(
            (SOURCE / "manifest.json").read_bytes()
        ).hexdigest(),
        "repeats": 2,
        "ceiling_usd": min(0.005, 0.02 - prior_cost()),
        "reserve_usd": 0.003,
        "interpretation": "Single-case causal input probes; not a quality benchmark. Counterfactual completeness flag isolates text from metadata.",
    }
    path = OUT / "manifest.json"
    if path.exists() and json.loads(path.read_text()) != manifest:
        raise ValueError("Diagnostic manifest changed")
    write_json(path, manifest)
    print(
        json.dumps(
            {
                "prepared_variants": len(request.questions),
                "repeats": 2,
                "ceiling_usd": manifest["ceiling_usd"],
                "prior_cost_usd": manifest["prior_cost_usd"],
            }
        ),
        flush=True,
    )
    if not args.paid:
        return
    bootstrap()
    client = JevClient(
        JevSettings(
            api_key=os.environ["OPENROUTER_API_KEY"],
            ceiling_usd=manifest["ceiling_usd"],
            reserve_usd=manifest["reserve_usd"],
        ),
        OUT / "calls",
    )
    answers = []
    for repeat in range(1, 3):
        response = client.invoke(request, f"G0790{repeat}")
        answers.append(
            {
                "repeat": repeat,
                "model": response.model,
                "scores": {
                    name: value.noul for name, value in response.answers.items()
                },
                "usage": response.usage.model_dump(),
            }
        )
        write_json(
            OUT / "results.json",
            {"repeats": answers, "accounted_cost_usd": client.accounted_cost()},
        )
        print(json.dumps(answers[-1], ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
