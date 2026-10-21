"""Full-norm Jev pilot with one query/passage pair in state per request.

ANCHOR: immutable offline evidence → standard single-passage requests → subset.
Forced evidence bypasses scoring; pending/error/missing scores block the whole
case. No generation, judges, retrieval, embeddings or production integration.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.resources
import json
import math
import os
import re
from pathlib import Path

from eval.jev_client import JevClient, JevRequest, JevSettings, NoulQuestion
from eval.parent_fresh_probe import FIXED8
from eval.parent_react_probe import ROOT, SOURCE, bootstrap, sha, write_json
from src.indexing.evidence_references import (
    REFERENCE_POLICY_VERSION,
    close_references,
)
from src.indexing.evidence_structure import StructuredNorm, load_bound_structure
from src.indexing.parent_context import ParentSidecar
from src.indexing.parent_evidence import (
    EVIDENCE_VERSION,
    SELECTOR_MAX_CHARS,
    DocumentTitle,
    build_evidence,
)
from src.v7.hard_gates import sanitize_for_llm
from src.v7.pack_context import passage_cost

DEFAULT_OUT = ROOT / "eval/runs/parent_jev_evidence_v1_2026-10-21"
DEFAULT_SIDECAR = ROOT / "eval/runs/parent_context_fix_2026-10-21/parent_context.json"
MODEL = "typesafe/jev-1.14"


def policy():
    return (
        importlib.resources.files("eval")
        .joinpath("prompts/parent_jev_evidence_relevance.txt")
        .read_text()
    )


def make_request(query: str, passage: dict, model: str) -> JevRequest:
    meta = passage.get("metadata") or {}
    text = sanitize_for_llm(passage.get("text", ""))
    if (
        not query.strip()
        or not text
        or not meta.get("selector_eligible")
        or len(text) > SELECTOR_MAX_CHARS
    ):
        raise ValueError("A query and eligible bounded evidence unit are required")
    return JevRequest(
        model=model,
        state={
            "query": query,
            "passage": {
                "source": meta.get("source", ""),
                "document_title": meta.get("document_title", ""),
                "heading": meta.get("heading_path", ""),
                "parent_complete": meta.get("parent_complete", False),
                "text": text,
            },
        },
        questions={"relevant": NoulQuestion(instructions=policy())},
    )


def checked_context(passages, *, token_budget=60000):
    """Keep whole evidence units or refuse; never hide loss behind a packing cap."""
    result = [{**p, "text": sanitize_for_llm(p.get("text", ""))} for p in passages]
    if sum(passage_cost(p) for p in result) > token_budget:
        raise ValueError("Whole evidence exceeds generation token budget")
    return result


def case_requests(
    case, query, candidates, structures: dict[str, StructuredNorm], model
):
    """Score bounded parts; every request maps back to a whole retained norm."""
    requests, owners = {}, {}
    for index, passage in enumerate(candidates, 1):
        meta = passage["metadata"]
        norm = structures.get(meta.get("parent_id"))
        windows = [passage] if meta["selector_eligible"] else []
        if (
            norm is not None
            and norm.kind == "article"
            and norm.text == passage["text"]
            and set(meta["selector_keep_reasons"]) == {"oversize"}
            and all(
                not p.oversized and p.headers_known and p.keep_together
                for p in norm.parts
            )
        ):
            spans = []
            for part in norm.parts:
                if part.kind != "article_part":
                    continue
                if (
                    spans
                    and spans[-1][1] == part.start
                    and part.end - spans[-1][0] + len(spans[-1][2])
                    <= SELECTOR_MAX_CHARS
                ):
                    start, _, prefix = spans[-1]
                    spans[-1] = (start, part.end, prefix)
                else:
                    spans.append((part.start, part.end, part.context))
            windows = [
                {
                    **passage,
                    "text": prefix + norm.text[start:end],
                    "metadata": {
                        **meta,
                        "selector_eligible": True,
                        "parent_complete": False,
                    },
                }
                for start, end, prefix in spans
            ]
        for window in windows:
            key = f"{case}P{len(requests) + 1:04d}"
            if len(requests) >= 9999:
                raise ValueError("Too many structural requests")
            requests[key] = make_request(query, window, model).model_dump()
            owners[key] = index
    return requests, owners


def _assemble(paths, *, model, fresh_count):
    frozen = json.loads(Path(paths["frozen"]).read_text())
    sidecar = ParentSidecar.model_validate_json(Path(paths["sidecar"]).read_bytes())
    if sidecar.version != 3 or frozen["snapshot_sha256"] != sidecar.snapshot_sha256:
        raise ValueError("Full evidence requires a sidecar bound to frozen retrieval")
    titles = {
        s: DocumentTitle.model_validate(t)
        for s, t in json.loads(Path(paths["titles"]).read_text()).items()
    }
    structures = (
        load_bound_structure(Path(paths["structure"]), sidecar)
        if "structure" in paths
        else None
    )
    rows = [(row, "fixed8") for row in frozen["cases"]]
    if fresh_count:
        source = Path(paths["fresh_outputs"])
        source_manifest = json.loads(Path(paths["fresh_manifest"]).read_text())
        if (
            Path(source_manifest["index_path"]).resolve()
            != Path(frozen["snapshot"]).resolve()
        ):
            raise ValueError("Fresh retrieval belongs to another snapshot")
        known = {r["case_id"] for r, _ in rows}
        available = sorted(
            (
                json.loads(line)
                for line in source.read_text().splitlines()
                if line.strip()
            ),
            key=lambda r: r["case_id"],
        )
        fresh = []
        for row in available:
            attempts = row.get("outputs", {}).get("retrieval_attempts", [])
            if (
                row["case_id"] not in known
                and attempts
                and attempts[-1].get("passages")
            ):
                fresh.append(
                    {
                        "case_id": row["case_id"],
                        "inputs": row["inputs"],
                        "passages": attempts[-1]["passages"][:24],
                    }
                )
                known.add(row["case_id"])
                if len(fresh) == fresh_count:
                    break
        if len(fresh) != fresh_count:
            raise ValueError("Not enough fresh cases with recorded retrieval")
        rows.extend((r, "fresh_for_jev") for r in fresh)
    cases = {}
    for row, cohort in rows:
        case = row["case_id"]
        if not re.fullmatch(r"G[0-9]+", case) or case in cases:
            raise ValueError("Invalid or duplicate case id")
        candidates = build_evidence(row["passages"], sidecar, titles=titles)
        if not candidates or len(candidates) > 9999:
            raise ValueError("Invalid evidence candidate count")
        query = row["inputs"]["question"]
        cases[case] = {
            "cohort": cohort,
            "query": query,
            "candidates": candidates,
            "requests": {
                f"{case}P{i:04d}": make_request(query, p, model).model_dump()
                for i, p in enumerate(candidates, 1)
                if p["metadata"]["selector_eligible"]
            },
        }
        if structures is not None:
            requests, owners = case_requests(case, query, candidates, structures, model)
            cases[case].update(requests=requests, request_owners=owners)
    manifest = {
        "identity": {
            "files": {
                k: {"path": str(Path(p).resolve()), "sha256": sha(Path(p))}
                for k, p in paths.items()
            },
            "evidence_version": EVIDENCE_VERSION,
            "model": model,
            "policy_sha256": hashlib.sha256(policy().encode()).hexdigest(),
            "selector_max_chars": SELECTOR_MAX_CHARS,
            "fresh_count": fresh_count,
            "snapshot_sha256": sidecar.snapshot_sha256,
        },
        "cases": cases,
        "limitations": [
            "Fixed8 are development cases; fresh_for_jev means not used in earlier Jev pilots, not an untouched golden holdout",
            "Conservative forced retention of tables, unknown/unbound inputs and oversized units reduces possible savings",
            "Full means stored parsed norm; structural splitting of oversized units is not implemented",
            "One passage per request changes call count and latency; measure both",
            "No answer generation or quality measurement in this command",
        ],
    }
    if structures is not None:
        manifest["limitations"][
            2
        ] = "Long article parts are scored separately; max score selects the entire original norm, never a subset of its conditions"
    return manifest


def prepare(
    out,
    *,
    frozen_path=FIXED8 / "frozen.json",
    sidecar_path=DEFAULT_SIDECAR,
    titles_path=None,
    structure_path=None,
    fresh_source=None,
    fresh_count=0,
    model=MODEL,
):
    if fresh_count < 0 or fresh_count and fresh_source is None:
        raise ValueError("Fresh cases require a recorded retrieval directory")
    paths = {
        "frozen": frozen_path,
        "sidecar": sidecar_path,
        "titles": titles_path or out / "document-titles.json",
    }
    if structure_path is not None:
        paths["structure"] = structure_path
    if fresh_count:
        paths.update(
            fresh_outputs=fresh_source / "outputs.jsonl",
            fresh_manifest=fresh_source / "manifest.json",
        )
    manifest = _assemble(paths, model=model, fresh_count=fresh_count)
    out.mkdir(parents=True, exist_ok=True)
    path = out / "manifest.json"
    if path.exists() and json.loads(path.read_text()) != manifest:
        raise ValueError("Existing manifest differs; choose a new --out")
    write_json(path, manifest)
    summary = {
        "prepared_cases": len(manifest["cases"]),
        "candidate_units": sum(
            len(c["candidates"]) for c in manifest["cases"].values()
        ),
        "prepared_requests": sum(
            len(c["requests"]) for c in manifest["cases"].values()
        ),
        "paid_calls": 0,
    }
    print(json.dumps(summary, ensure_ascii=False))
    return manifest


def load(out):
    manifest = json.loads((out / "manifest.json").read_text())
    identity = manifest["identity"]
    paths = {k: Path(v["path"]) for k, v in identity["files"].items()}
    if any(sha(paths[k]) != v["sha256"] for k, v in identity["files"].items()):
        raise ValueError("Prepared experiment inputs changed")
    if (
        _assemble(paths, model=identity["model"], fresh_count=identity["fresh_count"])
        != manifest
    ):
        raise ValueError("Prepared requests/evidence/policy changed")
    return manifest


def select(out, *, cases, ceiling, reserve):
    manifest = load(out)
    chosen = set(cases or manifest["cases"])
    if chosen - set(manifest["cases"]):
        raise ValueError("Unknown case id")
    key_name = (
        "OPENROUTER_API_KEY"
        if manifest["identity"]["model"].startswith("typesafe/")
        else "TYPESAFE_API_KEY"
    )
    key = os.environ.get(key_name, "")
    if not key.strip():
        raise ValueError(f"Set {key_name}")
    client = JevClient(
        JevSettings(api_key=key, ceiling_usd=ceiling, reserve_usd=reserve),
        out / "jev-calls",
    )
    for case, row in manifest["cases"].items():
        if case in chosen:
            for request_key, body in row["requests"].items():
                response = client.invoke(JevRequest.model_validate(body), request_key)
                print(
                    json.dumps(
                        {
                            "request": request_key,
                            "score": response.answers["relevant"].noul,
                        }
                    ),
                    flush=True,
                )


def reference_context(passages, sidecar, titles):
    """Keep full explicit dependencies or expose why this arm cannot generate."""
    closure = close_references(passages, sidecar, titles=titles)
    status = "ready" if closure.complete else "unresolved_references"
    if not closure.passages:
        status = "empty"
    try:
        checked_context(closure.passages)
    except ValueError:
        status = "over_budget"
    return {
        "status": status,
        "references_complete": closure.complete,
        "added_parent_ids": list(closure.added_parent_ids),
        "edges": [edge.model_dump() for edge in closure.edges],
        "passages": closure.passages,
        "chars": sum(len(p["text"]) for p in closure.passages),
    }


def report(out, *, threshold, keep_references=False):
    if not math.isfinite(threshold) or not 0 <= threshold <= 1:
        raise ValueError("threshold must be between 0 and 1")
    manifest, rows, costs = load(out), [], []
    if keep_references:
        files = manifest["identity"]["files"]
        sidecar = ParentSidecar.model_validate_json(
            Path(files["sidecar"]["path"]).read_bytes()
        )
        titles = {
            s: DocumentTitle.model_validate(t)
            for s, t in json.loads(Path(files["titles"]["path"]).read_text()).items()
        }
    unknown_costs = 0
    for case, row in manifest["cases"].items():
        scores, statuses = {}, {}
        owners = row.get(
            "request_owners",
            {key: int(key.rsplit("P", 1)[1]) for key in row["requests"]},
        )
        if set(owners) != set(row["requests"]) or any(
            type(i) is not int or not 1 <= i <= len(row["candidates"])
            for i in owners.values()
        ):
            raise ValueError("Request ownership differs from candidates")
        for key, body in row["requests"].items():
            path = out / f"jev-calls/{key}.json"
            if not path.exists():
                statuses[key] = "not_scored"
                continue
            record = json.loads(path.read_text())
            digest = hashlib.sha256(
                json.dumps(body, sort_keys=True, ensure_ascii=False).encode()
            ).hexdigest()
            if record["request_sha256"] != digest:
                raise ValueError(f"{key}: journal belongs to a different request")
            statuses[key] = record["status"]
            cost = record.get("provider_cost_usd")
            if cost is not None:
                costs.append(cost)
            else:
                unknown_costs += 1
            if record["status"] == "ok":
                response = JevClient._validate(
                    record["raw_response"], JevRequest.model_validate(body)
                )
                owner = owners[key]
                scores[owner] = max(
                    scores.get(owner, 0.0), response.answers["relevant"].noul
                )
        forced = [
            i for i, p in enumerate(row["candidates"], 1) if i not in owners.values()
        ]
        ready = all(s == "ok" for s in statuses.values())
        result = {
            "case_id": case,
            "cohort": row["cohort"],
            "status": "ok" if ready else "not_scored",
            "request_statuses": statuses,
            "candidate_units": len(row["candidates"]),
            "forced_keep_ids": forced,
            "scores": scores,
            "quality_measured": False,
        }
        if ready:
            ids = [
                i
                for i in range(1, len(row["candidates"]) + 1)
                if i in forced or scores[i] >= threshold
            ]
            chosen = [p for i, p in enumerate(row["candidates"], 1) if i in ids]
            result.update(
                selected_ids=ids,
                selected_units=len(chosen),
                all_evidence_chars=sum(len(p["text"]) for p in row["candidates"]),
                selected_evidence_chars=sum(len(p["text"]) for p in chosen),
            )
            try:
                checked_context(chosen)
                result["generation_context_status"] = "ready" if chosen else "empty"
            except ValueError:
                result["generation_context_status"] = "over_budget"
            if keep_references:
                result["reference_contexts"] = {
                    "all": reference_context(row["candidates"], sidecar, titles),
                    "jev": reference_context(chosen, sidecar, titles),
                }
                result["generation_context_status"] = result["reference_contexts"][
                    "jev"
                ]["status"]
        rows.append(result)
    summary = {
        "threshold": threshold,
        "requested_cases": len(rows),
        "scored_cases": sum(r["status"] == "ok" for r in rows),
        "provider_cost_usd": sum(costs),
        "unknown_cost_calls": unknown_costs,
        "quality_measured": False,
        "generation_calls": 0,
    }
    result = {"summary": summary, "cases": rows}
    if keep_references:
        result["reference_policy_version"] = REFERENCE_POLICY_VERSION
        result["reference_policy_sha256"] = sha(
            ROOT / "src/indexing/evidence_references.py"
        )
        summary["paired_reference_contexts_ready"] = sum(
            all(
                c["status"] == "ready"
                for c in row.get("reference_contexts", {}).values()
            )
            and len(row.get("reference_contexts", {})) == 2
            for row in rows
        )
    suffix = "-references" if keep_references else ""
    write_json(out / f"report-{threshold}{suffix}.json", result)
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("prepare", "select", "report"))
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--frozen", type=Path, default=FIXED8 / "frozen.json")
    parser.add_argument("--sidecar", type=Path, default=DEFAULT_SIDECAR)
    parser.add_argument("--titles", type=Path)
    parser.add_argument("--structure", type=Path)
    parser.add_argument("--fresh-source", type=Path, default=SOURCE)
    parser.add_argument("--fresh-count", type=int, default=8)
    parser.add_argument("--model", default=MODEL)
    parser.add_argument("--cases", nargs="+")
    parser.add_argument("--threshold", type=float, default=0.35)
    parser.add_argument("--paid", action="store_true")
    parser.add_argument("--ceiling", type=float, default=0.02)
    parser.add_argument("--reserve", type=float, default=0.012)
    parser.add_argument("--keep-references", action="store_true")
    args = parser.parse_args()
    if args.action == "prepare":
        prepare(
            args.out,
            frozen_path=args.frozen,
            sidecar_path=args.sidecar,
            titles_path=args.titles,
            structure_path=args.structure,
            fresh_source=args.fresh_source,
            fresh_count=args.fresh_count,
            model=args.model,
        )
    elif args.action == "report":
        report(args.out, threshold=args.threshold, keep_references=args.keep_references)
    else:
        if not args.paid:
            parser.error("Live selection requires --paid")
        bootstrap()
        select(args.out, cases=args.cases, ceiling=args.ceiling, reserve=args.reserve)


if __name__ == "__main__":
    main()
