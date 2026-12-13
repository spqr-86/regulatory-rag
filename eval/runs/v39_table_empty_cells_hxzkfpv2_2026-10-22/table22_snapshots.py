"""22 table questions of 29н: rank of the labelled row in final context, per snapshot (read-only)."""

import json
import sys
from pathlib import Path

from langchain_chroma import Chroma

from config.settings import settings
from scripts.hybrid_29n_table_context import KS, ranks
from src.infra.llm_factory import get_embedding_model
from src.v7.bridge import build_v7_runtime
from src.v7.retrieval import retrieve_context

EMPTY = "[значение не указано]"

questions_path, out_path, *snapshots = sys.argv[1:]
questions = [
    json.loads(x) for x in Path(questions_path).read_text().splitlines() if x.strip()
]
embed = get_embedding_model()
report = {}
for snap in snapshots:
    store = Chroma(
        collection_name=settings.CHROMA_COLLECTION_NAME,
        embedding_function=embed,
        persist_directory=snap,
        create_collection_if_not_exists=False,
    )
    runtime = build_v7_runtime(store)
    rows = []
    for q in questions:
        label = {
            "kind": "row",
            "row": q["row"],
            "must": q["must"],
            "phrase": q.get("phrase"),
        }
        result = retrieve_context(q["question"], runtime=runtime)
        final_rank, pool_rank, _, _ = ranks(result, [label])
        hit_text = ""
        if final_rank:
            hit_text = [p.get("text", "") for p in result.final_context][final_rank - 1]
        rows.append(
            {
                "row": q["row"],
                "question": q["question"],
                "final_rank": final_rank,
                "pool_rank": pool_rank,
                "hit_has_empty_mark": EMPTY in hit_text,
                "hit_text": hit_text[:1500],
            }
        )
    hit = [r["final_rank"] for r in rows]
    summary = {k: sum(r is not None and r <= k for r in hit) for k in KS}
    report[Path(snap).name] = {"final_hit_at": summary, "rows": rows}
    print(
        Path(snap).name, summary, "final", sum(r is not None for r in hit), flush=True
    )
Path(out_path).write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
