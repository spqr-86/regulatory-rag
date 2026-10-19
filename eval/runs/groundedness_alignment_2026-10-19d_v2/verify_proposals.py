"""Check proposal quotes: answer_quote in the answer, context_quote inside its fragment.

Usage: python verify_proposals.py
"""

import json
import sys
from pathlib import Path

OUT = Path(__file__).resolve().parent
sys.path.insert(0, str(OUT.parents[2]))
from eval.ls.groundedness import _context_fragments, _quote_found  # noqa: E402


def main():
    batch = {
        b["review_id"]: b
        for b in map(json.loads, (OUT / "batch.jsonl").read_text().splitlines())
    }
    bad = 0
    rows = json.loads((OUT / "assistant_proposals.json").read_text())["rows"]
    for row in rows:
        b = batch[row["review_id"]]
        fragments = _context_fragments(b["outputs"]["context"])
        for check in row["checks"]:
            problems = []
            if not _quote_found(check["answer_quote"], b["outputs"]["answer"]):
                problems.append("answer_quote")
            quote = check["context_quote"]
            if quote and not _quote_found(quote, fragments[check["fragment_id"]]):
                problems.append(f"context_quote fr{check['fragment_id']}")
            if problems:
                bad += 1
                print(row["review_id"], problems, check["answer_quote"][:70])
    print("checks", sum(len(r["checks"]) for r in rows), "bad", bad)
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
