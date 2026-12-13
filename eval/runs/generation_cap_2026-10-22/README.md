# Bounded generation and one length retry — 2026-10-22

The implementation was checked offline, then Petr approved a two-case live
probe: [results](../generation_cap_probe2_2026-10-22/README.md). Provider LLM
cost $0.0390055476 excluding embeddings; G066 returned a semantically inadequate
answer, G098 exhausted 16000 tokens twice and failed in a controlled way.
No 82-case rerun, index activation, service restart, commit or push was performed.

## Change

- `OPENROUTER_MAX_TOKENS` defaults to 16000 for shared OpenRouter clients,
  including reasoning and visible output. Explicit per-client caps override it;
  the citation judge retains its own 24000 cap. The shared cap therefore also
  applies to query expansion and other clients that do not override it.
- The v7 generator retries `finish_reason=length` (or Gemini `MAX_TOKENS`)
  once with the same prompt, model and cap. Other errors receive no additional
  bridge retry; existing client transport retries are unchanged.
- Partial text with a length finish is discarded. A second length finish is a
  technical failure (`GenerationTruncatedError`).
- Both attempts retain separate usage/provider-cost records, including when the
  second call raises and its usage is unknown. A recovered first attempt does
  not mark the final answer as failed.

The preceding candidate run exhausted 131072 reasoning tokens each on G066 and
G098 without an answer. Its largest successful generator completion was 6688
tokens (G087). This motivates the initial 16000 setting; it does not establish
that the cap or retry preserves answer quality. Prompt v11 and retrieval are
unchanged. [OpenRouter budget semantics](https://openrouter.ai/docs/guides/best-practices/reasoning-tokens#reasoning-tokens-and-max_tokens).

## Verification

- Before the fix: 6 regression failures reproduced missing retry, acceptance of
  truncated text, missing default cap, and duplicate `max_tokens` kwargs.
- Initial targeted suite: 71 passed. The full run also covers the subsequently
  added Gemini-finish parameter (7 retry cases + 2 new factory regressions).
- Full gate was interrupted at `tests/test_api.py`; the isolated `/health` test
  also timed out after 35 seconds, waiting in Starlette/AnyIO's TestClient.
  Its cause was not established and API tests were not changed.
- Gate excluding that file: **2037 passed, 1 failed, 3 xfailed, 5 deselected**
  (27.72 s). Failure: the already documented
  `TestWiring.test_jsonl_stays_the_default_writer`; a local `.env` selects
  Postgres. It still fails in isolation alongside the targeted tests.
- Black (Python 3.11 target), Ruff, docs freshness and diff whitespace pass.
- Offline request serialization sends `max_completion_tokens=16000`.
- Dry runs select G066/G098 (2/2) and the full verified set (82/82), no missing
  labels, index/label snapshot `build-hxzkfpv2`. Their manifests record the cap
  and low effort. Temporary artifacts: `/tmp/regrag-generation-cap-dry{2,82}-20261022/`.

## Prepared command and next experiment

From this worktree, start with the two exhausted cases:

```bash
CHROMA_DB_PATH=../regulatory-rag/chroma_db.snapshots/build-8cs1plb3.snapshots/build-j7ceu4r4.snapshots/build-hxzkfpv2 \
OPENROUTER_MAX_TOKENS=16000 SIMPLE_REASONING_EFFORT=low \
V7_PARENT_CONTEXT_ENABLE=true V7_PARENT_CONTEXT_MODE=all \
V7_PARENT_SIDECAR_PATH=../regulatory-rag/chroma_db.snapshots/build-8cs1plb3.snapshots/build-j7ceu4r4.snapshots/build-hxzkfpv2/parent_context.json \
../regulatory-rag/.venv/bin/python -c 'from dotenv import load_dotenv; load_dotenv(".env"); from eval.ls.run import main; main()' \
  --dry-run --skip-judge --cases G066,G098 \
  --labels eval/runs/gt_label_hxzkfpv2_2026-10-22/golden_retrieval_labeled.jsonl \
  --labels-snapshot build-hxzkfpv2 \
  --output-dir eval/runs/generation_cap_probe2_2026-10-22
```

The two-case command has now run with `--paid` after approval; its output
directory exists and must not be reused. Any further probe needs a fresh
directory and separately authorized spending. Do not proceed automatically to
82: the bound works, but identical retry failed to recover G098 and G066 remains
semantically inadequate. First design a matched-prompt retry-policy experiment.
Estimate: roughly $0.02–0.06 for the two-case probe and roughly $0.5 for 82
generation-only cases, based on the preceding run rather than a current rate
guarantee. The runner still has no hard provider-cost stop; the token cap bounds
each completion but is not a total-dollar budget guard.
