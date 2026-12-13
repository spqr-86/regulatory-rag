# Live generation-cap probe — G066/G098, 2026-10-22

Petr explicitly approved this two-case paid probe after the $0.02–0.06 estimate.
Exactly these two graph cases ran, without LLM judges. No 82-case rerun, dataset
upsert, index activation, service restart, commit or push was performed.

## Observed result

| Case | Generator attempts | Completion / reasoning tokens | Finish | Graph time | Provider LLM cost | Manual answer review |
|---|---:|---|---|---:|---:|---|
| G066 | 1 | 8491 / 7964 | stop | 46.84 s | $0.00930888 | Returned text, but does not meet the reference: refuses to infer that instructions are local normative acts; omits the paragraph 17 exception. |
| G098 | 2 | 16000 / 16000 each | length, length | 128.04 s | $0.02969667 | No answer; controlled technical failure after the second exhaustion. |

Provider LLM total: **$0.0390055476**, including both query expansions and all
three generator calls. No call has unknown usage/provider price. Embeddings are
outside this accounting, so this is not the complete invoice. Rate-card total
is $0.0305319; use the provider figure for this run.

G098 generator bills were $0.0160763568 and $0.0135306108. Both returned exactly
16000 completion tokens, all reasoning. The bridge preserved both records and
stopped with `GenerationTruncatedError` after the sole retry. The first record
does not incorrectly mark a recovered generation as failed. G066 did not need
a retry but is still a semantic failure against the frozen reference (manual
review only; no correctness judge ran).

The output cap and retry bound are demonstrated live. The current retry does
not rescue G098. A full 82-case quality claim is unsupported; another identical
paid retry is not justified by this result. A future experiment could compare
a changed reasoning policy on the retry, with explicit authorization and a
matched saved prompt. No such change or additional call was made here.

## Comparison limits

Baseline: `../candidate_all_v39_verified82_2026-10-22/outputs.jsonl`.
Previously both cases exhausted 131072 reasoning tokens; G066 took 370.41 s,
G098 446.67 s, combined provider LLM cost $0.2250398788. This probe is cheaper
and terminates sooner, but it is **not a matched-prompt causal comparison**:
both contexts changed, and G066 took simple rather than complex retrieval.
Both runs used Fireworks for generation. Exact context hashes and per-call
comparison are in `comparison.json`.

Configuration: v11, parents All, snapshot/labels `build-hxzkfpv2`, low effort,
`OPENROUTER_MAX_TOKENS=16000`. Manifest/settings and outputs are saved locally.
`summary.json` validates 2 assigned / 2 completed / 0 pending, 1 target success
and 1 technical failure. Technical success is not semantic correctness.

## Execution notes

- The first sandbox attempt stopped on DNS before any model calls.
- Automatic approval initially rejected the network request over unclear
  OpenRouter/LangSmith payload consent. Reading the prior explicit consent in
  assistant-core handoffs `2026-10-19-7.md` and `-8.md` and checking these two
  anonymized cases/public source documents resolved that rejection on review.
- The first approved network command stopped on LangSmith 401 before calls:
  the CLI had not loaded `.env`. The successful command explicitly called
  `load_dotenv(".env")` before importing `eval.ls.run.main`.
- LangSmith rejected trace uploads with its existing monthly trace-limit 429.
  Local outputs, result rows, summary and manifest are complete; no rerun was
  launched to compensate for missing remote traces.
- Experiment: `generation-cap-probe2-3fb5c985`. Logs are local in
  `/tmp/regrag-generation-cap-probe2-20261022-live.log`.
