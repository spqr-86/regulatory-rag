# G098 provider comparison — stopped on provider overload

Status: **stopped after four attempted requests out of six**. Petr explicitly
approved the saved G098 prompt/context, OpenRouter with downstream
Fireworks/Together, six requests and the $0.30 ceiling. The fourth request failed
with Fireworks 503 / service overloaded and returned no usage or price. The
unknown-cost guard stopped the run; calls five and six were never attempted.
A paid-started marker exists; do not run the command again or remove the marker.

## Observed results

| Call | Provider | Outcome | Seconds | Visible chars | Reasoning tokens | Known provider USD |
|---|---|---|---:|---:|---:|---:|
| 1 | Fireworks | length, empty answer | 82.98 | 0 | 16000 | 0.023775900 |
| 2 | Together | stop, answer returned | 7.30 | 1728 | 2891 | 0.008681100 |
| 3 | Together | stop, answer returned | 8.24 | 1729 | 2873 | 0.004164492 |
| 4 | Fireworks | 503 / overloaded | unavailable | unavailable | unavailable | unknown |

The Fireworks raw response contains 64,915 reasoning characters: 205 paragraphs
longer than 80 characters, 67 unique, maximum 32 identical occurrences of one
paragraph. This directly reproduces repetitive reasoning before local parsing.
The two Together responses have 19/19 and 14/14 unique long paragraphs. Their
visible answers were not assessed for correctness.

Known provider cost is **$0.036621492**. The fourth request's price is unresolved;
its **$0.05 reservation remains held**. Known cost plus held reservation is
$0.086621492 within the $0.30 accounting ceiling. Do not describe the known cost
as the exact total bill, or assume the 503 request was free.

`validation.json` independently checks all three completed responses against the
manifest and recorded exact request/response bytes, source/prompt hashes, request
IDs, billed-cost journals and the partial summary. There are exactly four
attempt journals, one unknown-cost call, and no calls five or six. Independent
read-only review confirmed the cycle, matched inputs and correct stop.

This provides a limited candidate workaround through Together. Both arms used
OpenRouter, so it does not isolate the gateway from model/serving behavior.
One Fireworks completion and two Together completions are insufficient for a
provider reliability or quality comparison. The 503 is an availability failure,
not another observed reasoning loop. No automatic repeat or runtime change was
made.

The first preflight stopped before any inference because the Fireworks metadata
status changed from 0 to -2 (recent uptime: 93.33% over 30 minutes, 100% over five
minutes). That initial snapshot is preserved in `endpoints-preflight-01.json`.
For this diagnostic, status -2 is recorded rather than treated as proof that the
endpoint cannot serve the pinned request. Other status values still block.
Price, parameter, route, retry, call-count and cost checks are unchanged; the
observed nonzero Fireworks status is a confound for any quality/latency conclusion.

## Offline trace inspection

`trace-audit.json` verifies exact character spans without exporting reasoning text:

| Failed response | Exact repeated block | Consecutive repeats | Share of reasoning |
|---|---:|---:|---:|
| Current Fireworks call 1 | 1,472 characters / 8 paragraphs | 29 | 65.76% |
| Historical Fireworks repeat 3 | 8,108 characters / 44 paragraphs | 6 | 74.92% |

The current stable cycle starts at character 21,749 (zero-based), approximately
one third of the reasoning text. A draft answer already appears in reasoning,
but repeated reconsideration of the broad worker category versus the
food-contact condition replaces the transition to final content. The output cap
ends this already-repetitive sequence. Character positions are not timestamps;
these non-streaming responses contain no timing for individual reasoning steps.

Both raw responses have one choice. `reasoning_details[0].text` mirrors
`reasoning`; repetitions exist inside either field separately. They are not an
artifact of concatenating the two representations during analysis. Both native
and normalized finish reasons are `length`, with 16,000 reasoning tokens and
null final content. The two failures share no identical long paragraph, so their
repeated blocks are distinct, not an identical historical response returned again.

The source prompt includes 30 fragments with 26 distinct normalized text bodies:
fragments 24/27/29 are duplicates, as are 25/28/30. These duplicates and the
instruction complexity are possible contributing factors; no causal ablation
has been performed. Both providers received these same inputs. Successful
historical Fireworks answers also vary in how they resolve the question, so
completion through Together does not by itself settle answer quality.

The observed failure mechanism is repetitive reasoning without a final-content
transition. Its underlying cause remains unresolved: these traces do not expose
native generation settings, exact weights/quantization, serving revisions, or
an independent direct-provider response. The separate 503 request is evidence
of an availability problem, not proof of what caused the preceding loop.

## Provenance of duplicate input fragments (offline follow-up)

The frozen prompt comes from `generation_cap_probe2_2026-10-22`, not the earlier
candidate-82 context. Its context SHA256 is
`d796fcd8af5267d6368d97ff7cd15eb0dbe13aff5cb06f7e715e11250f13430d`.
The earlier candidate run removed 31 duplicate parent windows; the actual source
of this frozen request removed **34**. Do not mix those two runs' counters.

`trace_duplicates.py` loads the saved retrieval passages, the original snapshot
through read-only SQLite, and its parent sidecar. With BM25 re-search explicitly
disabled, an isolated replay through the real expansion/merge/parent functions
reproduces the relevant duplicate counts. It does not reproduce the entire
historical context; `duplicate-lineage.json` records this limitation.

1. Retrieved chunks `29н.pdf#95`, `#96`, and `#94` share the same page-9 bounding
   box. The two duplicated texts each correspond to a single indexed chunk:
   `#93` (final fragments 24/27/29) and `#97` (25/28/30).
2. `expand_cross_references` collects bbox siblings 93 and 97 once, but its final
   output loop inserts those siblings after **each** original passage with the
   same bbox. Thus each sibling is emitted three times.
3. `_merge_new_at_tail` filters new passages against the original base list, but
   does not update its seen set while scanning new additions. These duplicates
   survive the merge.
4. Parent sidecar entries for 93 and 97 have `preserves_child=false`. Parent
   replacement correctly keeps the original text to avoid losing evidence.
   Those original-child branches bypass the parent-window seen map, leaving all
   three copies. The parent windows themselves are deduplicated separately.
5. The final formatter adds numbering and renders those remaining copies.

The narrow correction belongs first in bbox sibling emission: emit each added
source/chunk once across all anchor passages. An additional merge invariant can
prevent repeated new entries. Removing all originals beside parents would risk
losing conditions and is not justified by this finding. No production fix was
made in this investigation. The contribution of these input duplicates to the
Fireworks reasoning loop remains untested.

## Local deduplication correction, 2026-10-30

`src/v7/cross_ref.py` now emits each bbox sibling once across matching anchors,
next to its first anchor. `src/v7/pack_context.py` updates the seen set for each
new addition, using its existing source/text equality rule. Original base
passages, distinct texts and cross-source evidence remain preserved. Parent
replacement and its original-child preservation policy are unchanged.

Two regressions failed before the fix and passed afterward; all 48 tests in the
cross-reference/packing files passed. The offline G098 replay now records one
occurrence each of chunks 93/97 after expansion, merge and parent replacement
(`duplicate-lineage-fixed.json`), versus three before. Reproduce with:

```sh
PYTHONPATH=. ../regulatory-rag/.venv/bin/python eval/runs/G098_provider_compare_2026-10-29/trace_duplicates.py --expect-fixed
```

Broad non-integration/non-slow gate excluding sandbox-sensitive API tests:
2051 passed, 1 known `TestWiring.test_jsonl_stays_the_default_writer` failure,
3 xfailed, 5 deselected. Explicit JSONL environment did not resolve that existing
full-suite telemetry failure; no telemetry changes were made. The 20 mocked API
tests passed separately outside the sandbox. Black/Ruff and `check_docs --ci`
passed. No new provider calls, activation, commit or push occurred.

This fixes input duplication, not the untested cause of the Fireworks loop.

## Concrete experiment

- Source: `../G098_raw_repeats_2026-10-22/repeat-1.request.json`.
- Prompt SHA256: `914bced71625ca447479c6dd56324ab3472eb216e808f86c61e065b654d11459`.
- One saved user message: 46,861 characters / 83,759 UTF-8 bytes, containing the
  original G098 question, generation instructions and saved normative context.
  The payload is in `manifest.json`; API keys and authorization headers are absent.
- Destination: OpenRouter `https://openrouter.ai/api/v1/chat/completions`, with
  downstream Fireworks or Together selected explicitly. The existing project key
  is used only to authorize with OpenRouter.
- Six calls in order Fireworks, Together, Together, Fireworks, Fireworks, Together.
  Same model `deepseek/deepseek-v4.1-flash`, prompt, reasoning low, T=0,
  max completion 16,000, stream=false, client retries=0, timeout=120 seconds.
- Only provider routing differs between arms. Both disable fallback and require
  parameter support, exclude `fireworks/us` and `fireworks/spot`, and cap allowed
  provider prices at $0.30/M input and $1.20/M output tokens.
- Accounting ceiling $0.30; reserve $0.05 before each request. Conservative bound
  from prompt UTF-8 bytes plus 1,000 overhead tokens and 16,000 output tokens is
  $0.0446277 per request at the price caps. This is a guard based on provider
  pricing/token semantics, not a prepaid billing limit enforced by OpenRouter.
- Save exact HTTP request/response bodies, semantic request JSON, allowlisted
  response headers, token usage, provider-reported cost and repeated-paragraph
  counts. Never save authorization headers. Unknown cost, unexpected provider,
  changed request, or exceeded reserve stops further calls. Paid-started marker
  prevents rerunning a started experiment; do not remove it to replay calls.
- No retrieval, embeddings, judges or LangSmith calls. No runtime deployment.

## What it can establish

The observed Fireworks failure and two Together answers suggest a possible
serving-path workaround. They do not isolate OpenRouter: both arms use it. Different weights,
quantization, server revisions and interpretations of reasoning effort remain
possible confounders. The planned three calls per arm were not completed.
Successful completion is not answer correctness; no legal reference is rejudged.

Direct Fireworks was the preferred comparison, but no Fireworks key was found in
the current environment, project `.env`, or the inspected local project/config
files. This does not establish that the user has no Fireworks account elsewhere.

## Verification completed

`offline_check.py` replays recorded real G098 replies via MockTransport. Only the
provider label is adapted for the simulated Together arm; these are not actual
Together outputs. Checks passed for six-call bound, identical generation inputs,
exact request/response byte preservation, empty-length recording, unknown-cost
stop, wrong-provider stop with known billing preserved, over-reserve stop, and
duplicate-run refusal. Black (target Python 3.13) and Ruff passed for both scripts.
Independent read-only review found no blocking budget/routing issues.

Prepare without network or charges:

```sh
PYTHONPATH=. ../regulatory-rag/.venv/bin/python eval/runs/G098_provider_compare_2026-10-29/probe.py
```

Execution command (run stopped; exclusive marker prevents repeats):

```sh
PYTHONPATH=. ../regulatory-rag/.venv/bin/python eval/runs/G098_provider_compare_2026-10-29/probe.py --paid
```

Official references checked on 2026-10-29: [model provider metadata](https://openrouter.ai/api/v1/models/deepseek/deepseek-v4.1-flash/endpoints),
[routing, endpoint variants and max_price](https://openrouter.ai/docs/guides/routing/provider-selection).
