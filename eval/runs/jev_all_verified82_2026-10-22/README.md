# Verified-82: frozen All/Jev comparison without judges — 2026-10-22

Status: **complete**. User explicitly requested Jev across the complete current
dataset and comparison with All, without a judge. All 2204 selection requests,
150 fresh generator calls and 14 replayed no-context rows are accounted for.
No unknown bills, provider errors or incomplete cases. `validation.json` checks
the complete ledger, input identity and served providers.

## Results

| Metric | All | Jev |
|---|---:|---:|
| Fresh technical answers | 74/75 | 75/75 |
| Replayed no-context/OOS replies | 7 | 7 |
| Context fragments | 2204 | 528 |
| Context characters | 2842618 | 796194 (−71.99%) |
| Generator input tokens | 1018168 | 439105 (−56.87%) |
| Generator reasoning tokens | 148172 | 160144 |
| Generator provider cost | $0.3340818768 | $0.2184280308 |
| Selector provider cost | $0 | $0.137850846 |
| Selector + generator provider cost | **$0.3340818768** | **$0.3562788768** |
| Generation latency p50 | 7.41 s | 9.48 s |
| Generation latency p95 (nearest rank) | 21.85 s | 17.73 s |

Jev substantially reduced input and reduced generator-only cost by about 34.6%,
but the full selector+generator bill was **6.64% higher** in this run. Selector
latency p50 was 7.36 s; median per-case selector + generation time was **16.67 s**
vs All generation p50 7.41 s. Those exclude the shared upstream retrieval and
do not constitute production service latency. Generating on less input was not
faster at the median; total reasoning tokens also increased.

**G098** was the only technical difference: All exhausted 16000 reasoning
tokens (length), while Jev returned an answer. Both arms returned answers on
the other 74 generation cases. This measures completion, not answer correctness.
The seven OOS replies (G035–G041) replay the original graph output and do not
measure a fresh domain-gate decision.

Entire experiment cost: **$0.6903607536**, below the $1.50 reservation guard.
No search/embedding or judge costs were incurred. Every upstream bill is known.

## Answer quality and retention limits

**No correctness, groundedness or citation-quality scores were produced.**
No claim that 75 technical completions mean 75 correct answers is supported.
All answers are saved for human inspection or a separately authorized later
evaluation without regenerating them.

Post-hoc block controls in `retention-audit.json` confirm retention of G005
paragraphs 16/17, all available G079 article-9 blocks, G098 article 220 /
paragraph 20, and G020's block containing row 18.2. However standalone
paragraphs 47 and 100 in G009 and paragraph 7 in G015 were dropped. Exact
normalized-body checks do not find their complete bodies repeated in retained
text; partial overlap or the downstream effect is not a legal-completeness
verdict. This is a known selector risk, not a reason to silently tune the cutoff.

The trial demonstrates compression and one fewer observed technical failure.
It does not demonstrate better semantic quality, cheaper total processing, or
a universally faster service. Existing partial windows and lack of full
dependency closure remain limitations; production activation is not validated.

## Artifacts

- [All 82 paired answer rows](comparison.md) — 75 fresh pairs plus seven source
  no-context replies. Technical failures are explicit rather than omitted.
- `comparison-summary.json` — final comparison metrics; `pairs.json` — per-case
  costs, timing, statuses, selected IDs and answer hashes.
- `summary.json` — runner counters; `validation.json` — complete final checks.
- `manifest.json`, `run-settings.json` — frozen inputs and pre-run configuration.
- `selection/`, `jev-calls/`, `requests/`, `answers/`, `budget/` — all individual
  checkpoints, raw responses and bills. `stage-errors.json` is empty.

Observed cache input differs: All 201504 cached tokens, Jev 204024. Both the
cache and the stochastic answers influence price/time. One fresh response per
arm/case and a development dataset do not measure repeatability or an unseen
quality improvement. The rendered messages differ in the evidence subset,
numbering and fragment count; all non-message request parameters match across
all 75 pairs.

## Protocol

Protocol:

- Frozen contexts from `../candidate_all_v39_verified82_2026-10-22/outputs.jsonl`:
  75 generation cases and 7 original no-context/OOS replies. OOS replies are
  replayed locally in both arms, not new graph/domain-gate measurements.
- 2204 Jev query/passage requests, served model pinned to
  `typesafe/jev-1.14-20261014`, existing relevance policy, threshold 0.35.
  All available blocks of a selected numbered norm in the same heading are kept.
  Whole saved table blocks may be removed in this diagnostic; application table
  protection is unchanged. Existing partial windows remain partial.
- Up to 150 fresh answer calls (75 paired cases), alternating arm order across
  cases, 4 workers. Same Flash/Fireworks, v11, low reasoning, T=0, cap 16000,
  timeout 120 s, no automatic generation retries.
- No search, embeddings, LangSmith or LLM judges. No accuracy scores are
  inferred from token reduction, completion, citation presence or changed text.
- Accounted-cost ceiling **$1.50**, with reservations held for active/unknown
  calls. Expected $0.7–1.2; this local guard is not an upstream account limit.
  Per-case selector reserve $0.008; per-generation reserve $0.04.
- Separate source-bound titles; selector sees no reference answer, labels,
  earlier model answer, or score. No thresholds are tuned after observing results.

Checkpoints: `selection/`, `jev-calls/`, `requests/`, `answers/`, `budget/`.
Log: `/tmp/regrag-jev-all82-run.log`. Runner:

```bash
../regulatory-rag/.venv/bin/python -m eval.frozen_jev_compare run --paid \
  --ceiling 1.5 --selector-workers 4 --generation-workers 4
```

`prepare` and `report` are offline. Completed calls are not repeated. Unknown or
pending cost journals block blind replay and retain their reservation. A
cross-process lock prevents two pipeline processes in the same output directory.

Offline preparation, 39 focused tests (12 new budget/selection invariants),
Black/Ruff passed before the paid run. Active services/index/settings were not
changed; no commit or push was requested.
