# G098: reasoning low vs off on one frozen prompt — 2026-10-22

Petr approved this comparison after the preceding two-case cap probe. Exactly
two fresh generator calls ran: low, then off. No retrieval, embeddings, judges,
transport/bridge retries, LangSmith writes or runtime activation in this probe.

## Result

| Mode | Seconds | Completion tokens | Reasoning tokens | Finish | Visible answer | Provider USD |
|---|---:|---:|---:|---|---|---:|
| low | 46.29 | 16000 | 16000 | length | none | $0.0135306108 |
| off | 5.38 | 1225 | 0 | stop | returned; semantic failure against reference | $0.00422667 |

Total provider cost: **$0.0177572808**. These calls used the saved prompt
directly, so no additional embedding cost was incurred.

Disabling reasoning produced an answer in this run, while low reproduced the
exhaustion on the identical saved input. It did not recover a correct answer.
One case and one call per arm do not establish general reliability or a
production-wide quality/cost/latency effect.

## Manual semantic review (no LLM judge)

The frozen reference distinguishes the independent categories in paragraph 20
and records uncertainty about the office-worker question. The off answer quotes
those categories, then says:

> То есть для работников пищевой промышленности основанием осмотра служит выполнение работ, предусмотренных приложением (в частности, п. 23).

That inference combines two separately listed categories into a joint
condition. The answer then uses it to support a more categorical conclusion
than the reference. The failure is in the synthesis of available evidence:
the relevant paragraph 20 is present as fragment 5, and the response cites it.
This is a comparison to the saved evaluation reference, not a new legal review.

## Controls and limits

- Source: G098 in `../generation_cap_probe2_2026-10-22/outputs.jsonl`.
- Same v11 template, question, all 30 saved fragments (38164 context chars),
  and complete rendered user message. Prompt hash begins `914bced7`, matching
  the source generator log; full SHA-256 is in `manifest.json`.
- Same `deepseek/deepseek-v4.1-flash`, temperature 0, cap 16000, timeout 120 s.
- Provider pinned to `fireworks` with fallbacks disabled and parameter support
  required. Both responses confirm serving provider `Fireworks`.
- Offline serialized-body comparison proves the only request-body difference
  is `extra_body.reasoning`: `{"effort":"low"}` vs `{"enabled":false}`.
- Provider-reported reasoning usage confirms off was honored (0 vs 16000).
- Order was low then off. Cache state was not matched: low reports 15124
  cached input tokens; off reports 0. Reported prompt token counts differ
  (15253/15227) despite identical message text. Do not interpret cost or time
  ratios as an isolated universal effect of the mode.
- The shared LangChain client does not preserve the provider's raw reasoning
  text. Counters establish budget exhaustion, not a specific repeated internal
  argument or its cause.

Artifacts: frozen manifest, both serialized requests, both complete LangChain
responses and `summary.json`. No application code/settings were changed during
the comparison. The previous token-cap implementation remains local.

## Reproduction

`probe.py` uses the existing client factory. Without `--paid` it validates the
frozen inputs and generates request artifacts without model calls. With
`--paid` it attempts exactly one call per mode; existing paid journals block
automatic repetition. A new paid experiment needs separate authorization and
a fresh directory.

[OpenRouter reasoning controls](https://openrouter.ai/docs/guides/best-practices/reasoning-tokens)
and [provider routing controls](https://openrouter.ai/docs/guides/routing/provider-selection).
