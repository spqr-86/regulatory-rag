# G098: frozen All vs Jev context — 2026-10-22

Petr approved this diagnostic after discussing context overload. Exactly 30 Jev
scoring requests and two fresh generator calls ran; no retrieval, embeddings,
judges, automatic retries, LangSmith writes or production changes.

## Observations

| Arm | Fragments | Context chars | Generator input tokens | Reasoning tokens | Generation time | Finish |
|---|---:|---:|---:|---:|---:|---|
| All | 30 | 38164 | 15253 | 6131 | 21.76 s | stop |
| Jev | 15 | 20230 | 8823 | 4534 | 22.61 s | stop |

Context characters fell **46.99%**; full prompt characters fell 38.27%; actual
generator input tokens fell **42.16%**. Both returned answers on these fresh
calls. All's serialized request is identical to the low control in
`../G098_reasoning_low_off_2026-10-22/low.request.json`, which exhausted 16000
reasoning tokens. Thus exhaustion is not deterministic on this input; these
two successful completions do not establish that Jev cured it.

Provider costs:

- 30 Jev requests: **$0.002363214** (56267 input tokens, exact served version
  `typesafe/jev-1.14-20261014`). Sum of request elapsed times: 8.39 s.
- All generator: **$0.00883701**.
- Jev generator: **$0.0055647144**; selector + generator: **$0.0079279284**.
- Entire experiment: **$0.0167649384**. No embedding calls or unknown bills.

Observed Jev-chain cost was about 10.3% lower than All in this pair. Cache state
differs (All 0 cached input tokens, Jev 2882), so this is the observed invoice,
not an isolated/general cost effect. Generation itself was not faster; the
selector adds latency. Timing is not a full production end-to-end measurement.

## Manual comparison with the frozen reference

The reference from the preceding two-case manifest requires acknowledging
uncertainty while preserving the independent food-industry category in article
220 / paragraph 20. This experiment did not independently re-adjudicate that
reference as current law.

- **All:** directly says office workers must undergo examination. Correctly
  distinguishes the general food-industry category from the contact-based
  appendix work, but is more categorical than the reference. Classification:
  partial/overconfident relative to that reference; not a demonstrated legal
  falsehood from this experiment alone.
- **Jev:** distinguishes the contact-based work and the general category, and
  acknowledges no explicit office-worker exception. However it qualifies the
  general obligation by whether the employer has designated workers for its
  list, which the cited list-approval provision does not itself establish as
  discretion over the obligation. Classification: partial/unsupported condition.

The smaller context did not deliver a clean reference-matching answer. The
results do not support production activation or a claim that length alone
caused the earlier failures. They do demonstrate removal of substantial input
while retaining the main reference evidence.

## Selection and audit

The original saved context was split losslessly into its 30 existing blocks.
Jev used the standard single query/passage state layout and the existing
`parent_jev_evidence_relevance.txt` policy, fixed threshold **0.35**. Readable
document titles were bound to unchanged source-file hashes. No golden answer,
labels or earlier model answers were sent to Jev.

A selected numbered article/point retains every available block of that same
source/address. This kept original block 19 (score 0.26) alongside other
article-220 blocks. Retained original IDs:
`1,2,5,6,7,8,10,11,19,20,21,22,25,28,30`.

Post-selection controls in `review.json` confirm preservation of all available
article-220 blocks (2/19/20/21/22), complete paragraph 20 (5), and recorded
table-23 text including contact condition, periodicity and other cells (6/10).
Selected block bodies are unchanged; only citation numbering is updated.
No threshold tuning, manual additions or second selection call occurred.

Dropped standalone provisions include paragraph 4 (procedure/periodicity),
18 (frequency/deferral) and 21 (list fields). **Paragraph 21's text still occurs
in retained raw blocks 25/28/30**; removing its standalone copy did not remove
that information. Repetitions remain. This is a scope-question diagnostic,
not proof of complete preservation of every possible legal condition.

## Controls and reproduction limits

- Same generator `deepseek/deepseek-v4.1-flash`, v11 template, question, low
  reasoning, T=0, cap 16000, timeout 120 s, no retries.
- Fireworks pinned with fallbacks disabled and parameter support required;
  both responses confirm Fireworks. Serialized requests differ only in the
  user message (context subset, numbering and passage count).
- All renders to the original `914bced7…` hash; Jev to `3f6487cb…`.
- Selection changes composition and length together. This is not a pure length
  ablation, one case is not a quality benchmark, and one call per arm does not
  measure variability.
- The input already contained partial parent windows. No source expansion or
  further clipping occurred. Unlike the conservative full-norm pilot, whole
  saved table blocks could be removed in this diagnostic; runtime table
  protections remain unchanged. These results do not validate the older
  full-norm selector or its production integration.

`probe.py prepare` is offline. `select --paid` journals each request through
the existing Jev client (new selector ceiling $0.005, reserve $0.001); completed
scores replay without network. A replay with `_post` forced to raise reproduced
the exact selection, proving no new model calls. `generate --paid` requires the
post-selection review hash and refuses existing paid result journals.

Artifacts include immutable inputs, all 30 score journals, audited selection,
both complete LangChain replies and `summary.json`. Black/Ruff/diff/docs checks
pass. Application code was not changed for this diagnostic.
