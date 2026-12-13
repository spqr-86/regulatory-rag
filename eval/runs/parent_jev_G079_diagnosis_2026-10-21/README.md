# Why G079 lost article 9: controlled diagnosis

**The immediate cause is deterministic filtering: the saved article-9 score was
0.25, below the 0.35 cutoff. Inspection and small controlled calls implicate input
preparation: an incomplete article, impoverished source headings, and placing the
passage inside question instructions instead of the standard query/passage state.**

No final answers or judges ran. Main selector prompts, defaults, earlier artifacts
and production configuration were not changed. Eight diagnostic Jev requests cost
**$0.002041872**, within their shared $0.005 limit. Combined with the first two
pilots, known billed cost is **$0.010511844**, below $0.02.

## What the failing request actually contained

The original expanded G079 request is recorded under
`../parent_jev_expanded_probe_2026-10-21/jev-calls/G079.json`.

- Question: who approves a СОУТ report if the chair is ill, and whether a deputy
  chair can be appointed by employer order.
- Candidate 13: `426-ФЗ.pdf::article:9:9`, **2525 characters**, marked
  `parent_complete=false`. Its window starts at part 4 and contains parts 4–7.
- Part 4 about who heads the commission is present. **Part 2, including approval
  of composition/procedure by employer order, is missing.**
- The stored complete article is **4522 characters** and includes parts 1–7.
  The <=3000-character All window was not a complete parent article.
- Human heading `Статья 9. Подготовка к проведению специальной оценки условий труда`
  was replaced in the selector payload by the machine address
  `426-ФЗ.pdf::article:9:9`.
- Shared state contains only `{"query": ...}`. Each question's instructions is
  an object containing both `task` and the candidate `passage`.
- Jev returned only `{"type":"noul","noul":0.25}`. It gave no reason or trace.
  The internal reason for that exact number is not observable.

Another actual candidate, `1206.md::item:16:21`, scores 0.36 and passes. Its body
discusses replacing a commission member for temporary incapacity, but this is an
occupational-disease investigation commission. The payload omits the original
human heading that explicitly names occupational diseases, retaining only `1206.md`
and a numeric parent address. This creates a source-scope ambiguity.

## Probe 1: text completeness, headings and completeness flag

`probe.py` reproduces the original relevance policy and query. Eight variants are
evaluated in each of two identical, fresh requests. IDs are labels only; no expected
scores, reference answers, special-case legal hints or reasoning prompts are sent.

| Input variant | Repeat 1 | Repeat 2 |
| --- | ---: | ---: |
| Original window + numeric heading | 0.19 | 0.19 |
| Window + human article heading | 0.21 | 0.17 |
| Full article + numeric heading | 0.34 | 0.35 |
| Full article + human heading | 0.33 | 0.29 |
| Wrong-topic commission rule + numeric heading | 0.32 | 0.31 |
| Same wrong-topic rule + actual document heading | 0.25 | 0.24 |
| Full article, deliberately retaining old false completeness flag | 0.36 | 0.33 |
| Original window, completeness field omitted | 0.25 | 0.21 |

Completing the article increases scores in these calls. The article title alone
does not rescue the correct article. Restoring the wrong-topic document title
lowers its score. The completeness flag alone is not a convincing explanation of
the failure. The deliberately false flag is a counterfactual diagnostic input,
not a proposed production representation.

The original saved expanded-batch window score was 0.25, whereas these repeated
eight-variant batches give 0.19. These scores are not deterministic; the batched
request also differs from the original 14-candidate batch. Do not treat each Noul
number as a stable, calibrated relevance score for these legal questions.

## Probe 2: standard state layout, with single-question controls

The official [TypeSafe RAG example](https://docs.typesafe.ai/cookbooks/classifying_rag_passages)
puts query and passage together in `state`, and uses the question instructions for
the classification task. `placement_probe.py` keeps the original query, policy,
candidate text/metadata and requested model, and tests that layout.

To avoid attributing a batch-size effect to layout, two additional old-layout
controls also ask just one question per request:

| Candidate | Old layout, one question | Standard state layout, two fresh calls |
| --- | ---: | ---: |
| Article-9 window | 0.25 | 0.37, 0.29 |
| Full article 9 | 0.38 | 0.59, 0.56 |

Old layout: query in state, task and passage inside an instructions object.
Standard layout: query and passage in state, unchanged task as a plain instruction.
Thus layout includes both placement of data and instruction shape; this experiment
does not separately isolate those two details. All calls return the same served
model version, `typesafe/jev-1.14-20261014`.

The strongest observed combination is **full article + standard state layout**.
The window remains borderline even with standard layout. Restoring full text and
using the documented layout therefore deserves a new general pipeline test before
choosing a threshold. This is one development case with small repeat counts, not
proof that the same repair makes the overall filter reliable or economical.

## Implications

1. Correct the input experiment before interpreting 0.25 as an accepted threshold.
2. Where bounded full norms are available, evaluate them rather than calling a
   cropped All window a complete parent. Preserve explicit incompleteness for
   units that exceed a justified bound.
3. Preserve readable source/provision context alongside stable IDs; do not blindly
   reuse a child's potentially stale legal address for another parent.
4. Test the documented query/passage state layout. Independent per-passage requests
   or another verified equivalent need a fresh latency/cost measurement; moving
   passages into instructions was a batching optimization with quality effects.
5. Retain the G079 omission as a diagnostic and validate on independent questions.
   No G079-specific rule, reference edit or silent threshold deployment was made.

## Artifacts and reproduction

- `manifest.json`, `results.json`, `probe.py`: eight variants, two fresh calls.
- `placement-manifest.json`, `placement-results.json`: standard layout, two repeats
  each for window/full article.
- `old-layout-manifest.json`, `old-layout-results.json`: single-question controls.
- `calls/*.json`: exact requests, replies, usage, billed cost and model version.

Run the scripts without `--paid` to inspect/rebuild manifests. Successful paid calls
replay from their journal. All scripts share `calls/` and its $0.005 guard, reserve
$0.003 per pending/unknown request, no automatic retries. The initial preparation
also verifies the earlier two pilots leave enough of $0.02 for this diagnostic.
