# Jev before parent expansion: first live pilot

**Result: cheap selection and a smaller prompt, but a confirmed loss of useful
parent context. Do not enable this child-only selector as a production default.**

User explicitly approved sending these eight questions and 157 regulatory chunks
to OpenRouter/TypeSafe for a Jev pilot with a $0.02 accounted-cost limit. The earlier
auto-review refusal was resolved by this explicit approval. Only selection ran;
no answer generation, judges, embeddings, search, LangSmith or production changes.

## Observed results

Model requested: `typesafe/jev-1.14`; served in all eight replies:
`typesafe/jev-1.14-20261014`. Independent Noul questions for each raw chunk, batched
into one request per case. Initial threshold 0.35, frozen before the live calls.
Parent/sanitize/pack behavior is identical to the All arm.

| Case | Chunks before → selected | All prompt characters | Selected prompt characters | Jev billed USD |
| --- | --- | ---: | ---: | ---: |
| G002 | 15 → 12 | 24,617 | 20,541 | 0.000299754 |
| G043 | 14 → 6 | 24,733 | 12,357 | 0.000288624 |
| G044 | 15 → 5 | 26,468 | 13,012 | 0.000287112 |
| G058 | 24 → 18 | 31,548 | 26,420 | 0.000489888 |
| G005 | 24 → 12 | 33,007 | 18,136 | 0.000488838 |
| G020 | 24 → 7 | 27,902 | 21,226 | 0.000467418 |
| G079 | 24 → 3 | 27,709 | 13,693 | 0.000504000 |
| G080 | 17 → 9 | 35,578 | 20,250 | 0.000335496 |
| Total | 157 → 72 | 231,562 | 145,635 | 0.003161130 |

Eight of eight requests succeeded and returned billed cost. Input usage: 75,265
tokens. Median per-request elapsed time: 0.328 seconds; serial request time sum:
2.796 seconds. These are measured client request times, not full-pipeline latency.
Prompt characters fell **37.11%**; selected raw chunks fell **54.14%**. Character
reduction is not a measurement of generator token usage or net monetary savings.

All **11 of 11 labelled relevant raw chunks already present in the frozen candidate
sets** survived. That denominator excludes labelled chunks not retrieved. More
importantly, the labels do not cover every useful route to a parent: the manual
finding below invalidates treating 11/11 as proof of completeness.

## Confirmed omission: G079

The question concerns approval of a special-assessment report when the commission
chair is ill and appointing a deputy. In frozen All context, raw fragment **23**,
`426-ФЗ.pdf#72`, provides access to `426-ФЗ.pdf::article:9:9`. That parent window
contains part 4, concerning who heads the commission; this information is used by
the existing reference answer.

The raw child itself contains a tail about special-assessment features and a
government approval clause. It does **not** contain the chair provision. Jev
scored it **0.10** and dropped it at 0.35. No other retained child loaded article 9.
The selected context therefore lost a useful rule that All supplied. At the same
time, an irrelevant occupational-disease commission chunk, `1206.md#91`, survived
with 0.37. This is a context omission, not a measured error in a newly generated
answer: no final answers were generated. G079's previously known generation
failure does not erase this separate evidence loss.

Mechanism: **relevance of the visible child is not the same as usefulness of the
parent it unlocks**. A selector cannot reliably evaluate hidden parent text from an
uninformative tail alone. The current raw retrieval labels omit this access path.
Do not add a G079-specific rule or silently repair labels to make the pilot pass.

## Offline threshold sensitivity

The same saved probabilities were replayed without further paid calls:

| Threshold | Selected / 157 | Prompt character reduction | G079 article-9 access kept |
| ---: | ---: | ---: | --- |
| 0.10 | 136 | 7.34% | Yes |
| 0.20 | 109 | 22.41% | No |
| 0.35 | 72 | 37.11% | No |
| 0.50 | 49 | 48.64% | No |

Each setting retained the same 11 raw labelled hits, further illustrating the
coverage limitation of that proxy. This is a sensitivity audit, not a retuned or
accepted threshold. Lowering to 0.10 restores this particular access path while
largely removing the context reduction; it is not an established solution.

## Decision and possible next experiment

Leave production unchanged. Net price and final-answer correctness/citation
completeness are unmeasured. A next candidate is to let cheap Jev inspect the
expanded legal units, then send only retained units to the answer model. This
would expose the information it is asked to judge; it may cost more selector
tokens and still needs its own quality/cost comparison. No such calls were made.

Artifacts: `manifest.json` contains the reviewed requests, `jev-calls/*.json`
contains request hashes, actual replies and billed costs, `report-0.35.json`
contains case-level selection/size/label data, and `selection-audit.json` preserves
the omission and offline threshold sensitivity. The underlying eight cases are
purposively selected development examples, one sample each, not held out.
