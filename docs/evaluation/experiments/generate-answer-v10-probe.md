# generate_answer v9 → v10 probe on 7 failures, and open cases

## Question

Do v9 and v10 fix the wrong answers of baseline 82 (v8) that opened with «прямого ответа
нет» while the labelled fragments were in context? Which failures are prompt errors, and
which are retrieval or reference errors?

## Setup

- **Cases:** G062, G067, G079, G080, G088, G095, G145, the 7 wrong answers with the full
  labelled context in baseline 82.
- **Prompts:** `generate_answer` v9 (refusal only when no norm supports a conclusion), v10
  (silence of a norm is an answer: a general norm covers a special case, an absent duty is
  stated, no ban or order is read into a text).
- **References:** G067, G079, G095, G145 were reworked on 2026-10-20: advice and details
  nobody asked about moved to `ground_truth_extra`. G067 was narrowed again to p. 12 of 766n.
  G080 is unchanged (decided 2026-10-18).
- **Runs (2026-10-20, artifacts uncommitted):** `eval/runs/v9_probe_G145_2026-10-20`,
  `eval/runs/v9_probe6_2026-10-20`, their correctness rejudge on the reworked references
  `*_rejudge_newref`, and `eval/runs/v10_probe7_2026-10-20`. Paid: $0.13 + $0.014 + $0.128.

## Results

| Case | v8 | v9 (new refs) | v10 | Cause of the v10 result |
|---|:-:|:-:|:-:|---|
| G062 | 0 | 1 | 1 | — |
| G145 | 0 | 1 | 1 | — |
| G095 | 0 | 1 | 1 | v9 passed with a refusal-shaped answer; v10 states «хранить не обязан, учёт обязателен» |
| G088 | 0 | 0 | 1 | v9 read a mandated order into p. 21 of 772n; v10 fixed |
| G079 | 0 | 0 | 0 | open, see below |
| G067 | 0 | 0 | 0 | p. 12 of 766n not retrieved; the reference was scored before the second rework |
| G080 | 0 | 0 | 0 | open, see below |

v10 correctness counts come from `assessments.jsonl`. `summary.json` reports 3/6: G145 is
scored but missing from `results.jsonl`. G088 groundedness is a judge format error.

## Interpretation

The failures left on v10 are retrieval misses, not prompt errors. The query expander
(`query_expand` v1) writes 3 reformulations per run, and the original question does not
reach the norm by itself (G079, G067) or reaches it only weakly (G080). Whether the norm
enters the context depends on whether a reformulation happens to use the wording of the
law. RRF keeps only the top 12 (`rrf_merge(top_k=12)`).

A higher weight for the original query was rejected after a replay: in G079 it pushes ch. 2
of art. 9 down (v9: rank 5 → 12 at weight 3). The original question is conversational and
further from the norm than the reformulations.

v10 risk seen on G067: with an incomplete context, the rule «обязанность не установлена»
turns a refusal into a wrong claim («обязанность принять … прямо не установлена»).

## Open cases (left as is on 2026-10-20, Petr)

- **G079.** Who approves the SOUT report when the commission chair is ill. v10 answers
  parts 1–2 and stops at «прямо не установлено» for the replacement of the chair.
  Ch. 4 of art. 9 426-FZ was in context. Ch. 2 of art. 9 (composition by order) was found
  by 2 of 3 reformulations in v9 and by 1 of 3 in v10, at RRF rank 5 → absent.
  Considered: a prompt rule about who appoints and replaces the holder of a role; moving
  item 3 to `ground_truth_extra`; parent mode `all` (the window of ch. 1 contains ch. 2;
  mode `rule` does not replace it).
- **G080.** SOUT after a seat change and a second monitor. p. 3 of ch. 1 art. 17 426-FZ
  (change of process, replacement of equipment) was at RRF rank 4 in v9 because one
  reformulation used the law's wording, and at rank 17 in v10, which the top 12 cut off.
  The reference is a Rostrud opinion («полагаем», «новое помещение»), kept on 2026-10-18.
  Considered: a larger RRF top-k; a reformulation in the wording of the norm.

## Next action

On the next run of the 82 cases, look for the same patterns: the norm reached only through
reformulations, the norm cut at RRF ranks 13–20, and «не установлено» stated without the
regulating fragment in context. Decide on G079 and G080 only if the patterns repeat.
Replay scripts used here are not in the repository.
