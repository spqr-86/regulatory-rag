# Jev after parent expansion: second live pilot

**Result: $0.005308842 for eight cases. At the initial 0.35 threshold, the prompt
is 45.64% shorter but G079 still loses the useful article-9 rule. Offline replay
at 0.25 retains that rule with a 34.76% reduction. The lower threshold is a
development candidate, not an independently validated production setting.**

User approved this second experiment after the proposal to let Jev inspect already
expanded parents. Eight requests sent the same questions and 148 passages from
the frozen All context to OpenRouter/TypeSafe. Accounted-cost ceiling $0.02,
reservation $0.012. No answer generation, judges, search or embeddings ran.

## What changed

`prepare --stage expanded` constructs exactly the context that All would receive:
source-bound parent windows up to 3000 characters, deduplication, sanitization and
the same 30-passage/60,000 approximate-token packing limits. Jev gets those 148
passages, rather than the 157 original raw children. It can also see parent
addresses and available completeness metadata. After selection, the generator
context is a literal subset: **no second parent expansion** can reintroduce a
rejected passage. These windows are not guaranteed complete legal units.

The expanded-stage relevance instructions are separate from the raw-stage prompt
and no longer ask whether to retain a child for reading its parent. The first
pilot's requests, scores, policy and results are preserved. This compares two
pipeline variants; prompt wording and metadata also differ, so it is not an
isolated estimate of changing only text length.

## Measurements

All eight replies succeeded, served by `typesafe/jev-1.14-20261014`. Billed cost
is from OpenRouter `usage.cost`, with 8/8 coverage. Input usage: 126,401 tokens.
Median request elapsed time: 0.393 seconds; serial request time sum: 3.267 seconds.
These are selector request times, not full-pipeline latency.

| Case | Expanded candidates | Kept at 0.35 | Kept at 0.25 | Prompt chars at 0.25 | Jev billed USD |
| --- | ---: | ---: | ---: | ---: | ---: |
| G002 | 18 | 11 | 14 | 22,228 | 0.000546378 |
| G043 | 11 | 2 | 3 | 10,767 | 0.000490854 |
| G044 | 18 | 1 | 4 | 11,494 | 0.000555030 |
| G058 | 22 | 10 | 16 | 24,705 | 0.000712824 |
| G005 | 21 | 11 | 12 | 17,892 | 0.000771750 |
| G020 | 28 | 9 | 18 | 18,300 | 0.000836220 |
| G079 | 14 | 4 | 5 | 17,073 | 0.000585354 |
| G080 | 16 | 9 | 13 | 28,608 | 0.000810432 |
| Total | 148 | 57 | 85 | 151,067 | 0.005308842 |

The same All prompts total 231,562 characters. At 0.35, selected prompts total
125,878 characters; at 0.25, 151,067. Characters are not API token counts and do
not establish net cost savings after paying the selector. The first raw pilot
cost $0.00316113 and produced 145,635 prompt characters at 0.35, with the same
known G079 omission.

## G079 and targeted controls

Candidate 13 is now the actual article-9 window, including the rule about who
heads the commission. Jev scores it **0.25**, compared with 0.10 for its raw child
in the previous variant. At 0.35 it is still excluded; at 0.25 (inclusive) it is
retained. An occupational-disease commission rule, `1206.md::item:16:21`, is also
retained at both thresholds with 0.36, despite belonging to a different activity.
The wrong-topic false positive therefore remains.

At 0.25, targeted text checks also retain the observed provisions for G043's
commission size, G044's training periodicity, G058's primary briefing/stage
sequence, and G005's main rule and exception. These checks are incomplete
diagnostics, not a correctness score or evidence of full coverage. No retrieval
labels or golden references were changed. Raw chunk label retention is not
reported for expanded selection because parent replacement changes the ID/text
relationship; actual selected text must be inspected instead.

## Offline threshold sensitivity

All rows below reuse the same eight saved replies; **no additional paid calls**:

| Threshold | Kept / 148 | Prompt character reduction | G079 article-9 rule |
| ---: | ---: | ---: | --- |
| 0.10 | 130 | 13.69% | Kept |
| 0.20 | 98 | 28.09% | Kept |
| 0.25 | 85 | 34.76% | Kept |
| 0.30 | 65 | 41.99% | Dropped |
| 0.35 | 57 | 45.64% | Dropped |
| 0.50 | 38 | 52.30% | Dropped |

0.25 was examined after inspecting the known development failure; reporting it
as an accepted or held-out result would overstate the evidence. The CLI default
remains 0.35, production is unchanged, and no thresholds were silently deployed.

## Reproduce and next decision

```bash
../regulatory-rag/.venv/bin/python -m eval.parent_jev_probe prepare --stage expanded
../regulatory-rag/.venv/bin/python -m eval.parent_jev_probe report --stage expanded --threshold 0.25
```

`select --stage expanded --paid --ceiling 0.02 --reserve 0.012` replays the
successful calls without another payment. A changed request cannot reuse a case
journal. Manifest hashes bind the source retrieval, sidecar and stage policy.
To measure final answer correctness/citation coverage and net monetary cost, the
matched All/Jev generation phase still needs to run under a separate chosen
generation budget. An explicit candidate command is:

```bash
../regulatory-rag/.venv/bin/python -m eval.parent_jev_probe generate --stage expanded --threshold 0.25 --paid --ceiling 0.10 --reserve 0.02
```

That generation command **has not been executed**. This pilot alone does not
justify enabling the selector or claiming cheaper final answers. Independent
questions are also needed to validate any threshold chosen from these cases.

Artifacts: `manifest.json`, `jev-calls/*.json`, `report-0.35.json`,
`report-0.25.json`, `threshold-sensitivity.json`, `selection-audit.json`.
Implementation checks: 18 Jev tests pass; targeted parent tests 96 passed /
1 skipped; full offline gate 1998 passed / the same 2 pre-existing telemetry
TestWiring failures / 3 xfailed / 5 deselected. No new failures.
