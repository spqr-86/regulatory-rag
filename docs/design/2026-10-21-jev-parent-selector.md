# Jev selection before or after parent expansion

## Automatic preparation on new uploads

`index.py` now prepares structural evidence for every source in a new candidate
snapshot, then builds the parent sidecar from those same parsed units after stored
content verification. The readiness report binds both artifacts by checksum.
Changed source bytes prevent publication of a readiness report. Unknown structure
or unsupported optional extraction retains indexed originals with explicit findings;
norm-level findings prevent the experimental selector from dropping affected units.
No paid calls were used to validate this path; production activation remains separate.

PDF reconstruction now preserves appendix markers before joining lines, fixing
three falsely inflated item parents. Single-article extracts, including prefixed
code names, retain their parts inside the article. Long articles are partitioned at
part/paragraph boundaries with repeated introductions and a keep-together flag.
Markdown table rows repeat headers/group labels; surrounding prose remains shared
context. Exact offset partitions cover every stored character. The Jev pilot can
consume the snapshot/source-bound bundle via `--structure`: it packs adjacent
article parts into windows up to 12,000 characters, scores each window, then uses
the maximum score to keep or drop the entire canonical norm. All expected scores
must be present. Problematic units bypass filtering. Runtime use remains opt-in.

Full-corpus check: all 19 documents preserve the earlier parsed source content
modulo whitespace; 2,563 norm partitions and 7,704 parts validated. Thirteen
documents pass structural checks, six require table review, and two PDF paragraphs
remain oversized rather than being cut arbitrarily. Findings affect 15 specific
norms. Details and reproduction command:
`eval/runs/parent_structure_checked_2026-10-21/README.md`.
Prepared structural pilot: 16 cases, 299 whole evidence units, 228 bounded requests;
72 units bypass filtering. G005's 29 short article parts pack into two windows;
G079 article 9 remains a single full 4,522-character passage. New paid calls: zero.
Artifacts: `eval/runs/parent_jev_structural_packed_2026-10-21/README.md`.
Final checks: 18 new tests; full offline gate 2029 passed, the same two known
TestWiring failures, 3 xfailed, 5 deselected. Black, Ruff and docs checks pass.

## Full evidence v1 preparation

The agreed preparation repair is implemented offline, before another paid trial.
`src/indexing/parent_evidence.py` restores full stored norms, uses document titles
bound to source hashes, removes stale child legal addresses, and merges child
provenance when several hits lead to the same norm. Indexed evidence survives
unless its replacement has a matching preservation proof. Tables keep their
indexed row/column text. Unknown, stale, table and oversized evidence bypasses
selection explicitly. There is no character clipping or hidden packing loss.

`eval/parent_jev_evidence_probe.py` prepares one independent request per eligible
unit, with query and passage in `state` and only the classification task in question
instructions. This increases request count; measure latency as well as billed cost.
Its manifest pins input files, sidecar, catalog, model, policy and builder output;
replay rejects altered requests. Missing/error scores block selection for that case.
The context guard refuses an overflowing context instead of removing its tail.
There is no answer generation command in this new pilot yet.

Corpus audit: **12,977 indexed chunks, 19 documents, 2,533 stored parsed norms**.
All 19 source titles were recovered from matching source bytes. **229 chunks**
have no bound parent, **21 stored norms** exceed 12,000 characters, and **3,175
table-like chunks** retain their indexed text. Of 2,090 linked norms, 2,014 are
eligible for scoring under the conservative policy. These counts establish
preparation coverage, not legal completeness or Jev accuracy. At that stage,
structural splitting was still open; the largest is a 330,329-character parsed
item in `236.md`.

Prepared trial: **16 cases / 297 units / 223 requests**, including fixed8 and eight
additional cases not used in earlier Jev pilots. The latter are G001, G006, G008,
G009, G010, G013, G015 and G017, selected by sorted case ID from recorded retrieval,
without consulting answers or relevance labels. They are not an untouched golden
holdout. G079 article 9 now supplies all 4,522 characters, including part 2.

```bash
../regulatory-rag/.venv/bin/python -m eval.parent_jev_evidence_probe prepare
../regulatory-rag/.venv/bin/python -m eval.parent_jev_evidence_probe report
```

Run artifact: `eval/runs/parent_jev_evidence_v1_2026-10-21/README.md` (catalog,
corpus audit, immutable request manifest and report). **New paid calls: zero.**
The new baseline contains full norms and can be much larger than historical All
windows: a future paired comparison must use the same prepared evidence on both
arms. Savings against old All cannot be attributed to selection alone.

Validation: 13 new preparation/orchestration checks pass. Full offline gate:
2011 passed, the same 2 known telemetry TestWiring failures, 3 xfailed, 5 deselected.
The previous raw/expanded modes and saved paid requests remain unchanged.

Latest diagnosis (G079, 2026-10-21): the selector saw a 2525-character window of
article 9, not the available 4522-character full article; the window omits part 2.
The numeric heading replaced readable context, and batching put passages inside
question instructions while state held only the query. Controlled single-question
calls gave full article scores 0.38 in that old layout vs 0.56/0.59 with query and
passage in state. The window remains borderline. Diagnostic cost $0.002041872;
no main-prompt/runtime/threshold changes. **Input preparation needs testing before
adopting the post-hoc 0.25 threshold.**
Details: `eval/runs/parent_jev_G079_diagnosis_2026-10-21/README.md`.

Status: the first OpenRouter selection pilot completed after explicit user approval
of the eight-question/157-chunk payload and $0.02 limit. Eight replies, billed
**$0.00316113**. Selection retained 72/157 chunks and reduced prompt characters
37.11%, but lost useful article-9 context on G079. The child-only selector is not
accepted as a production default. Final answer quality and net price are unmeasured.
See `eval/runs/parent_jev_openrouter_probe_2026-10-21/README.md` and
`selection-audit.json` in the same directory. Production is unchanged.

Second pilot (after the user's approval to inspect expanded parents): implemented
as `--stage expanded`, completed 8/8 for **$0.005308842**. At 0.35 it retains
57/148 passages and reduces prompt characters 45.64%, but still drops G079's
article-9 rule (score 0.25). Offline replay at 0.25 retains that rule and reduces
characters 34.76% (85/148 passages). This threshold was examined after the known
failure and is not independently validated. Default/production settings unchanged.
Report: `eval/runs/parent_jev_expanded_probe_2026-10-21/README.md`.

## Expanded-parent variant

The user's latest agreed experiment changes the order to All parent expansion →
Jev selection → fresh generator context. Jev reads exactly the packed All text,
including parent windows up to 3000 characters and any preserved originals. A
separate general relevance prompt avoids the old instruction to keep a child
for later parent reading. Parent address/completeness metadata is visible. There
is no expansion after scoring: the retained text is an unchanged subset.

```bash
../regulatory-rag/.venv/bin/python -m eval.parent_jev_probe prepare --stage expanded
../regulatory-rag/.venv/bin/python -m eval.parent_jev_probe report --stage expanded --threshold 0.25
```

The expanded mode defaults to `eval/runs/parent_jev_expanded_probe_2026-10-21/`;
raw mode keeps its earlier output directory. The CLI threshold default remains
0.35. Each mode uses its own immutable manifest/policy and call ledger. The
eight expanded-mode calls are already saved: selecting again replays them.
The prior raw experiment remains reproducible. Raw labels are reported as null
for kept/dropped expanded passages rather than pretending parent IDs equal raw
chunk coverage. Targeted text controls are saved in the expanded audit JSON.

Expanded implementation checks: 18 Jev checks pass; full offline gate 1998 passed /
the same 2 known TestWiring failures / 3 xfailed / 5 deselected.

## Original child-first variant

For each question, score the original retrieved chunks before expanding parents.
Keep useful chunks, load parents only for them, deduplicate, then generate a fresh
answer. The selector produces probabilities; code produces the selected fragment IDs.
There is no first-stage draft or selector history in the answer prompt.

The first pilot uses the existing fixed8 frozen retrieval: eight development cases,
157 raw candidates, 14–24 per question. It is not a held-out quality measurement.
The frozen data and its v3 sidecar are local artifacts under
`eval/runs/parent_all_vs_react_fixed8_2026-10-21/`.

## Implementation

- `eval/jev_client.py`: fixed HTTPS endpoints, version checks, Pydantic validation,
  timeout, persistent journal, exclusive case IDs and serialized budget reservations.
- `eval/parent_jev_probe.py`: prepare, select, report and matched generation commands.
- `eval/prompts/parent_jev_relevance.txt`: general relevance question, including
  conditions, exceptions and incomplete provisions. No golden-specific examples.

One Jev request per query contains the query as shared state and one independent
Noul question per candidate. Each question carries only its own chunk and heading
in its structured instructions. No references, labels, previous answers or expanded
parents are sent to Jev. This uses documented support for structured instructions:
[Noul](https://docs.typesafe.ai/primitives/noul),
[structured questions](https://docs.typesafe.ai/primitives/advanced).

The default model is `typesafe/jev-1.14` through
`https://openrouter.ai/api/alpha/decisions`. The exact returned dated snapshot
(e.g. `typesafe/jev-1.14-20261014`) is checked against the requested version and
saved in the journal. Direct TypeSafe `jev-1.14.0` remains an optional backend;
the model prefix selects the fixed endpoint and required credential.
[OpenRouter Jev guide](https://openrouter.ai/docs/guides/community/jev).

Initial threshold **0.35 is provisional**;
retain probabilities at or above it. Scores are saved so alternative thresholds can
be compared offline. An empty selection is an explicit failure to generate, not an
automatic fallback that hides a selector failure.

Both arms use `replace_from_sidecar(mode="all", max_chars=3000)`, the same
sanitization, 30-passage cap and 60,000 approximate packing-token budget. Only the
input subset changes. Unknown parents preserve selected original chunks. This
deliberately uses the same parent windows as All instead of changing simultaneously
to the full-norm reader used by the earlier ReAct/Fresh experiments.

Matched generation creates a fresh All and Jev answer with the same v11 prompt and
generator settings. The order alternates by case. Each arm makes one answer call;
the extra All call is an experimental control, not part of the proposed product path.
OpenRouter can still route calls to different providers or cache states: inspect
the saved response metadata before attributing a cost difference to selection.

## Commands

Run from the feature worktree using `../regulatory-rag/.venv/bin/python`:

```bash
../regulatory-rag/.venv/bin/python -m eval.parent_jev_probe prepare
../regulatory-rag/.venv/bin/python -m eval.parent_jev_probe report --threshold 0.35
```

These two commands are offline. Live scoring uses the existing `OPENROUTER_API_KEY`
from the environment or project `.env`; never put its value in command arguments,
chat, fixtures or committed files. The prepared requests can be inspected in
`eval/runs/parent_jev_openrouter_probe_2026-10-21/manifest.json`.

```bash
../regulatory-rag/.venv/bin/python -m eval.parent_jev_probe select --paid --ceiling 0.02 --reserve 0.012
../regulatory-rag/.venv/bin/python -m eval.parent_jev_probe report --threshold 0.35
```

Review retained/dropped labelled candidates before spending on generation. For an
authorized matched answer pilot, use an explicitly chosen independent generation
budget, for example:

```bash
../regulatory-rag/.venv/bin/python -m eval.parent_jev_probe generate --paid --threshold 0.35 --ceiling 0.10 --reserve 0.02
```

`--cases G002 G005` limits a live batch. `--arms jev` omits the fresh All control.
The default is `--arms all jev`. Both generation arms together share their own
budget ledger; it is separate from the Jev scoring ledger. Neither command runs
judges, embeddings, searches, LangSmith uploads or shared telemetry.

The API client makes no implicit retries. A failed, pending, malformed or truncated
generation call retains its reservation; inspect the journal before making a new
experiment. Successful Jev replies replay without paying again. A changed request
cannot reuse an old case journal. Manifest hashes bind the frozen retrieval,
sidecar, snapshot identity and relevance policy; generator settings are frozen
on first answer generation.

## What to measure

The report preserves the denominator: eight requested cases, scored, missing,
failed, pending and empty selections are separate. Prompt-character comparisons
include only nonempty selections and use the same case intersection for All and
Jev. Characters and approximate pack tokens are not actual API token counts.

`labelled_raw_hits_before/kept/dropped` checks retention of existing retrieval
labels among the raw candidates. It does not measure final normative coverage:
one retained parent may recover text from a dropped sibling, while labelled
chunks alone may not cover every condition needed for an answer.

OpenRouter returns billed USD in `usage.cost`, stored as `provider_cost_usd` and
used by the budget guard. `rate_card_cost_usd` separately uses the published
**$0.042/M input tokens**, output free. Missing billed cost holds the full
reservation, even if token counts are available. The default $0.012 reservation
exceeds the published price of the 262,144-token window ($0.011010048).
The All and Jev answer journals likewise retain provider-reported generation
cost, token usage, provider metadata and latency. Compare billed selector cost
plus Jev-arm generation cost against matched All cost. Report missing costs
rather than turning them into zero. A reservation stop is not an upstream cap.
[OpenRouter pricing](https://openrouter.ai/typesafe/jev-1.14),
[TypeSafe language support](https://docs.typesafe.ai/models).

## Acceptance and current checks

- [x] Selection precedes expansion; unselected parents are not loaded.
- [x] Same expansion, deduplication and packing policy in both arms.
- [x] No golden references/labels/answers in selector requests.
- [x] Strict probabilities, response IDs, pinned returned model and input checks.
- [x] Journaling, replay, reservation before send, no automatic paid retries.
- [x] Empty/failed/missing cases remain visible; generation preflights the batch.
- [x] Offline HTTP/schema, context-isolation and end-to-end orchestration checks.
- [x] Run Jev on the frozen Russian questions and inspect dropped useful chunks:
  confirmed G079 parent-access omission; 11/11 retained raw labels did not catch it.
- [ ] Compare matched answers for correctness, conditions and citation completeness.
- [ ] Compare combined selector/generation cost and latency with All.
- [ ] Consider production integration only if the quality/cost result supports it.

The provider documents English as its strongest language; suitability for these
Russian regulations remains an empirical question.

Offline validation after OpenRouter adaptation (2026-10-21): 15 new checks pass.
Full gate outside the sandbox: 1995 passed, 3 xfailed, 5 deselected,
2 pre-existing telemetry `TestWiring` failures
(`test_default_writer_appends_to_the_configured_journal`,
`test_jsonl_stays_the_default_writer`). Black, Ruff, `check_docs --ci` and
`git diff --check` pass. Targeted parent checks: 93 passed / 1 skipped.
The first live launch was rejected before process creation; after explicit user
approval, eight selection requests completed. There were no generation/judge calls.
