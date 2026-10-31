# G098 temperature 0 vs 0.2 — twenty-call run completed

All20calls completed; all charges known. Total **$0.157095120**, below $1.00.
No additional calls or judges were made. Exact requests, prompt/raw hashes and
provider cost journals are checked in `validation.json`.

| Temperature | Visible answers | Empty length | Manual match | Manual partial | Manual contradicts | Median seconds |
|---|---:|---:|---:|---:|---:|---:|
| 0 | 9/10 | 1 | 4 | 5 | 0 | 34.50 |
| 0.2 | 10/10 | 0 | 6 | 3 | 1 | 31.72 |

Call20(T0) used16000reasoning tokens, returned null content/length in66.55s,
and repeated one long paragraph35times. T0.2 had no empty-length failures in
these10calls. A difference of one observed failure is insufficient to establish
a reliability advantage or the underlying provider/model mechanism.

Manual labels are one assistant's interpretation of the frozen reference, not
calibrated accuracy or a fresh legal audit. Full visible answers were read in
anonymized order; all20ratings were finalized before mapping temperatures.
`manual-review.json` contains per-answer notes; `review-map.json` maps review IDs
to call numbers. Partial answers either leave the overall20/220-versus23 issue
unresolved or are overconfident compared with the reference. The contradictory
T0.2 answer(call7) turns independent categories into a joint condition. Therefore
completion is not evidence of correctness, and this does not justify a global
default or prompt change.

All detected fragment numbers refer to supplied blocks1–26. This check does not
validate support, precise clause attribution or legal validity. Cache and server
state remain confounders; latency/cost differences are descriptive only.

User approved the proposed ten calls per temperature, twenty total, new accounting
ceiling $1.00. Same frozen26-block prompt bc2ce6dc… and OpenRouter→Fireworks,
low reasoning/cap16000/nonstream/retries0. Temperature schedule is ABBA repeated
five times (A0, B0.2). Each call reserves $0.05; an error or unknown charge stops
further calls. Existing run markers and the earlier unresolved503 are untouched.

Offline MockTransport checks verified20exact requests, unchanged non-temperature
fields, raw capture and duplicate-start refusal. Black/Ruff passed. The exclusive
paid marker is now present; do not repeat the command.

`review-plan.json` freezes a manual review rubric against the saved G098 reference
before reading new answers. Review is by one assistant, not calibrated accuracy
or a new legal audit. No paid judges. Completed answers will be anonymized and
shuffled before review, with temperature labels mapped afterward.

Cache and serving state are uncontrolled. Preflight Fireworks status=-2,
uptime_last_5m=100; preserve this confound. A single-question small sample can
describe observed failures, not identify an internal provider mechanism or
justify a global quality/default change.

```sh
PYTHONPATH=. ../regulatory-rag/.venv/bin/python eval/runs/G098_temperature20_2026-10-31/probe.py --paid
```

Completed; do not replay the paid marker. No new retrieval, embeddings,
production activation or deployment. Further identical G098 repetitions are
not automatically authorized; the useful next step is a distinct diagnostic or
quality check on unseen cases, not treating0.2as a demonstrated cure.
