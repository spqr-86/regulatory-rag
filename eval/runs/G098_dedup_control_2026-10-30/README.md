# G098 exact-duplicate removal control — completed

Status: completed after explicit post-denial approval (Petr: «Разрешаю»).
Three calls, no retries, all new charges known. Do not rerun this experiment.

| Call | Finish | Seconds | Visible chars | Reasoning tokens | Provider USD |
|---|---|---:|---:|---:|---:|
| 1 | stop | 25.75 | 3204 | 3174 | 0.009356100 |
| 2 | stop | 10.97 | 3454 | 623 | 0.002086656 |
| 3 | length | 80.93 | 0 | 16000 | 0.019325856 |

Total new provider cost **$0.030768612**, below $0.15. Including prior known cost
and the still-held $0.05 reservation from the earlier 503, accounted exposure is
$0.117390104 within the previously approved $0.30 ceiling. This does not resolve
the price of that historical 503 request.

The third raw response contains repetitive reasoning: 182 paragraphs longer
than 80 characters, 59 unique, one paragraph occurs 11 times. Thus removing the
four exact duplicate input blocks is **insufficient to prevent this failure**.
It does not establish whether deduplication changes failure frequency. The
historical control is not simultaneous and the sample is small. Correctness of
the two visible answers has not been evaluated.

`validation.json` independently verifies three actual wire requests against the
new manifest/prompt hash, raw response hashes, provider labels and billed-cost
journals. All three use identical input and generation settings. No retrieval,
embedding or judge calls occurred; this is a frozen-input ablation, not a full
new pipeline run. The pipeline deduplication correction remains independently
verified by its regression tests and offline replay.

Three Fireworks calls through OpenRouter, unchanged model/low/T0/cap16000,
stream=false, timeout120, retries0, local raw capture and exclusive paid marker.
New accounting ceiling $0.15, reserve $0.05 per call. Prior known cost plus held
unknown-cost reservation plus this ceiling is $0.236621492, below $0.30.

Payload derives from the previously approved frozen G098 request: delete only
blocks27–30 (exact duplicates of24–25), update the displayed count30→26. All
other prompt bytes and nonmessage parameters match. No new unique context or
instructions. `authorization-scope.json` verifies this derivation. This is an
isolated frozen-input ablation, not a new full pipeline run. Historical control
is not simultaneous, and three calls cannot establish general reliability.

Original prompt SHA256: 914bced71625ca447479c6dd56324ab3472eb216e808f86c61e065b654d11459.
Reduced prompt SHA256: bc2ce6dc9671163ffd3ac63383ebf2d197c9886d95a93b6fc777c76cc349f4c1.

Offline MockTransport replay passed: three exact requests, all unique blocks
retained, controls unchanged, raw capture and refusal of a duplicate paid run.
Black/Ruff passed before execution. Live journals and summary now hold the
execution state; pending calls must not be treated as free or repeated.

Execution was initially rejected twice by automatic approval review. After the first
rejection, an exact payload-subset/unchanged-recipient/within-budget proof was
provided. Explicit user approval after denial subsequently authorized the
reduced payload, OpenRouter/Fireworks destination and $0.15 ceiling. The same
execution route was approved; no bypass was used.

Execution command (already started, exclusive marker prevents replay):

```sh
PYTHONPATH=. ../regulatory-rag/.venv/bin/python eval/runs/G098_dedup_control_2026-10-30/probe.py --paid
```
