# G098 temperature 0 vs 0.2 — completed

All six calls completed with `stop` and visible answers. All new charges known;
total **$0.045746580**, below the $0.30 accounting ceiling. No further calls.

| Temperature | Answers | Empty length | Reasoning tokens | Median seconds |
|---|---:|---:|---|---:|
| 0 | 3/3 | 0 | 4994, 5995, 5637 | 32.29 |
| 0.2 | 3/3 | 0 | 3944, 4387, 5104 | 30.26 |

This probe did not reproduce the failure and establishes no reliability advantage
for temperature0.2. It does not rule out a temperature effect in a larger sample.
Latency/cost differences are not isolated effects: cache and serving state differ.
The semantic correctness of the six answers has not been evaluated.

`validation.json` checks each actual HTTP request against the prepared manifest,
the unchanged prompt hash, provider labels, exact raw-response hashes, and known
billed costs across raw/result/journal files. Temperature is the only request-body
difference; all six used Fireworks with the same low/16000/nonstream/retry0 controls.

Explicit user request: «Ок попробуем» following the proposed temperature control.
Six new calls through OpenRouter to Fireworks, order 0/.2/.2/0/0/.2; three per
temperature. Same immutable 26-block deduplicated G098 prompt, low reasoning,
T varied only, cap16000, stream=false, timeout120, client retries0, no fallback.
New accounting ceiling $0.30, reserve $0.05 per call. Provider price caps
$0.30/M input and $1.20/M output. Unknown cost/error stops further calls.

`manifest.json` saves the exact six prepared bodies; only temperature differs.
Offline replay through MockTransport verified all six actual request bodies,
capture of raw responses and refusal of a second paid run. Black/Ruff passed.
Paid marker exists; do not rerun the command or delete the marker.

This is a small-sample parameter probe, not a full fresh pipeline run or quality
evaluation. Cache and server state are not controlled. Metadata preflight showed
Fireworks status -2, uptime_last_5m80; retain this confound. The shared metadata
helper prints a legacy Fireworks/Together label, but this run's provider map and
all six requests select Fireworks only.

```sh
PYTHONPATH=. ../regulatory-rag/.venv/bin/python eval/runs/G098_temperature_control_2026-10-31/probe.py --paid
```

Execution completed; the exclusive marker forbids replay. No retrieval,
embeddings, judges or production changes.
