# Experiments

Decision memos, one per question the project asked of its own system. Each follows the same
shape: Question → Setup → Results → Interpretation → Decision → Threats to validity → Next
action. Negative results are kept as first-class outcomes.

| Memo | Question | Outcome |
|---|---|---|
| [retrieval-backbones](./retrieval-backbones.md) | vector vs BM25 vs hybrid | keep hybrid; bm25 disqualified; vector a Pareto alternative |
| [rrf-k-negative-result](./rrf-k-negative-result.md) | is `RRF_K` worth tuning? | no — Hit Rate flat across {5…200} |
| [triage-threshold-calibration-negative-result](./triage-threshold-calibration-negative-result.md) | can other hard gates cut unsafe answers? | no — 81 profiles, defaults kept |
| [triage-gap-terminal-contract](./triage-gap-terminal-contract.md) | escalate with a named gap and a single route contract | shipped; escalations cut, no hit lost |
| [department-qa-object-profile](./department-qa-object-profile.md) | how do unit facts reach the prompt, and why did `q1` survive every prompt fix? | `v2` default; `q1` is a model error |
| [cheap-model-selection](./cheap-model-selection.md) | which cheap model holds the threshold traps? | DeepSeek V4.1 Flash at 1/8 the cost of GPT-5 mini |
| [showcase-default-golden-set](./showcase-default-golden-set.md) | does the showcase default hold on the golden set, what does it really cost? | 7.91 in-scope; real cost ~70% above baseline; p50 24 s |
| [golden-set-effort-low](./golden-set-effort-low.md) | does the reasoning-effort fix hold on the full golden set? | p50 9.5 s, $0.0021/query, targets met; relevance 0.853 |
| [generate-answer-v10-probe](./generate-answer-v10-probe.md) | do v9/v10 fix the 7 refusal failures; which are prompt and which retrieval? | 4/7 on v10; G079, G080 open (retrieval via query expansion) |
| [2026-12-12-1otruda-eval](./2026-12-12-1otruda-eval.md) | does the 26-act K2-v2 + v13/qe4 stack generalize to fresh frozen practitioner Q&A? | **44/48 (91.7%) PASS** on frozen held-out (1 FAIL), 0/7 hallucinations on out-of-corpus |

Context, dataset cards and global threats to validity: [../README.md](../README.md),
[../datasets.md](../datasets.md). Canonical current values:
[FACTS](../../reference/FACTS.md).