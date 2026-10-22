# G098: three identical raw OpenRouter responses — 2026-10-22

Petr approved repeating the saved G098 request and suggested OpenRouter as a possible cause. Exactly three fresh calls ran; all actual HTTP request bodies match each other and the previous low request after the SDK merges extra_body. Model deepseek/deepseek-v4.1-flash, Fireworks pinned/no fallback, reasoning low, T=0, cap16000, stream=false, timeout120, retries0. No change to reasoning exclusion (absent in original request). Source prompt SHA256914bced71625ca447479c6dd56324ab3472eb216e808f86c61e065b654d11459. No retrieval, embeddings, judge or LangSmith calls.

| Repeat | Finish | Reasoning tokens | Visible answer chars | Seconds | Provider USD |
|---|---|---:|---:|---:|---:|
| 1 | stop | 3967 | 2090 | 17.86 | 0.0064558368 |
| 2 | stop | 3068 | 3837 | 15.93 | 0.0035488908 |
| 3 | length | 16000 | 0 | 44.94 | 0.0135306108 |

## Findings

- Failure reproduced in the raw HTTP response before LangChain: repeat3 has content=null, finish_reason=length, completion=reasoning=16000. It also contains64932characters of reasoning and a reasoning.text detail. The response contains repeated analysis of the same scope question. Splitting reasoning on blank lines and selecting paragraphs longer than80characters yields241paragraphs,68unique; some exact paragraphs occur14times. The two completed responses have52/54such paragraphs, all unique. This is direct evidence of repetitive reasoning in the delivered response, not merely an inference from usage counters.
- Both successful calls contain a visible answer. Parsing each same raw response through the existing LangChain parser retains its visible content exactly, including the empty response. No visible answer was lost in our parser in these three calls.
- All three raw responses include reasoning fields, while the current LangChain path drops them. Previous journal omissions limited diagnosis; they do not account for null content in the failed raw reply.
- This experiment localizes the observed empty answer upstream of local answer parsing. It does not distinguish model behavior, Fireworks inference/formatting, or OpenRouter processing. No direct Fireworks/DeepSeek call or alternate provider was compared. Do not declare OpenRouter innocent or guilty on these data.
- Successful completion is not correctness. The answers were not judged, and this run does not re-adjudicate the legal reference.

## Cost, controls and validation

Total billed provider cost **$0.0235353384**, all known, below$0.12accounting ceiling. Per-call preflight reserve$0.04; timeout/error/unknown would stop rather than retry. Exclusive paid-started marker forbids repeating a paid run; do not remove it to rerun. Cache input differs2754/15124/15124tokens; this is not a matched-cache latency experiment. Three trials cannot estimate general failure probability.

Raw HTTP bytes are preserved in repeat-N.raw.json before SDK parse and Pydantic validation. repeat-N.request.json contains actual JSON body, with no authorization headers. The small HTTP metadata files retain only status and allowlisted diagnostic headers. result files compare raw content with parsing of the SAME response, without another API call. analysis-summary.json verifies all actual bodies identical and all parsed visible contents matched.

Before paid execution, an offline MockTransport check reconstructed a response envelope from a previously recorded real length completion (not represented as a captured raw fixture). It verified byte preservation, actual request-body equality, three-call bound, same-response parser comparison and refusal of a duplicate paid run; no network calls. Black/Ruff passed. The first live invocation stopped before API due to missing PYTHONPATH, then was invoked with PYTHONPATH=.; no unknown or duplicate paid call occurred.

Reproduction: `PYTHONPATH=. ../regulatory-rag/.venv/bin/python eval/runs/G098_raw_repeats_2026-10-22/probe.py` prepares/verifies without calls. Existing paid marker blocks --paid. Code/manifest/output remain local. No runtime activation/commit/push.

A next discriminating comparison would use the same prompt/model/parameters on another serving path, ideally the same Fireworks model directly versus via OpenRouter. Different providers may differ in weights/quantization/inference settings, so switching provider alone cannot isolate OpenRouter. No such calls have been made or implicitly scheduled.
