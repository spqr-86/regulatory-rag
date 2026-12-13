"""Free triage of a skip-judge run: deterministic scores + suspicious cases."""
import csv, json, sys
from collections import Counter
run = sys.argv[1]
rows = [json.loads(l) for l in open(f"{run}/results.jsonl")]
ref = {r["case_id"]: r for r in csv.DictReader(open("tests/dataset.csv"))} if True else {}
agg = Counter(); flags = []
for r in rows:
    o, s = r["outputs"] or {}, r["scores"]
    for k, v in s.items():
        if v.get("applicable") and v.get("score") is not None:
            agg[f"{k}.n"] += 1; agg[f"{k}.pass"] += int(v["score"] == 1)
    f = []
    if r.get("error") or o.get("technical_failure") or o.get("generation_failed"): f.append("FAIL")
    if o.get("route_decision") != "generate" and s.get("oos_handled", {}).get("applicable") is False: f.append(f"abstain:{o.get('route_reason')}")
    for k in ("retrieval_hit", "doc_cited", "oos_handled", "forbidden"):
        v = s.get(k, {})
        if v.get("applicable") and v.get("score") == 0: f.append(f"{k}=0({v.get('comment')})")
    if o.get("parent_slots_lost") or o.get("parent_unavailable"): f.append(f"parent_lost={o.get('parent_slots_lost')}")
    if f: flags.append((r["case_id"], f))
cost = sum((r["outputs"] or {}).get("provider_cost_usd") or 0 for r in rows)
el = sorted((r["outputs"] or {}).get("elapsed_sec") or 0 for r in rows)
print("cases", len(rows), "provider_cost_usd", round(cost, 3), "elapsed median/max", round(el[len(el)//2]), round(el[-1]))
for k in sorted({k.rsplit('.',1)[0] for k in agg}): print(f"  {k}: {agg[k+'.pass']}/{agg[k+'.n']}")
print("flags", len(flags))
for c, f in flags: print(" ", c, f)
