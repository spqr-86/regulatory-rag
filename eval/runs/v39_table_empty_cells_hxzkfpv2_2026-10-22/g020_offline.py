"""G020 через make_target без LangSmith: ответ и есть ли метка пустой ячейки в контексте."""
import json, sys
from eval.ls.target import make_target

q = "С какой периодичностью водители автомобилей проходят обязательный периодический медицинский осмотр?"
out = make_target(run_id="v39-g020-offline")({"question": q})
ctx = json.dumps(out.get("context", ""), ensure_ascii=False)
print("CONTEXT_HAS_18.2:", "18.2" in ctx, "EMPTY_MARK:", "значение не указано" in ctx)
print("ANSWER:\n" + out.get("answer", ""))
json.dump(out, open(sys.argv[1], "w"), ensure_ascii=False, indent=1, default=str)
