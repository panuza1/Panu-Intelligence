"""Expose tool use, available arithmetic and truncation behind the contest result."""
from collections import Counter,defaultdict
from panu.benchmark import atomic_json,read_json
from panu.tasks import read_jsonl
from stage3.data import ROOT
from stage3.analyze import section


def run():
    by_id=defaultdict(dict)
    for row in read_jsonl(ROOT/"analysis-rows.jsonl"):
        if row["method"] in ("direct","interactive","unavailable") and not row["group"].startswith(("gsm","fresh")):
            by_id[row["uid"]][row["method"]]=row
    used,clean=[],[]
    statuses=Counter()
    errors=Counter()
    for methods in by_id.values():
        source=methods["interactive"]["tools"]
        if source:
            used.extend(methods.values())
            statuses["tool_items"]+=1
        successful=[x for x in source if not x["result"].startswith("error:")]
        statuses["successful_calls"]+=len(successful)
        if successful:
            clean.extend(methods.values())
            statuses["successful_tool_items"]+=1
        for x in source:
            if x["result"].startswith("error:"):
                errors[x["result"]]+=1
    result=dict(n=len(by_id),counts=dict(statuses),errors=dict(errors))
    for name,group in (("asked_for_tool",used),("any_successful_tool",clean)):
        if group:
            result[name]=section(group,[("interactive","unavailable"),("interactive","direct")])
    path=ROOT/"contest-diagnostics.json"
    if path.exists():
        if read_json(path)!=result:
            raise ValueError("Changed contest diagnostics")
    else:
        atomic_json(path,result)
    print(result["counts"],result["errors"])


if __name__=="__main__":
    run()
