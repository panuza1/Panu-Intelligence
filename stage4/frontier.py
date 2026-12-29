"""Score four officially released GPT-5.2 draws per newly selected AIME item."""
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime,timezone

from panu.benchmark import atomic_json,read_json
from stage3.frontier import MODEL,read
from stage4.data import DATA,ROOT

if __name__=="__main__":
    key=read_json(DATA/"key.json")
    ids=[uid for uid in read_json(DATA/"splits.json")["test"] if key[uid]["group"]=="aime"]
    with ThreadPoolExecutor(max_workers=3) as pool:
        results=list(pool.map(lambda uid:read(uid,key),ids))
    records=[r for item in results for r in item["runs"]]
    out=dict(model=MODEL,verified_utc=datetime.now(timezone.utc).isoformat(),items=len(ids),
             draws=len(records),correct=sum(r["correct"] for r in records),
             matched=sum(r["answer"]==r["publisher_answer"] for r in records),results=results)
    path=ROOT/"aime-rescore.json"
    if path.exists():
        expected=read_json(path)
        out["verified_utc"]=expected["verified_utc"]
        if out!=expected:
            raise ValueError("Released traces changed")
    else:
        atomic_json(path,out)
    print({k:v for k,v in out.items() if k!="results"})
