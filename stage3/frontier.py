"""Independently score the explicit final answers in MathArena's released GPT-5.2 traces."""
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime,timezone
from html import unescape
from pathlib import Path
import re
from urllib.parse import urlencode
from urllib.request import urlopen

from panu.benchmark import atomic_json,read_json
from panu.tasks import digest
from stage3.data import DATA,ROOT
from stage2.sandbox import canonical_math_answer

MODEL="GPT-5.2 (high)"
BASE="https://matharena.ai/trace"


def read(uid,keys):
    rank=int(uid.split("-")[-1])
    params=dict(comp="aime--aime_2025",model=MODEL,problem_index=rank-1,run=1,problem_name=rank,model_name=MODEL)
    url=BASE+"?"+urlencode(params)
    path=Path("data/public/stage3-traces")/f"{uid}.html"
    path.parent.mkdir(exist_ok=True,parents=True)
    if not path.exists():
        with urlopen(url,timeout=40) as response:
            path.write_bytes(response.read())
    raw=path.read_text(encoding="utf-8")
    # The popup delivers all four tabs. Inspect only the final assistant message per tab.
    tabs=re.split(r'<div id="tab-\d+" class="tabcontent"',raw)[1:]
    if len(tabs)!=4:
        raise ValueError(f"Expected four runs for {uid}")
    answers=[]
    for tab in tabs:
        assistant,=re.findall(r'<div class="trace-last-message">.*?<div class="box-text marked-text">(.*?)</div>',tab,re.S)
        boxed=re.findall(r"\\boxed\{((?:[^{}]|\{[^{}]*\})+)\}",unescape(assistant))
        parsed=canonical_math_answer(boxed[-1]) if boxed else ""
        display,=re.findall(r'trace-section-title">Parsed Answer</div>\s*<div class="box-text marked-text">(.*?)</div>',tab,re.S)
        printed=canonical_math_answer(unescape(display))
        answers.append(dict(answer=parsed,publisher_answer=printed,correct=parsed==keys[uid]["answer"],
                            parsed=bool(parsed)))
    return dict(uid=uid,source=url,html_sha256=digest(path),runs=answers)


def run():
    keys=read_json(DATA/"key.json")
    ids=[q for q in read_json(DATA/"contest.json") if keys[q]["group"]=="aime"]
    with ThreadPoolExecutor(max_workers=3) as pool:
        records=list(pool.map(lambda uid:read(uid,keys),ids))
    flat=[r for item in records for r in item["runs"]]
    result=dict(model=MODEL,source=BASE,verified_utc=datetime.now(timezone.utc).isoformat(),
                n_problems=len(ids),n_draws=len(flat),numeric_answers=sum(x["parsed"] for x in flat),
                correct=sum(x["correct"] for x in flat),
                matches_publisher=sum(x["answer"]==x["publisher_answer"] for x in flat),
                records=records)
    path=ROOT/"aime25-rescore.json"
    if path.exists():
        existing=read_json(path)
        result["verified_utc"]=existing["verified_utc"]
        if result!=existing:
            raise ValueError("Archived frontier traces or scoring changed")
    else:
        atomic_json(path,result)
    print({k:v for k,v in result.items() if k!="records"})


if __name__=="__main__":
    run()
