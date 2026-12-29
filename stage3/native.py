"""Native-thinking comparison on six preselected hard problems."""
from stage3.client import Client,ask
from stage3.data import DATA,ROOT
from panu.benchmark import read_json


def run(root=ROOT,offline=False):
    public=read_json(DATA/"public.json")
    ids=read_json(DATA/"native.json")
    model=Client(root/"native.jsonl",offline=offline)
    rows=[]
    for uid in ids:
        for cap in (1024,3072):
            rows.append(model.draw(uid,f"native{cap}",ask(public[uid],True),cap,native=True))
        if not offline:
            print(uid,[(r["generated"],r["finish"]) for r in rows[-2:]],flush=True)
    if model.used != set(model.rows):
        raise ValueError("Orphan native draw")
    return rows


if __name__=="__main__":
    run()
