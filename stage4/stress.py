"""Real long-input test with exact externally computed optimal fees."""
from stage3.client import Client,ask
from stage4.data import DATA,ROOT
from panu.benchmark import read_json

if __name__=="__main__":
    data=read_json(DATA/"public.json")
    ids=read_json(DATA/"splits.json")["stress"]
    client=Client(ROOT/"stress.jsonl",context=8192)
    for uid in ids:
        rec=client.draw(uid,"long-scheduling",ask(data[uid]),512)
        print(uid,rec["prompt"],rec["generated"],rec["finish"],flush=True)
