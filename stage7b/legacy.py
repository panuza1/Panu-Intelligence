"""Replay Stage 5D with the exact historical error strings only when the import paths differ."""
from unittest.mock import patch

from panu.tasks import read_jsonl
from stage5 import bt_cas


def replay():
    scored = read_jsonl(bt_cas.ROOT/"contest-scored.jsonl")
    archived = {(r["uid"],r["method"]):r for r in scored}
    methods = {"parc_pot2048": "pot2048", "parc_btcas_1":"bt_cas_1pass", "parc_btcas_2":"bt_cas_repair"}
    evaluate = bt_cas._eval_cas_draw
    path_differences = []

    def compare(draw, question):
        result = evaluate(draw, question)
        uid, tag = draw["uid"], draw["tag"]
        old = archived[uid,methods[tag]]
        err, original = result["error"], old["error"]
        if err != original:
            if not (err.startswith("ImportError: cannot import name ") and " (" in err and " (" in original
                    and err.split(" (",1)[0] == original.split(" (",1)[0]):
                raise ValueError(f"Unexplained drift in {uid} {tag}")
            path_differences.append([uid,tag])
            # Only the original request can match the archived SHA-256 ID. Never modify the ledger.
            result["error"] = original
        return result

    with patch.object(bt_cas, "_eval_cas_draw", compare):
        pot = bt_cas.run_pot_nt("contest",offline=True)
        bt = bt_cas.run_bt_cas("contest",offline=True)
    actual = {(uid,arm): r for table in (pot,bt) for uid, arms in table.items() for arm,r in arms.items()}
    if set(actual) != set(archived):
        raise ValueError("Missing or extra arm")
    for key,r in actual.items():
        old = archived[key]
        if any(r[k] != old[k] for k in ("answer", "route", "error", "repaired", "hack")):
            raise ValueError(f"Decision drift: {key}")
        if len(r["draws"]) != old["calls"] or sum(d["generated"] for d in r["draws"]) != old["generated"]:
            raise ValueError(f"Accounting drift: {key}")
    return dict(decisions=len(actual), requests=sum(len(read_jsonl(bt_cas.ROOT/name)) for name in
                ("contest-pot-nt.jsonl","contest-bt-cas.jsonl")), path_differences=path_differences)


if __name__ == "__main__":
    print(replay())
