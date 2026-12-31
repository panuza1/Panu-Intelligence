"""NL4Opt diagnostic. Evaluate signed numeric limits extracted from text, ignoring variable identity."""
from collections import Counter
import json
import re

from scripts.verify_stage6_audit import mcnemar_exact
from stage3.data import norm
from stage7.bounds import extract, number, NUMBER
from stage7.external import source


def docs(split):
    for i, line in enumerate(source(split+".jsonl").splitlines()):
        record, = json.loads(line).values()
        yield f"{split}-{i:04}", record


def questions(split):
    excluded = {norm(d["document"]) for _,d in docs("dev")} if split == "test" else set()
    out = {}
    for uid, record in docs(split):
        q = record["document"]
        if norm(q) not in excluded:
            out[uid] = q
            excluded.add(norm(q))
    return out


def gold(record):
    ops = {"LESS_OR_EQUAL": "<=", "GREATER_OR_EQUAL": ">=", "EQUAL": "="}
    pairs = []
    for c in record["const_declarations"]:
        value = str(c.get("limit", "")).strip()
        if re.fullmatch(NUMBER, value):
            pairs.append((ops.get(c["operator"], "other"), number(value)))
    return Counter(pairs)


def score(split, proposed):
    # Predictions for the entire split must be materialized before joining any labels.
    ids = list(questions(split))
    if any(list(a) != ids for a in proposed.values()):
        raise ValueError("Incomplete prediction set or order drift")
    records = dict(docs(split))
    keys = {u: gold(records[u]) for u in ids}
    total = sum(sum(c.values()) for c in keys.values())
    rows = {u: {"gold": sum(keys[u].values())} for u in ids}
    metrics = {}
    for arm, preds in proposed.items():
        hits = count = exact = 0
        for u, preds_u in preds.items():
            tp = sum((preds_u & keys[u]).values())
            n = sum(preds_u.values())
            same = preds_u == keys[u]
            rows[u][arm] = dict(tp=tp, predicted=n, exact=same)
            exact += same
            hits += tp
            count += n
        metrics[arm] = dict(tp=hits, predicted=count, precision=hits/max(count,1),
                            recall=hits/total, f1=2*hits/(count+total), exact=exact)
    first, *others = proposed
    for arm in others:
        diff = [int(r[arm]["exact"]) - int(r[first]["exact"]) for r in rows.values()]
        w, l = diff.count(1), diff.count(-1)
        metrics[arm].update(wins=w, losses=l, p=mcnemar_exact(w,l))
    return dict(n=len(ids), excluded=len(records)-len(ids), numeric_limits=total,
                no_numeric=sum(not k for k in keys.values()), metrics=metrics, rows=rows)


def experiment(split):
    public = questions(split)
    predictions = {arm: {uid: extract(q,arm) for uid,q in public.items()}
                   for arm in ("literal","explicit","context")}
    return score(split, predictions)
