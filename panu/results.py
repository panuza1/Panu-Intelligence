"""CPU ablations and paired, puzzle-clustered statistics on frozen Game of 24 runs."""
import argparse
from collections import defaultdict
from pathlib import Path
import random
import statistics

from .benchmark import atomic_json, read_json, records_summary
from .game24 import audit, DATA, IO, TOT
from .repair import learn_order, search
from .study import DEFAULT_OUT, SEEDS, METHODS, protocol
from .tasks import correct, load, read_jsonl, write_jsonl

CAPS = (1, 3, 15)
MODES = ("fixed", "random_order", "coverage", "hybrid")


def paired(a, b):
    """Cells are keyed by (task id, seed). Resample one entire puzzle at a time."""
    if not a or a.keys() != b.keys():
        raise ValueError("Expected the same nonempty puzzle and seed keys")
    by_id, by_seed = defaultdict(dict), defaultdict(list)
    for key in sorted(a):
        pid, seed = key
        d = a[key] - b[key]
        by_id[pid][seed] = d
        by_seed[seed].append(d)
    if any(len(ds) != len(by_seed) for ds in by_id.values()):
        raise ValueError("Missing seeds")
    deltas = [statistics.mean(ds.values()) for ds in by_id.values()]
    rng = random.Random(813)
    n = len(deltas)
    draws = sorted(sum(rng.choices(deltas, k=n))/n for _ in range(10000))
    return dict(puzzles=n, paired_seed_rows=len(a), delta=statistics.mean(deltas),
                bootstrap95=[draws[250], draws[9749]],
                positive_puzzles=sum(d>0 for d in deltas), negative_puzzles=sum(d<0 for d in deltas),
                by_seed={seed:dict(delta=statistics.mean(ds), wins=sum(d>0 for d in ds),
                                   losses=sum(d<0 for d in ds)) for seed,ds in by_seed.items()})


def baseline_rows(root, seeds):
    rows = []
    for seed in seeds:
        path = root/"test"/str(seed)
        for directory in ("default", "random", "model"):
            for r in read_jsonl(path/directory/"rows.jsonl"):
                method = r["method"] if directory == "default" else "selected_"+directory
                rows.append({**r, "method":method, "seed":seed})
    return rows


def controls(items, rows, order):
    indexed = {i.problem.id:i for i in items}
    for r in rows:
        if r["method"] != "direct":
            continue
        item = indexed[r["id"]]
        for mode in MODES:
            for cap in CAPS:
                is_hybrid = mode == "hybrid"
                result = search(item.problem, order if mode in ("coverage","hybrid") else list(range(15)), cap,
                                r["answer"] if is_hybrid else None,
                                r["seed"] if mode == "random_order" else None)
                yield dict(id=r["id"], seed=r["seed"], method=f"{mode}_{cap}", family="countdown", difficulty=3,
                           correct=correct(item, result["answer"]), **result,
                           seconds=result["cpu_wall_s"] + (r["seconds"] if is_hybrid else 0),
                           calls=r["calls"] if is_hybrid else 0,
                           prompt_tokens=r["prompt_tokens"] if is_hybrid else 0,
                           completion_tokens=r["completion_tokens"] if is_hybrid else 0)


def external(path, ids, seeds):
    logs = read_json(path)
    data = {}
    for tag, name in ((IO, "gpt4_io"),(TOT, "gpt4_tot")):
        records = logs[tag]["rows"]
        if len(records)!=len(ids) or {r["id"] for r in records} != ids:
            raise ValueError("Mismatched GPT-4 items")
        data[name] = {(r["id"],seed):(r["rechecked"]/logs[tag]["width"] if tag == IO else int(r["any_pass"]))
                      for r in records for seed in seeds}
    return data


def analyze(root):
    plan = read_json(root/"freeze.json")["protocol"]
    if plan != protocol(root):
        raise ValueError("Frozen inputs changed")
    order = learn_order([i.problem for i in load(DATA/"dev.jsonl")])["order"]
    if order != plan["tree_order"]:
        raise ValueError("Dev order could not be reproduced")
    items = load(DATA/"test.jsonl")
    by_id = {i.problem.id:i for i in items}
    rows = baseline_rows(root, SEEDS)
    audit(root/"gpt4.json")
    test_rows = list(controls(items, rows, order))
    path = root/"controls.jsonl"
    if path.exists():
        old = read_jsonl(path)
        def stable(r):
            return {k:v for k,v in r.items() if k not in ("seconds","cpu_wall_s")}
        if list(map(stable,old)) != list(map(stable,test_rows)):
            raise ValueError("Saved CPU solutions fail replay")
        test_rows = old
    else:
        write_jsonl(path, test_rows)
    rows += test_rows
    groups = defaultdict(list)
    for r in rows:
        if r["correct"] != correct(by_id[r["id"]], r["answer"]):
            raise ValueError("Inconsistent answer")
        groups[r["method"]].append(r)
    expected = {*METHODS,"selected_model","selected_random",*(f"{m}_{c}" for m in MODES for c in CAPS)}
    if set(groups) != expected:
        raise ValueError("Missing methods")
    summary = {k:v["overall"] for k,v in records_summary(rows).items()}
    cells = {}
    for m, rs in groups.items():
        entries = {(r["id"], r["seed"]):int(r["correct"]) for r in rs}
        if len(rs)!=len(entries) or entries.keys()!={(i,seed) for i in by_id for seed in SEEDS}:
            raise ValueError("Missing or duplicate rows")
        cells[m] = entries
        summary[m]["per_seed"] = {s:sum(v for (_,seed),v in entries.items() if s==seed) for s in SEEDS}
        if "nodes" in rs[0]:
            summary[m].update(mean_nodes=statistics.mean(x["nodes"] for x in rs),
                              mean_groups=statistics.mean(len(x["groupings"]) for x in rs),
                              mean_cpu_wall_s=statistics.mean(x["cpu_wall_s"] for x in rs),
                              usable_hints=sum(x["predicted"] is not None for x in rs))
        else:
            attempts = [a for x in rs for a in x["attempts"]]
            summary[m].update(missing_answers=sum(not x["answer"] for x in rs),
                              attempts=len(attempts), length_stops=sum(a["finish_reason"]=="length" for a in attempts),
                              unique_per_item=statistics.mean(len({a["answer"] for a in x["attempts"] if a["answer"]}) for x in rs),
                              recovered=sum(x["correct"] and not correct(by_id[x["id"]],x["attempts"][0]["answer"]) for x in rs),
                              repairs=sum(a["action"]=="repair" for a in attempts))
    cells.update(external(root/"gpt4.json", set(by_id), SEEDS))
    contrasts = [("adaptive","long"),("adaptive","verified"),("verified","majority"),("verified","long"),
                 ("adaptive","no_verify"),("adaptive","no_repair"),("selected_random","adaptive"),
                 ("selected_model","adaptive"),("hybrid_3","coverage_3"),("hybrid_1","coverage_1"),
                 ("hybrid_15","coverage_15"),("coverage_3","fixed_3"),("coverage_3","random_order_3"),
                 ("long","gpt4_io"),("adaptive","gpt4_tot"),("hybrid_3","gpt4_tot"),("coverage_15","gpt4_tot")]
    stats = {f"{l}-{r}":paired(cells[l],cells[r]) for l,r in contrasts}
    result = dict(seeds=SEEDS, n_puzzles=len(items), descriptive=summary, contrasts=stats)
    atomic_json(root/"analysis.json", result)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=DEFAULT_OUT)
    args = parser.parse_args()
    result = analyze(args.root)
    print(result["contrasts"]["adaptive-long"])
