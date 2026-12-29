"""Study 4B-1: Real Server-Enforced Budgeted Native Thinking (--reasoning-budget),
Reasoning Compression (CCT-4096), Experience Memory, and Strategy-Diversified Dynamic Search (SD-SC3)
at 8,192 Context (q8_0 KV cache, 37/37 CUDA offload).
"""
import argparse
from collections import Counter, defaultdict
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import random
import statistics as st

from panu.benchmark import atomic_json, read_json
from panu.tasks import digest, write_jsonl
from stage2.gpu import verify_session
from stage3.client import Client, ask
from stage4b.data import DATA
from stage4b.memory import retrieve_strategy

ROOT = Path("evidence/stage4b/contest")

MEM_ONLY_PROMPT = (
    "{q}\n"
    "{strategy}\n"
    "Give concise reasoning and end with a single line FINAL: followed by the exact number or fraction.\n/think"
)

CKPT_ONLY_PROMPT = (
    "{q}\n"
    "Solve this competition math problem carefully. In your final visible response, write a concise "
    "Mathematical Checkpoint (under 250 words) listing:\n"
    "1. Key variables, equations, or reductions established\n"
    "2. Small-case or boundary verification performed\n"
    "3. The exact computed answer\n"
    "End with a separate line:\nFINAL: <exact integer or simplified fraction a/b>\n/think"
)

CHECKPOINT_PROMPT = (
    "{q}\n"
    "{strategy}\n"
    "Solve this competition math problem carefully. In your final visible response, write a concise "
    "Mathematical Checkpoint (under 250 words) listing:\n"
    "1. Key variables, equations, or reductions established\n"
    "2. Small-case or boundary verification performed\n"
    "3. The exact computed answer\n"
    "End with a separate line:\nFINAL: <exact integer or simplified fraction a/b>\n/think"
)

CCT_STAGE2_PROMPT = (
    "Contest math problem:\n{q}\n\n"
    "An earlier reasoning pass produced this compressed mathematical checkpoint:\n"
    "--- CHECKPOINT ---\n{checkpoint}\n--- END CHECKPOINT ---\n\n"
    "Critically audit every algebraic step, assumption, edge case, and arithmetic calculation in the checkpoint. "
    "If any step is flawed or incomplete, fix it cleanly from the valid equations (or restart cleanly if needed). "
    "Verify the final exact numeric value.\n"
    "End with a separate line:\nFINAL: <exact integer or simplified fraction a/b>\n/think"
)

ORTHO_PROMPT = (
    "{q}\n"
    "{strategy}\n"
    "Approach this from a DIFFERENT, constructive angle: test concrete small cases (n=1,2,3) or specific values first, "
    "use complementary counting, backward substitution, or a fresh parametrization, and verify your final number directly.\n"
    "End with a separate line:\nFINAL: <exact integer or simplified fraction a/b>\n/think"
)

TIEBREAK_PROMPT = (
    "{q}\n"
    "Solve this problem independently using the cleanest, most direct mathematical verification "
    "(check boundary cases, parity/modulo consistency, and sign/domain constraints carefully).\n"
    "End with a separate line:\nFINAL: <exact integer or simplified fraction a/b>\n/think"
)


def seed_for(uid, offset=0):
    return int.from_bytes(hashlib.sha256(f"s4b1:{uid}:{offset}".encode()).digest()[:4], "big") % 2**31


def majority_vote(answers):
    valid = [a for a in answers if a]
    if not valid:
        return ""
    counts = Counter(valid)
    top = max(counts.values())
    for a in valid:
        if counts[a] == top:
            return a
    return valid[0]


def run_nt(split, root, offline=False):
    pub = read_json(DATA / f"{split}_public.json")
    client = Client(root / "nt.jsonl", context=8192, offline=offline)
    out = {}
    for idx, (uid, q) in enumerate(pub.items()):
        d1 = client.draw(uid, "direct2048", ask(q, native=False), 2048, seed=seed_for(uid, 0))
        sc = []
        for k in range(3):
            if k == 0 and d1["finish"] == "stop" and d1["generated"] < 682:
                sc.append(d1)
            else:
                sc.append(client.draw(uid, f"sc682_{k}", ask(q, native=False), 682, seed=seed_for(uid, 0 if k == 0 else k)))
        out[uid] = dict(
            direct2048=dict(answer=d1["answer"], draws=[d1], route=d1["route"]),
            sc3_2048=dict(answer=majority_vote([r["answer"] for r in sc]), draws=sc, route="vote"),
        )
        if not offline and ((idx + 1) % 5 == 0 or idx + 1 == len(pub)):
            print(f"{split}_nt {idx + 1}/{len(pub)}", flush=True)
    if client.used != set(client.rows):
        raise ValueError("Orphan nt draw")
    return out


def run_unrestricted(split, root, offline=False):
    pub = read_json(DATA / f"{split}_public.json")
    client = Client(root / "unrestricted.jsonl", context=8192, offline=offline)
    out = {}
    for idx, (uid, q) in enumerate(pub.items()):
        u = client.draw(uid, "native2048", ask(q, native=True), 2048, seed=seed_for(uid, 100), native=True)
        out[uid] = dict(native2048=dict(answer=u["answer"], draws=[u], route=u["route"]))
        if not offline and ((idx + 1) % 5 == 0 or idx + 1 == len(pub)):
            print(f"{split}_unr {idx + 1}/{len(pub)}", flush=True)
    if client.used != set(client.rows):
        raise ValueError("Orphan unrestricted draw")
    return out


def run_r1536(split, root, offline=False):
    """Requires server launched with --thinking --think-budget 1536."""
    pub = read_json(DATA / f"{split}_public.json")
    client = Client(root / "r1536.jsonl", context=8192, offline=offline)
    out = {}
    for idx, (uid, q) in enumerate(pub.items()):
        tags, strat = retrieve_strategy(q)
        # 1. Generic Reserve-Think 2048 (pure forced-closure effect at 2,048 cap)
        r1 = client.draw(uid, "reserve2048", ask(q, native=True), 2048, seed=seed_for(uid, 100), native=True)
        # 2. Experience-Memory Reserve-Think 2048 (Checkpoint prompt + strategy card)
        m1 = [dict(role="user", content=CHECKPOINT_PROMPT.format(q=q, strategy=strat))]
        b1 = client.draw(uid, "step-mem2048", m1, 2048, seed=seed_for(uid, 110), native=True)
        # 3. Compressed-Checkpoint-Think (CCT-4096: drops 1,536 raw <think> tokens, feeds visible checkpoint to Stage 2!)
        ckpt = (b1.get("visible") or "").strip()[:1800]
        if not ckpt:
            ckpt = f"Stage 1 candidate answer: {b1['answer'] or 'none'}."
        m2 = [dict(role="user", content=CCT_STAGE2_PROMPT.format(q=q, checkpoint=ckpt))]
        s2 = client.draw(uid, "cct_stage2", m2, 2048, seed=seed_for(uid, 111), native=True)
        cct_ans = s2["answer"] or b1["answer"]
        # 4. Strategy-Diversified Dynamic Search (SD-SC3, adaptive early-stop after 2 branches on agreement!)
        m_o = [dict(role="user", content=ORTHO_PROMPT.format(q=q, strategy=strat))]
        b2 = client.draw(uid, "ortho2048", m_o, 2048, seed=seed_for(uid, 112), native=True)
        a1, a2 = b1["answer"], b2["answer"]
        if a1 and a2 and a1 == a2:
            sd_draws = [b1, b2]
            sd_ans = a1
            sd_route = "early_stop_2"
        else:
            m_t = [dict(role="user", content=TIEBREAK_PROMPT.format(q=q))]
            b3 = client.draw(uid, "tie2048", m_t, 2048, seed=seed_for(uid, 113), native=True)
            sd_draws = [b1, b2, b3]
            sd_ans = majority_vote([a1, a2, b3["answer"]])
            sd_route = "vote_3"
        # 5. Also compute offline 2-sample generic Reserve-Think + 3-sample homogeneous Reserve-SC3?
        # Keep clean orthogonal arms: reserve2048, mem_reserve2048, cct4096, sd_sc3
        out[uid] = dict(
            reserve2048=dict(answer=r1["answer"], draws=[r1], route=r1["route"]),
            mem_reserve2048=dict(answer=b1["answer"], draws=[b1], route=",".join(tags)),
            cct4096=dict(answer=cct_ans, draws=[b1, s2], route="stage2" if s2["answer"] else "stage1_fb"),
            sd_sc3=dict(answer=sd_ans, draws=sd_draws, route=sd_route),
        )
        if not offline and ((idx + 1) % 3 == 0 or idx + 1 == len(pub)):
            print(f"{split}_r1536 {idx + 1}/{len(pub)}", flush=True)
    if client.used != set(client.rows):
        raise ValueError("Orphan r1536 draw")
    return out


def run_ablate1536(split, root, offline=False):
    """2x2 factorial ablation complement (requires --thinking --think-budget 1536)."""
    pub = read_json(DATA / f"{split}_public.json")
    client = Client(root / "ablate1536.jsonl", context=8192, offline=offline)
    out = {}
    for idx, (uid, q) in enumerate(pub.items()):
        tags, strat = retrieve_strategy(q)
        m_mo = [dict(role="user", content=MEM_ONLY_PROMPT.format(q=q, strategy=strat))]
        mo = client.draw(uid, "mem_only_2048", m_mo, 2048, seed=seed_for(uid, 100), native=True)
        m_co = [dict(role="user", content=CKPT_ONLY_PROMPT.format(q=q))]
        co = client.draw(uid, "step-ckpt2048", m_co, 2048, seed=seed_for(uid, 110), native=True)
        out[uid] = dict(
            mem_only_2048=dict(answer=mo["answer"], draws=[mo], route=",".join(tags)),
            ckpt_only_2048=dict(answer=co["answer"], draws=[co], route=co["route"]),
        )
        if not offline and ((idx + 1) % 4 == 0 or idx + 1 == len(pub)):
            print(f"{split}_ablate1536 {idx + 1}/{len(pub)}", flush=True)
    if client.used != set(client.rows):
        raise ValueError("Orphan ablate1536 draw")
    return out


def run_ablate3456(split, root, offline=False):
    """4096-cap Checkpoint + Experience Memory ablation (requires --thinking --think-budget 3456)."""
    pub = read_json(DATA / f"{split}_public.json")
    client = Client(root / "ablate3456.jsonl", context=8192, offline=offline)
    out = {}
    for idx, (uid, q) in enumerate(pub.items()):
        tags, strat = retrieve_strategy(q)
        m_co = [dict(role="user", content=CKPT_ONLY_PROMPT.format(q=q))]
        co4 = client.draw(uid, "step-ckpt4096", m_co, 4096, seed=seed_for(uid, 100), native=True)
        m_mr = [dict(role="user", content=CHECKPOINT_PROMPT.format(q=q, strategy=strat))]
        mr4 = client.draw(uid, "step-mem4096", m_mr, 4096, seed=seed_for(uid, 100), native=True)
        out[uid] = dict(
            ckpt_only_4096=dict(answer=co4["answer"], draws=[co4], route=co4["route"]),
            mem_reserve4096=dict(answer=mr4["answer"], draws=[mr4], route=",".join(tags)),
        )
        if not offline and ((idx + 1) % 4 == 0 or idx + 1 == len(pub)):
            print(f"{split}_ablate3456 {idx + 1}/{len(pub)}", flush=True)
    if client.used != set(client.rows):
        raise ValueError("Orphan ablate3456 draw")
    return out


def run_contest1536(split, root, offline=False):
    """Clean 2x2 matched-seed factorial at --thinking --think-budget 1536 (cap 2048)."""
    pub = read_json(DATA / f"{split}_public.json")
    client = Client(root / "contest1536.jsonl", context=8192, offline=offline)
    out = {}
    for idx, (uid, q) in enumerate(pub.items()):
        tags, strat = retrieve_strategy(q)
        s = seed_for(uid, 100)
        r1 = client.draw(uid, "reserve2048", ask(q, native=True), 2048, seed=s, native=True)
        mo = client.draw(uid, "mem_only_2048", [dict(role="user", content=MEM_ONLY_PROMPT.format(q=q, strategy=strat))], 2048, seed=s, native=True)
        co = client.draw(uid, "step-ckpt2048", [dict(role="user", content=CKPT_ONLY_PROMPT.format(q=q))], 2048, seed=s, native=True)
        mr = client.draw(uid, "step-mem2048", [dict(role="user", content=CHECKPOINT_PROMPT.format(q=q, strategy=strat))], 2048, seed=s, native=True)
        out[uid] = dict(
            reserve2048=dict(answer=r1["answer"], draws=[r1], route=r1["route"]),
            mem_only_2048=dict(answer=mo["answer"], draws=[mo], route=",".join(tags)),
            ckpt_only_2048=dict(answer=co["answer"], draws=[co], route=co["route"]),
            mem_reserve2048=dict(answer=mr["answer"], draws=[mr], route=",".join(tags)),
        )
        if not offline and ((idx + 1) % 5 == 0 or idx + 1 == len(pub)):
            print(f"{split}_contest1536 {idx + 1}/{len(pub)}", flush=True)
    if client.used != set(client.rows):
        raise ValueError("Orphan contest1536 draw")
    return out


def run_r3456(split, root, offline=False):
    """Requires server launched with --thinking --think-budget 3456 (uncompressed 4,096 control)."""
    pub = read_json(DATA / f"{split}_public.json")
    client = Client(root / "r3456.jsonl", context=8192, offline=offline)
    out = {}
    for idx, (uid, q) in enumerate(pub.items()):
        r4 = client.draw(uid, "reserve4096", ask(q, native=True), 4096, seed=seed_for(uid, 100), native=True)
        out[uid] = dict(reserve4096=dict(answer=r4["answer"], draws=[r4], route=r4["route"]))
        if not offline and ((idx + 1) % 4 == 0 or idx + 1 == len(pub)):
            print(f"{split}_r3456 {idx + 1}/{len(pub)}", flush=True)
    if client.used != set(client.rows):
        raise ValueError("Orphan r3456 draw")
    return out


def paired_stats(xs, ys):
    lx, ly = {r["uid"]: r for r in xs}, {r["uid"]: r for r in ys}
    common = sorted(set(lx) & set(ly))
    diffs = [int(lx[u]["correct"]) - int(ly[u]["correct"]) for u in common]
    d_tok = [lx[u]["generated"] - ly[u]["generated"] for u in common]
    d_s = [lx[u]["http_s"] - ly[u]["http_s"] for u in common]
    rng = random.Random(813)
    n = len(diffs)
    res = sorted(sum(rng.choices(diffs, k=n)) / n for _ in range(10000))
    w, v = diffs.count(1), diffs.count(-1)
    p = min(1.0, 2 * sum(math.comb(w + v, i) for i in range(min(w, v) + 1)) / 2 ** (w + v))
    return dict(n=n, delta=st.mean(diffs), wins=w, losses=v,
                bootstrap95=[res[250], res[9749]], mcnemar_exact=p,
                output_delta=st.mean(d_tok), http_s_delta=st.mean(d_s))


def lock(root=ROOT, split="contest", save=False):
    files = ["stage4b/contest.py", "stage4b/memory.py", "stage4b/data.py", "stage4b/gpu.py",
             "stage3/client.py", f"data/stage4b/{split}_public.json", f"data/stage4b/{split}_key.json"]
    state = {f: digest(Path(f)) for f in files}
    path = root / "freeze.json"
    if save:
        root.mkdir(parents=True, exist_ok=True)
        if path.exists():
            raise FileExistsError(path)
        atomic_json(path, dict(utc=datetime.now(timezone.utc).isoformat(), hashes=state))
    elif read_json(path)["hashes"] != state:
        raise ValueError(f"Study 4B-1 freeze mismatch ({split})")


def audit(split, root, save=False, verify_hw=False):
    if (root / "freeze.json").exists():
        lock(root, split)
    parts = {}
    for name, fn, fname in [
        ("nt", run_nt, "nt.jsonl"),
        ("unr", run_unrestricted, "unrestricted.jsonl"),
        ("r1536", run_r1536, "r1536.jsonl"),
        ("ablate1536", run_ablate1536, "ablate1536.jsonl"),
        ("contest1536", run_contest1536, "contest1536.jsonl"),
        ("r3456", run_r3456, "r3456.jsonl"),
        ("ablate3456", run_ablate3456, "ablate3456.jsonl"),
    ]:
        if (root / fname).exists():
            parts[name] = fn(split, root, offline=True)
    keys = read_json(DATA / f"{split}_key.json")
    rows = []
    for uid, label in keys.items():
        arms = {}
        for p in parts.values():
            arms.update(p.get(uid, {}))
        for m, rec in arms.items():
            ds = rec["draws"]
            rows.append(dict(
                uid=uid, group=label["group"], method=m, answer=rec["answer"],
                correct=(rec["answer"] == label["answer"]),
                route=rec.get("route", ""),
                generated=sum(d["generated"] for d in ds),
                input=sum(d["prompt"] for d in ds),
                http_s=sum(d["seconds"] for d in ds),
                calls=len(ds), invalid=(not rec["answer"]),
                length_stops=sum(d["finish"] == "length" for d in ds),
                visible_chars=sum(d["visible_chars"] for d in ds),
            ))
    sections = {}
    scopes = ["all"] + sorted({r["group"] for r in rows})
    for scope in scopes:
        sub = [r for r in rows if scope == "all" or r["group"] == scope]
        by_m = defaultdict(list)
        for r in sub:
            by_m[r["method"]].append(r)
        metrics = {}
        for m, rs in by_m.items():
            metrics[m] = dict(
                n=len(rs), correct=sum(r["correct"] for r in rs), accuracy=st.mean(r["correct"] for r in rs),
                invalid=sum(r["invalid"] for r in rs), length_stops=sum(r["length_stops"] for r in rs),
                calls=st.mean(r["calls"] for r in rs), generated=st.mean(r["generated"] for r in rs),
                http_s=st.mean(r["http_s"] for r in rs),
                routes=dict(Counter(r["route"] for r in rs if r["route"])),
            )
        pairs = [
            ("reserve2048", "native2048"), ("reserve2048", "direct2048"), ("reserve2048", "sc3_2048"),
            ("mem_only_2048", "reserve2048"), ("ckpt_only_2048", "reserve2048"),
            ("mem_reserve2048", "ckpt_only_2048"), ("mem_reserve2048", "mem_only_2048"),
            ("mem_reserve2048", "reserve2048"), ("mem_reserve2048", "direct2048"), ("mem_reserve2048", "native2048"),
            ("ckpt_only_2048", "direct2048"), ("ckpt_only_2048", "native2048"),
            ("reserve4096", "reserve2048"), ("ckpt_only_4096", "reserve4096"), ("mem_reserve4096", "reserve4096"),
            ("mem_reserve4096", "ckpt_only_4096"), ("mem_reserve4096", "mem_reserve2048"), ("mem_reserve4096", "direct2048"),
            ("cct4096", "reserve4096"), ("cct4096", "mem_reserve2048"),
            ("sd_sc3", "reserve4096"), ("sd_sc3", "mem_reserve2048"),
        ]
        contrasts = {f"{a}-{b}": paired_stats(by_m[a], by_m[b]) for a, b in pairs if a in by_m and b in by_m}
        sections[scope] = dict(metrics=metrics, contrasts=contrasts)

    out = dict(split=split, sections=sections)
    if verify_hw:
        hw = {}
        for sname, gdir, lfile, nat in [
            ("nt", "nt-gpu", "nt.jsonl", False),
            ("unrestricted", "unr-gpu", "unrestricted.jsonl", True),
            ("r1536", "r1536-gpu", "r1536.jsonl", True),
            ("ablate1536", "ablate1536-gpu", "ablate1536.jsonl", True),
            ("contest1536", "contest1536-gpu", "contest1536.jsonl", True),
            ("r3456", "r3456-gpu", "r3456.jsonl", True),
            ("ablate3456", "ablate3456-gpu", "ablate3456.jsonl", True),
        ]:
            if (root / gdir / "session.json").exists() and (root / lfile).exists():
                hw[sname] = verify_session(root / gdir, root / lfile, native=nat, ctx=8192)
        out["hardware"] = hw
    if save:
        write_jsonl(root / "scored.jsonl", rows)
        atomic_json(root / "analysis.json", out)
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("action", choices=["freeze", "run-nt", "run-unr", "run-r1536", "run-ablate1536", "run-contest1536", "run-r3456", "run-ablate3456", "audit"])
    p.add_argument("--split", default="dev_hard")
    p.add_argument("--root", type=Path, default=Path("runs/stage4b_pilot2"))
    p.add_argument("--save", action="store_true")
    p.add_argument("--verify-hw", action="store_true")
    args = p.parse_args()
    if args.action == "freeze":
        lock(args.root, args.split, save=True)
        print("Locked", args.root / "freeze.json")
    elif args.action == "run-nt":
        if (args.root / "freeze.json").exists(): lock(args.root, args.split)
        run_nt(args.split, args.root, offline=False)
    elif args.action == "run-unr":
        if (args.root / "freeze.json").exists(): lock(args.root, args.split)
        run_unrestricted(args.split, args.root, offline=False)
    elif args.action == "run-r1536":
        if (args.root / "freeze.json").exists(): lock(args.root, args.split)
        run_r1536(args.split, args.root, offline=False)
    elif args.action == "run-ablate1536":
        if (args.root / "freeze.json").exists(): lock(args.root, args.split)
        run_ablate1536(args.split, args.root, offline=False)
    elif args.action == "run-contest1536":
        if (args.root / "freeze.json").exists(): lock(args.root, args.split)
        run_contest1536(args.split, args.root, offline=False)
    elif args.action == "run-r3456":
        if (args.root / "freeze.json").exists(): lock(args.root, args.split)
        run_r3456(args.split, args.root, offline=False)
    elif args.action == "run-ablate3456":
        if (args.root / "freeze.json").exists(): lock(args.root, args.split)
        run_ablate3456(args.split, args.root, offline=False)
    elif args.action == "audit":
        res = audit(args.split, args.root, save=args.save, verify_hw=args.verify_hw)
        for scope, sec in res["sections"].items():
            print(f"\n=== {args.split.upper()} :: {scope.upper()} ===")
            for m, s in sec["metrics"].items():
                print(f"  {m:16s}: {s['correct']:2d}/{s['n']:2d} ({100*s['accuracy']:5.1f}%) | "
                      f"inv={s['invalid']:2d} len={s['length_stops']:2d} calls={s['calls']:.2f} "
                      f"out={s['generated']:6.1f} s={s['http_s']:5.1f} routes={s['routes']}")
            for cname, c in sec["contrasts"].items():
                print(f"    {cname:28s}: {100*c['delta']:+6.2f} pp (W={c['wins']:2d},L={c['losses']:2d}) "
                      f"95%=[{100*c['bootstrap95'][0]:+5.1f},{100*c['bootstrap95'][1]:+5.1f}] p={c['mcnemar_exact']:.3g} dTok={c['output_delta']:+7.1f}")
