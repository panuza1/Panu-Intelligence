"""Study 4B-2: Neuro-Symbolic Finite-Domain Compiler with Diagnostic Repair & Degenerate-Domain Guard (FDS-Repair).

Compares strictly within 8,192 context:
- direct2048 (/no_think, 2048 cap — 4x larger budget than FDS!)
- reserve_think_2048 (/think, reasoning_budget=1536, cap=2048 — 4x larger budget than FDS!)
- finite_1shot (512 cap, 1-shot closed finite-domain model)
- fds_repair (512 cap TOTAL: Pass 1 + 1-step targeted symbolic diagnostic repair!)
"""
import argparse
from collections import Counter, defaultdict
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import random
import re
import statistics as st

from panu.benchmark import atomic_json, read_json
from panu.tasks import digest, write_jsonl
from stage3.client import Client, ask
from stage2.gpu import verify_session
from stage4b.data import DATA
from stage4b.exact_engine import solve_finite

ROOT = Path("evidence/stage4b/finite")
FINITE_CAP = 512

FINITE_PROMPT = """Translate the problem into a closed finite-domain model for an exact branch-and-bound solver.
Output ONE line only starting with MODEL:
Format: VAR name lo hi; VAR name2 lo2 hi2; constraint1; constraint2; AGGREGATE
Rules:
- Every integer variable MUST declare its FULL lower and upper bound: VAR a 0 6 (never omit 0 as lower bound when a variable can be 0!).
- Constraints support =, <=, >=, !=, <, >, +, -, *, ^ (small power 0..4), and % (constant modulus).
- End with ONE aggregate: COUNT (no expression), or MIN expr, or MAX expr, or SUM expr.
- Copy the exact numbers from the problem. Do NOT compute the answer yourself.
Examples:
Choose x and y from 0 to 6. They sum to 7 and x*y > 8. Count the pairs.
MODEL: VAR x 0 6; VAR y 0 6; x+y=7; x*y>8; COUNT
Choose a from 0 to 5, b from 0 to 4 with a+b=6 and 3*a+5*b>=20. Minimize 2*a+7*b.
MODEL: VAR a 0 5; VAR b 0 4; a+b=6; 3*a+5*b>=20; MIN 2*a+7*b
"""


def seed_for(uid, offset=0):
    return int.from_bytes(hashlib.sha256(f"s4bfin:{uid}:{offset}".encode()).digest()[:4], "big") % 2**31


def extract_model(text):
    text = text.replace("`", "").strip()
    lines = re.findall(r"(?im)^[ \t*#>-]*MODEL\*{0,2}\s*:\*{0,2}[ \t]*(.+)$", text)
    if lines:
        return lines[-1].strip().strip("* ")
    # Fallback: single line starting with VAR
    for ln in reversed(text.splitlines()):
        if re.match(r"(?i)^VAR\s+", ln.strip()):
            return ln.strip()
    return ""


def assess_finite(program, question):
    """Public symbolic verification of a finite-domain program (zero gold labels)."""
    res = solve_finite(program, prune=True)
    issues = []
    if res["error"]:
        return dict(program=program, res=res, penalty=[1, 0, 0], issues=[f"Compiler error: {res['error']}."])
    # 1. Degenerate singleton domain check (lo == hi -> almost always a misparsed upper bound like 'VAR b 8 8'!)
    degen = [f"{k} ({lo}..{hi})" for k, (lo, hi) in res["domains"].items() if lo == hi]
    if degen:
        issues.append("Degenerate single-value domain(s): " + ", ".join(degen)
                      + ". If a variable ranges from 0 up to U, write 'VAR name 0 U', NOT 'VAR name U U'.")
    # 2. Zero feasible solutions check on MIN/MAX/SUM or suspiciously tiny search space
    if res["feasible"] == 0 and not re.search(r"\bCOUNT\b", program, re.I):
        issues.append("No feasible assignment satisfies all constraints. Check inequality directions and bounds.")
    strong = len(issues)
    # 3. Missing explicit numeric inputs from problem statement
    q_nums = {int(s) for s in re.findall(r"(?<![a-zA-Z0-9.])\d+(?!\d)", question) if int(s) > 1}
    used = set(res.get("literals", []))
    missing = sorted(q_nums - used)
    if missing:
        issues.append("Unreferenced problem integer(s): " + ", ".join(map(str, missing[:8]))
                      + ". Verify all limits, weights, costs, moduli, and thresholds are included.")
    return dict(program=program, res=res, penalty=[0, strong, len(missing)], issues=issues)


def lock(root=ROOT, save=False):
    files = ["stage4b/exact_engine.py", "stage4b/fds_repair.py", "stage4b/data.py",
             "stage3/client.py", "data/stage4b/finite_public.json", "data/stage4b/finite_key.json"]
    state = {f: digest(Path(f)) for f in files}
    path = root / "freeze.json"
    if save:
        root.mkdir(parents=True, exist_ok=True)
        if path.exists():
            raise FileExistsError(path)
        atomic_json(path, dict(utc=datetime.now(timezone.utc).isoformat(), hashes=state))
    elif read_json(path)["hashes"] != state:
        raise ValueError("Study 4B-2 freeze mismatch")


def run_nonthinking(root=ROOT, offline=False):
    lock(root)
    pub = read_json(DATA / "finite_public.json")
    client = Client(root / "nonthinking.jsonl", context=8192, offline=offline)
    results = {}
    for idx, (uid, q) in enumerate(pub.items()):
        # 1. Strong non-thinking baseline: direct2048 (4x larger token cap!)
        d2048 = client.draw(uid, "direct2048", ask(q, native=False), 2048, seed=seed_for(uid, 0))

        # 2. Finite-domain Pass 1 (cap 256 inside shared 512 cap)
        m1 = [dict(role="user", content=FINITE_PROMPT + "\nProblem:\n" + q + "\n/no_think")]
        f1 = client.draw(uid, "step-finite1", m1, 256, seed=seed_for(uid, 1))
        p1 = extract_model(f1["visible"])
        ev1 = assess_finite(p1, q)

        # 3. 1-step targeted diagnostic repair strictly within 512 total cap!
        fds_draws = [f1]
        best = ev1
        if ev1["issues"] and FINITE_CAP - f1["generated"] >= 64:
            notes = " ".join(ev1["issues"])
            val_str = f" (solver returned {ev1['res']['answer']}, feasible={ev1['res']['feasible']})" if ev1["res"]["answer"] else ""
            m2 = [dict(role="user", content=(
                FINITE_PROMPT + "\nProblem:\n" + q
                + f"\nPrevious model: {p1[:360]}{val_str}"
                + f"\nPublic checker: {notes}\n"
                + "Fix the specific domain, constraint, or aggregate error. Do NOT repeat the broken model unchanged. "
                + "Output ONE corrected line: MODEL: ...\n/no_think"
            ))]
            f2 = client.draw(uid, "step-finite2", m2, FINITE_CAP - f1["generated"], seed=seed_for(uid, 2))
            fds_draws.append(f2)
            p2 = extract_model(f2["visible"])
            ev2 = assess_finite(p2, q)
            if ev2["penalty"] < best["penalty"]:
                best = ev2

        results[uid] = dict(
            direct2048=dict(answer=d2048["answer"], draws=[d2048], route=d2048["route"]),
            finite_1shot=dict(answer=ev1["res"]["answer"], draws=[f1], program=p1,
                              error=ev1["res"]["error"], visits=ev1["res"].get("visits", 0)),
            fds_repair=dict(answer=best["res"]["answer"], draws=fds_draws, program=best["program"],
                            error=best["res"]["error"], visits=best["res"].get("visits", 0),
                            repaired=(len(fds_draws) > 1 and best is not ev1)),
        )
        if not offline and ((idx + 1) % 6 == 0 or idx + 1 == len(pub)):
            print(f"s4b_finite_nt {idx + 1}/{len(pub)}", flush=True)
    if client.used != set(client.rows):
        raise ValueError("Orphan draw in Study 4B-2 nonthinking ledger")
    return results


def run_thinking(root=ROOT, offline=False):
    lock(root)
    pub = read_json(DATA / "finite_public.json")
    client = Client(root / "thinking.jsonl", context=8192, offline=offline)
    results = {}
    for idx, (uid, q) in enumerate(pub.items()):
        r2048 = client.draw(uid, "reserve_think_2048", ask(q, native=True), 2048,
                            seed=seed_for(uid, 10), native=True, budget=1536)
        results[uid] = dict(
            reserve_think_2048=dict(answer=r2048["answer"], draws=[r2048], route=r2048["route"]),
        )
        if not offline and ((idx + 1) % 6 == 0 or idx + 1 == len(pub)):
            print(f"s4b_finite_th {idx + 1}/{len(pub)}", flush=True)
    if client.used != set(client.rows):
        raise ValueError("Orphan draw in Study 4B-2 thinking ledger")
    return results


def paired_stats(xs, ys):
    lx, ly = {r["uid"]: r for r in xs}, {r["uid"]: r for r in ys}
    diffs = [int(lx[u]["correct"]) - int(ly[u]["correct"]) for u in sorted(lx)]
    d_tok = [lx[u]["generated"] - ly[u]["generated"] for u in sorted(lx)]
    d_s = [lx[u]["http_s"] - ly[u]["http_s"] for u in sorted(lx)]
    rng = random.Random(813)
    n = len(diffs)
    res = sorted(sum(rng.choices(diffs, k=n)) / n for _ in range(10000))
    w, v = diffs.count(1), diffs.count(-1)
    p = min(1.0, 2 * sum(math.comb(w + v, i) for i in range(min(w, v) + 1)) / 2 ** (w + v))
    return dict(n=n, delta=st.mean(diffs), wins=w, losses=v,
                bootstrap95=[res[250], res[9749]], mcnemar_exact=p,
                output_delta=st.mean(d_tok), http_s_delta=st.mean(d_s))


def audit(root=ROOT, save=False):
    nt = run_nonthinking(root, offline=True)
    th = run_thinking(root, offline=True) if (root / "thinking.jsonl").exists() else {}
    keys = read_json(DATA / "finite_key.json")
    rows = []
    pruning_checks = []
    for uid, label in keys.items():
        arms = dict(nt[uid])
        if uid in th:
            arms.update(th[uid])
        for m, rec in arms.items():
            ds = rec["draws"]
            if m in ("finite_1shot", "fds_repair"):
                if sum(d["generated"] for d in ds) > FINITE_CAP:
                    raise ValueError(f"Budget overrun {uid} {m}")
                if m == "fds_repair" and rec["program"]:
                    pr = solve_finite(rec["program"], prune=True)
                    ex = solve_finite(rec["program"], prune=False)
                    if not ex["error"] and ex["answer"] != pr["answer"]:
                        raise ValueError(f"Pruning mismatch on {uid}")
                    pruning_checks.append(dict(uid=uid, pruned_visits=pr.get("visits", 0),
                                               exhaustive_visits=ex.get("visits", 0)))
            rows.append(dict(
                uid=uid, group=label["group"], method=m, answer=rec["answer"],
                correct=(rec["answer"] == label["answer"]),
                generated=sum(d["generated"] for d in ds),
                input=sum(d["prompt"] for d in ds),
                http_s=sum(d["seconds"] for d in ds),
                calls=len(ds), invalid=(not rec["answer"]),
                length_stops=sum(d["finish"] == "length" for d in ds),
                error=rec.get("error", ""), repaired=rec.get("repaired", False),
            ))
    by_m = defaultdict(list)
    for r in rows:
        by_m[r["method"]].append(r)
    metrics = {}
    for m, rs in by_m.items():
        metrics[m] = dict(
            n=len(rs), correct=sum(r["correct"] for r in rs), accuracy=st.mean(r["correct"] for r in rs),
            invalid=sum(r["invalid"] for r in rs), length_stops=sum(r["length_stops"] for r in rs),
            calls=st.mean(r["calls"] for r in rs), generated=st.mean(r["generated"] for r in rs),
            http_s=st.mean(r["http_s"] for r in rs),
        )
    contrasts = {}
    for a, b in [("fds_repair", "direct2048"), ("fds_repair", "reserve_think_2048"),
                 ("fds_repair", "finite_1shot"), ("finite_1shot", "direct2048")]:
        if a in by_m and b in by_m:
            contrasts[f"{a}-{b}"] = paired_stats(by_m[a], by_m[b])
    by_fam = defaultdict(lambda: defaultdict(list))
    for r in rows:
        by_fam[r["group"]][r["method"]].append(r)
    families = {fam: {m: f"{sum(r['correct'] for r in rs)}/{len(rs)}" for m, rs in ms.items()}
                for fam, ms in sorted(by_fam.items())}
    hw = dict(nonthinking=verify_session(root / "nt-gpu", root / "nonthinking.jsonl", native=False, ctx=8192))
    if th:
        hw["thinking"] = verify_session(root / "th-gpu", root / "thinking.jsonl", native=True, ctx=8192)
    out = dict(metrics=metrics, contrasts=contrasts, families=families, pruning_checks=pruning_checks, hardware=hw)
    if save:
        write_jsonl(root / "scored.jsonl", rows)
        atomic_json(root / "analysis.json", out)
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("action", choices=["freeze", "run-nt", "run-th", "audit"])
    p.add_argument("--root", type=Path, default=ROOT)
    p.add_argument("--save", action="store_true")
    args = p.parse_args()
    if args.action == "freeze":
        lock(args.root, save=True)
        print("Locked", args.root / "freeze.json")
    elif args.action == "run-nt":
        run_nonthinking(args.root, offline=False)
    elif args.action == "run-th":
        run_thinking(args.root, offline=False)
    elif args.action == "audit":
        res = audit(args.root, save=args.save)
        print("\n=== STUDY 4B-2: FINITE-DOMAIN REPAIR (n=24 unseen) ===")
        for m, s in res["metrics"].items():
            print(f"  {m:19s}: {s['correct']:2d}/{s['n']:2d} ({100*s['accuracy']:5.1f}%) | "
                  f"inv={s['invalid']:2d} len={s['length_stops']:2d} calls={s['calls']:.2f} out={s['generated']:6.1f} s={s['http_s']:5.2f}")
        for cname, c in res["contrasts"].items():
            print(f"    {cname:30s}: {100*c['delta']:+6.2f} pp (W={c['wins']:2d},L={c['losses']:2d}) "
                  f"95%=[{100*c['bootstrap95'][0]:+5.1f},{100*c['bootstrap95'][1]:+5.1f}] p={c['mcnemar_exact']:.3g} dTok={c['output_delta']:+6.1f}")
        print("  Families:", res["families"])
