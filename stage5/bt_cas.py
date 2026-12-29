"""Stage 5D: Budgeted-Thinking Exact Program Synthesis (BT-CAS) for AIME 2025.

Combines server-enforced --reasoning-budget 1536 with AST-whitelisted, subprocess-isolated
SymPy/Python exact execution (stage2.sandbox, 4s timeout), AIME domain invariants (exact integer
in [0, 999]), and at most 1 execution-guided repair turn on runtime/timeout/domain failures
(explicitly forbidding naive '% 1000' hacks).

Reports BOTH:
  - pot2048        : Matched-budget /no_think PoT (cap 2048, 1 call)
  - bt_cas_1pass   : Matched-budget /think --think-budget 1536 + SymPy sandbox (cap 2048, 1 call)
  - bt_cas_repair  : + at most 1 execution-guided repair turn (cap 1024) on error/timeout/domain violation
"""
import argparse
from collections import Counter, defaultdict
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import re
import statistics as st
import time

from panu.benchmark import atomic_json, read_json
from panu.tasks import digest, write_jsonl
from stage2.gpu import verify_session
from stage2.sandbox import extract_python_code, read_math_response, run_sandbox
from stage4b.data import DATA as S4B_DATA
from stage5.parc import GrammarClient, paired_stats

ROOT = Path("evidence/stage5d/bt_cas")
SANDBOX_TIMEOUT = 4.0

BT_CAS_PROMPT = (
    "{q}\n\n"
    "Plan the exact mathematical derivation carefully. In your visible response, write a SHORT, "
    "self-contained Python script (under 30 lines) using only standard math/itertools/fractions or sympy "
    "(`sp`, `symbols`, `solve`, `Rational`, `simplify`, `product`, `permutations`, `combinations`, `gcd`, `comb`) "
    "that computes the exact AIME integer answer (an integer from 0 to 999) and assigns it to `ANSWER = ...`.\n"
    "STRICT FORMAT: Output ONLY the ```python ... ``` code block. Write ZERO comments (`#...`) and ZERO prose — "
    "only directly executable Python lines ending with `ANSWER = ...`. Keep loops under 200,000 steps.\n"
    "{mode}"
)

REPAIR_PROMPT = (
    "Competition math problem:\n{q}\n\n"
    "Your previous Python/SymPy script:\n```python\n{prev_code}\n```\n"
    "Execution/verification error: {err}\n\n"
    "Fix the underlying mathematical formulation, runtime/timeout issue (use algebra/DP/SymPy instead of slow loops), "
    "or final quantity extraction (e.g., m+n, difference, etc.).\n"
    "STRICT RULES:\n"
    "1. NEVER apply `% 1000` or arbitrary clipping to force the answer into [0, 999] "
    "unless the problem explicitly asks for a remainder modulo 1000.\n"
    "2. Write ZERO comments (`#...`) and ZERO prose — output ONLY a short (<=25 lines) executable "
    "```python ... ``` code block ending with `ANSWER = ...`.\n/think"
)


def seed_for(uid, offset=0):
    return int.from_bytes(hashlib.sha256(f"s5dbtcas:{uid}:{offset}".encode()).digest()[:4], "big") % 2**31


def is_valid_aime(ans):
    return bool(ans and re.fullmatch(r"\d+", ans) and 0 <= int(ans) <= 999)


def _has_naive_mod1000_hack(code, question):
    if re.search(r"%\s*1000\b", code or ""):
        if not re.search(r"\b(1000|remainder|divided\s+by\s+1000|mod\s+1000)\b", question, re.I):
            return True
    return False


def _load_aime(split):
    pub = read_json(S4B_DATA / f"{split}_public.json")
    key = read_json(S4B_DATA / f"{split}_key.json")
    uids = [u for u in pub if key[u]["group"] == "aime"]
    return {u: pub[u] for u in uids}, {u: key[u] for u in uids}


def _eval_cas_draw(row, question):
    vis = row.get("visible") or ""
    code = extract_python_code(vis)
    t0 = time.perf_counter()
    if not code:
        fb = read_math_response(vis)
        if is_valid_aime(fb["answer"]):
            return dict(answer=fb["answer"], route="no_code_valid_fb", error="no python code block",
                        needs_repair=False, cpu_s=0.0, code="", hack=False)
        return dict(answer="", route="no_code", error="no python code block emitted (truncated or prose only)",
                    needs_repair=True, cpu_s=0.0, code="", hack=False)
    hack = _has_naive_mod1000_hack(code, question)
    sb = run_sandbox(code, timeout=SANDBOX_TIMEOUT)
    cpu_s = time.perf_counter() - t0
    if not sb["ok"] or not sb["answer"]:
        return dict(answer="", route="cas_err", error=sb["error"] or "empty sandbox output",
                    needs_repair=True, cpu_s=cpu_s, code=code, hack=hack)
    ans = sb["answer"]
    if not is_valid_aime(ans):
        return dict(answer="", route="domain_err",
                    error=f"AIME domain violation: script returned {ans!r}, which is NOT an integer in [0, 999]",
                    needs_repair=True, cpu_s=cpu_s, code=code, hack=hack, raw_ans=ans)
    return dict(answer=ans, route="cas_ok", error="", needs_repair=False, cpu_s=cpu_s, code=code, hack=hack)


def lock(root=ROOT, split="contest", save=False):
    files = ["stage5/bt_cas.py", "stage2/sandbox.py",
             f"data/stage4b/{split}_public.json", f"data/stage4b/{split}_key.json"]
    state = {f: digest(Path(f)) for f in files}
    path = root / f"{split}-freeze.json"
    if save:
        root.mkdir(parents=True, exist_ok=True)
        if path.exists():
            raise FileExistsError(path)
        atomic_json(path, dict(utc=datetime.now(timezone.utc).isoformat(), hashes=state))
    elif read_json(path)["hashes"] != state:
        raise ValueError(f"Stage 5D BT-CAS freeze mismatch ({split})")


def run_pot_nt(split="dev_hard", root=ROOT, offline=False):
    """Matched-budget /no_think PoT-2048 baseline."""
    if (root / f"{split}-freeze.json").exists():
        lock(root, split)
    pub, _ = _load_aime(split)
    client = GrammarClient(root / f"{split}-pot-nt.jsonl", context=8192, offline=offline)
    out = {}
    for idx, (uid, q) in enumerate(pub.items()):
        msg = [dict(role="user", content=BT_CAS_PROMPT.format(q=q, mode="/no_think"))]
        r = client.draw(uid, "parc_pot2048", msg, 2048, seed=seed_for(uid, 0), native=False)
        ev = _eval_cas_draw(r, q)
        out[uid] = dict(pot2048=dict(draws=[r], repaired=False, **ev))
        if not offline:
            print(f"s5d_{split}_pot_nt {idx + 1}/{len(pub)} {uid} -> {ev['route']} ans={ev['answer']!r}", flush=True)
    if client.used != set(client.rows):
        raise ValueError("Orphan draw in Stage 5D pot-nt")
    return out


def run_bt_cas(split="dev_hard", root=ROOT, offline=False):
    """BT-CAS (--thinking --think-budget 1536): 1-pass (cap 2048) + at most 1 execution-guided repair (cap 2048)."""
    if (root / f"{split}-freeze.json").exists():
        lock(root, split)
    pub, _ = _load_aime(split)
    client = GrammarClient(root / f"{split}-bt-cas.jsonl", context=8192, offline=offline)
    out = {}
    for idx, (uid, q) in enumerate(pub.items()):
        msg1 = [dict(role="user", content=BT_CAS_PROMPT.format(q=q, mode="/think"))]
        r1 = client.draw(uid, "parc_btcas_1", msg1, 2048, seed=seed_for(uid, 100), native=True)
        ev1 = _eval_cas_draw(r1, q)
        draws_rep = [r1]
        best = dict(ev1, repaired=False)
        if ev1["needs_repair"]:
            prev = ev1["code"][:1500] if ev1["code"] else "(no code emitted)"
            msg2 = [dict(role="user", content=REPAIR_PROMPT.format(q=q, prev_code=prev, err=ev1["error"]))]
            r2 = client.draw(uid, "parc_btcas_2", msg2, 2048, seed=seed_for(uid, 101), native=True)
            draws_rep.append(r2)
            ev2 = _eval_cas_draw(r2, q)
            if ev2["answer"]:
                best = dict(ev2, repaired=True, cpu_s=ev1["cpu_s"] + ev2["cpu_s"])
            else:
                best = dict(ev2, repaired=False, cpu_s=ev1["cpu_s"] + ev2["cpu_s"])
        out[uid] = dict(
            bt_cas_1pass=dict(draws=[r1], repaired=False, **ev1),
            bt_cas_repair=dict(draws=draws_rep, **best),
        )
        if not offline:
            print(f"s5d_{split}_bt_cas {idx + 1}/{len(pub)} {uid} -> p1={ev1['route']}({ev1['answer']!r}) | rep={best['route']}({best['answer']!r})", flush=True)
    if client.used != set(client.rows):
        raise ValueError("Orphan draw in Stage 5D bt-cas")
    return out


def audit(split="dev_hard", root=ROOT, save=False, verify_hw=False):
    if (root / f"{split}-freeze.json").exists():
        lock(root, split)
    _, keys = _load_aime(split)
    pot = run_pot_nt(split, root, offline=True) if (root / f"{split}-pot-nt.jsonl").exists() else {}
    bt = run_bt_cas(split, root, offline=True) if (root / f"{split}-bt-cas.jsonl").exists() else {}
    rows = []
    for uid, label in keys.items():
        arms = {}
        if uid in pot: arms.update(pot[uid])
        if uid in bt: arms.update(bt[uid])
        for m, rec in arms.items():
            ds = rec["draws"]
            rows.append(dict(
                uid=uid, group="aime", method=m, answer=rec["answer"],
                correct=(rec["answer"] == label["answer"]),
                route=rec["route"], error=rec.get("error", ""),
                repaired=rec.get("repaired", False), hack=rec.get("hack", False),
                generated=sum(d["generated"] for d in ds),
                http_s=sum(d["seconds"] for d in ds),
                cpu_ms=rec.get("cpu_s", 0.0) * 1000,
                calls=len(ds), invalid=(not rec["answer"]),
                length_stops=sum(d["finish"] == "length" for d in ds),
            ))
    by_m = defaultdict(list)
    for r in rows:
        by_m[r["method"]].append(r)
    metrics = {}
    for m, rs in by_m.items():
        metrics[m] = dict(
            n=len(rs), correct=sum(r["correct"] for r in rs), accuracy=st.mean(r["correct"] for r in rs),
            invalid=sum(r["invalid"] for r in rs), length_stops=sum(r["length_stops"] for r in rs),
            repaired=sum(r["repaired"] for r in rs), naive_mod1000_hacks=sum(r["hack"] for r in rs),
            calls=st.mean(r["calls"] for r in rs), generated=st.mean(r["generated"] for r in rs),
            http_s=st.mean(r["http_s"] for r in rs), cpu_ms=st.mean(r["cpu_ms"] for r in rs),
            routes=dict(Counter(r["route"] for r in rs)),
        )
    contrasts = {}
    for a, b in [("bt_cas_1pass", "pot2048"), ("bt_cas_repair", "pot2048"), ("bt_cas_repair", "bt_cas_1pass")]:
        if a in by_m and b in by_m:
            contrasts[f"{a}-{b}"] = paired_stats(by_m[a], by_m[b])
    out = dict(split=split, metrics=metrics, contrasts=contrasts)
    if verify_hw:
        hw = {}
        if (root / f"{split}-pot-nt-gpu" / "session.json").exists():
            hw["pot_nt"] = verify_session(root / f"{split}-pot-nt-gpu", root / f"{split}-pot-nt.jsonl", native=False, ctx=8192)
        if (root / f"{split}-bt-cas-gpu" / "session.json").exists():
            hw["bt_cas"] = verify_session(root / f"{split}-bt-cas-gpu", root / f"{split}-bt-cas.jsonl", native=True, ctx=8192)
        out["hardware"] = hw
    if save:
        write_jsonl(root / f"{split}-scored.jsonl", rows)
        atomic_json(root / f"{split}-analysis.json", out)
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("action", choices=["freeze", "run-pot", "run-bt", "audit"])
    p.add_argument("--split", default="dev_hard")
    p.add_argument("--root", type=Path, default=ROOT)
    p.add_argument("--save", action="store_true")
    p.add_argument("--verify-hw", action="store_true")
    args = p.parse_args()
    if args.action == "freeze":
        lock(args.root, args.split, save=True)
        print("Locked", args.root / f"{args.split}-freeze.json")
    elif args.action == "run-pot":
        run_pot_nt(args.split, args.root, offline=False)
    elif args.action == "run-bt":
        run_bt_cas(args.split, args.root, offline=False)
    elif args.action == "audit":
        res = audit(args.split, args.root, save=args.save, verify_hw=args.verify_hw)
        print(f"\n=== STAGE 5D BT-CAS :: {args.split.upper()} AIME ===")
        for m, s in res["metrics"].items():
            print(f"  {m:15s}: {s['correct']:2d}/{s['n']:2d} ({100*s['accuracy']:5.1f}%) | "
                  f"inv={s['invalid']:2d} len={s['length_stops']:2d} rep={s['repaired']:2d} hack={s['naive_mod1000_hacks']} | "
                  f"calls={s['calls']:.2f} out={s['generated']:6.1f} s={s['http_s']:5.2f} cpu={s['cpu_ms']:5.1f}ms routes={s['routes']}")
        for cname, c in res["contrasts"].items():
            print(f"    {cname:26s}: {100*c['delta']:+6.2f} pp (W={c['wins']:2d},L={c['losses']:2d}) p={c['mcnemar_exact']:.3g}")
