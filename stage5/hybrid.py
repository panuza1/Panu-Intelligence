"""Stage 5B: Unified Hybrid Reasoning Architecture (PARC-Hybrid).

Combines Stage 5 PARC (Compile-or-Defer GBNF + CEGAR Semantic Gate) with
Stage 4B-1 Two-Phase Budgeted Thinking (--reasoning-budget 1536 + <250-word Checkpoint Prompt)
on heterogeneous unseen math workloads (free-form competition MATH-500 L3-L5 + paraphrased exact CSP/NT).

Zero regex domain routing: the model itself chooses DEFER vs MODEL under HYBRID_PARC_GBNF,
and the deterministic CEGAR verifier gates acceptance vs escalation to budgeted thinking.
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
from stage2.gpu import verify_session
from stage3.client import ask
from stage4b.contest import CKPT_ONLY_PROMPT
from stage5.hybrid_data import DATA
from stage5.parc import (
    BASE_PROMPT,
    GrammarClient,
    PARC_CAP,
    assess_parc,
    extract_model,
    paired_stats,
    retrieve_memory,
)

ROOT = Path("evidence/stage5b/hybrid")

# Unified Compile-or-Defer GBNF: allows either exact PARC-IR compilation OR immediate 1-token DEFER
# when a free-form geometry/algebra/calculus problem does not map cleanly to finite CSP or bounded NT-loop.
HYBRID_PARC_GBNF = r'''
root        ::= "DEFER" | ("MODEL: " (finite-body | nt-body))
finite-body ::= f-decls f-cons f-agg
f-decls     ::= f-decl ("; " f-decl)* "; "
f-decl      ::= "VAR " ident " " int " " int
f-cons      ::= f-con ("; " f-con)* "; "
f-con       ::= "ALLDIFF(" ident ("," ws ident)+ ")" | f-expr (ws f-relop ws f-expr)+
f-relop     ::= "<=" | ">=" | "!=" | "==" | "=" | "<" | ">"
f-agg       ::= "COUNT" | ("MIN " | "MAX " | "SUM ") f-expr
f-expr      ::= f-term (ws ("+" | "-") ws f-term)*
f-term      ::= f-factor (ws ("*" | "%") ws f-factor)*
f-factor    ::= f-atom ("^" [0-4])?
f-atom      ::= "(" f-expr ")" | "-" f-atom | int | ident
nt-body     ::= (ident ws "=" ws n-expr "; ")* "?" n-expr
n-expr      ::= n-and (" or " n-and)*
n-and       ::= n-cmp (" and " n-cmp)*
n-cmp       ::= n-add (ws n-relop ws n-add)*
n-relop     ::= "==" | "!=" | "<=" | ">=" | "<" | ">"
n-add       ::= n-mul (ws ("+" | "-") ws n-mul)*
n-mul       ::= n-pow (ws ("*" | "/" | "//" | "%") ws n-pow)*
n-pow       ::= n-atom ("^" int)?
n-atom      ::= loop-call | func-call | "(" n-expr ")" | "-" n-atom | int | ident
loop-call   ::= ("sum_i" | "prod_i" | "count_i" | "min_i" | "max_i") "(" ident "," ws n-add "," ws n-add "," ws n-expr ")"
func-call   ::= fname "(" n-expr ("," ws n-expr)* ")"
fname       ::= "modpow" | "pow" | "modinv" | "crt" | "recmod2" | "isprime" | "numdiv" | "sumdiv" | "totient" | "fibmod" | "gcd" | "lcm" | "comb" | "perm" | "fact" | "abs" | "min" | "max" | "floor" | "ceil" | "sqrt"
ident       ::= [a-z] [a-z0-9_]{0,12}
int         ::= "-"? [0-9]{1,8}
ws          ::= " "?
'''

# Pure forced unified grammar (no DEFER) for the parc_only baseline
UNIFIED_ONLY_GBNF = HYBRID_PARC_GBNF.replace(
    'root        ::= "DEFER" | ("MODEL: " (finite-body | nt-body))',
    'root        ::= "MODEL: " (finite-body | nt-body)',
)

HYBRID_PROMPT = (
    BASE_PROMPT
    + "\nCRITICAL ROUTING RULE:\n"
    + "- Output `MODEL: ...` ONLY if the problem explicitly gives bounded integer variable domains (`VAR ...`) "
    + "OR asks for an exact integer count/sum/modular/prime/recurrence computation over an explicit integer range (`?...`).\n"
    + "- Output ONLY the single word `DEFER` if the problem involves polynomials (e.g. dividing by x+2), "
    + "continuous real/complex algebra, systems of equations without small integer bounds, geometry, trigonometry, "
    + "logarithms, calculus, or conceptual counting/probability (e.g. indistinguishable balls/boxes).\n"
)


def seed_for(uid, offset=0):
    return int.from_bytes(hashlib.sha256(f"s5bhyb:{uid}:{offset}".encode()).digest()[:4], "big") % 2**31


def _run_unified_parc(client, uid, q, prefix, allow_defer=False, offset_base=10):
    mem = "\n" + retrieve_memory(q) if retrieve_memory(q) else ""
    prompt = (HYBRID_PROMPT if allow_defer else BASE_PROMPT) + mem + "\nProblem:\n" + q + "\n/no_think"
    gram = HYBRID_PARC_GBNF if allow_defer else UNIFIED_ONLY_GBNF
    d1 = client.draw(uid, f"parc_{prefix}_1", [dict(role="user", content=prompt)], 256,
                     seed=seed_for(uid, offset_base), grammar=gram)
    vis1 = (d1.get("visible") or "").strip()
    if allow_defer and vis1.upper().startswith("DEFER"):
        return dict(answer="", draws=[d1], program="", mode="defer", error="",
                    gate_pass=False, cpu_s=0.0, repaired=False)
    p1 = extract_model(vis1)
    ev1 = assess_parc(p1, q)
    draws = [d1]
    best = ev1
    cpu_s = ev1["cpu_s"]
    repaired = False
    if ev1["issues"] and PARC_CAP - d1["generated"] >= 64:
        notes = " ".join(ev1["issues"])
        val_info = f" (solver returned {ev1['res']['answer']})" if ev1["res"]["answer"] else ""
        m2 = [dict(role="user", content=(
            (HYBRID_PROMPT if allow_defer else BASE_PROMPT) + mem + "\nProblem:\n" + q
            + f"\nPrevious model: MODEL: {p1[:360]}{val_info}"
            + f"\nCEGAR Verifier: {notes}\n"
            + ("Fix the exact error/missing constraint, OR output DEFER if this problem cannot be modeled cleanly in PARC-IR.\n/no_think"
               if allow_defer else
               "Fix the exact conflict or missing constraint/domain. Output ONE corrected line: MODEL: ...\n/no_think")
        ))]
        d2 = client.draw(uid, f"parc_{prefix}_2", m2, PARC_CAP - d1["generated"],
                         seed=seed_for(uid, offset_base + 1), grammar=gram)
        draws.append(d2)
        vis2 = (d2.get("visible") or "").strip()
        if allow_defer and vis2.upper().startswith("DEFER"):
            return dict(answer="", draws=draws, program="", mode="defer_after_cegar", error="",
                        gate_pass=False, cpu_s=cpu_s, repaired=False)
        p2 = extract_model(vis2)
        ev2 = assess_parc(p2, q)
        cpu_s += ev2["cpu_s"]
        if ev2["penalty"] < best["penalty"]:
            best = ev2
            repaired = True
    # Strict semantic gate: clean execution + zero strong issues + zero unreferenced problem integers
    # AND must actually use finite_csp or nt_loop (not broken constant-folding on symbolic polynomial/geometry problems!)
    symbolic_cue = bool(re.search(
        r"(\\frac|\\sqrt|\\sin|\\cos|\\tan|\\angle|\\triangle|\\log|divided\s+by\s+\$?[a-z]\s*[+-])", q, re.I
    ))
    gate_ok = (best["penalty"] == [0, 0, 0] and bool(best["res"]["answer"])
               and best["res"].get("mode") in ("finite_csp", "nt_loop")
               and not (symbolic_cue and best["res"].get("mode") == "nt_loop"))
    return dict(
        answer=best["res"]["answer"], draws=draws, program=best["program"],
        mode=best["res"].get("mode", "none"), error=best["res"].get("error", ""),
        gate_pass=gate_ok, cpu_s=cpu_s, repaired=repaired,
    )


def lock(root=ROOT, split="test", save=False):
    files = ["stage5/hybrid.py", "stage5/hybrid_data.py", "stage5/ir.py", "stage5/parc.py",
             "stage4b/contest.py", f"data/stage5b/{split}_public.json", f"data/stage5b/{split}_key.json"]
    state = {f: digest(Path(f)) for f in files}
    path = root / f"{split}-freeze.json"
    if save:
        root.mkdir(parents=True, exist_ok=True)
        if path.exists():
            raise FileExistsError(path)
        atomic_json(path, dict(utc=datetime.now(timezone.utc).isoformat(), hashes=state))
    elif read_json(path)["hashes"] != state:
        raise ValueError(f"Stage 5B Hybrid freeze mismatch ({split})")


def run_nt(split="test", root=ROOT, offline=False):
    if (root / f"{split}-freeze.json").exists():
        lock(root, split)
    pub = read_json(DATA / f"{split}_public.json")
    client = GrammarClient(root / f"{split}-nt.jsonl", context=8192, offline=offline)
    out = {}
    for idx, (uid, q) in enumerate(pub.items()):
        d2048 = client.draw(uid, "direct2048", ask(q, native=False), 2048, seed=seed_for(uid, 0))
        p_only = _run_unified_parc(client, uid, q, "only", allow_defer=False, offset_base=10)
        p_hyb = _run_unified_parc(client, uid, q, "hyb", allow_defer=True, offset_base=10)
        out[uid] = dict(
            direct2048=dict(answer=d2048["answer"], draws=[d2048], route=d2048["route"], cpu_s=0.0),
            parc_only=p_only,
            hyb_stage1=p_hyb,
        )
        if not offline and ((idx + 1) % 4 == 0 or idx + 1 == len(pub)):
            print(f"s5b_{split}_nt {idx + 1}/{len(pub)}", flush=True)
    if client.used != set(client.rows):
        raise ValueError("Orphan draw in Stage 5B nt ledger")
    return out


def run_th(split="test", root=ROOT, offline=False):
    """Requires --thinking --think-budget 1536 (Two-Phase Budgeted Thinking: ckpt_only_2048)."""
    if (root / f"{split}-freeze.json").exists():
        lock(root, split)
    pub = read_json(DATA / f"{split}_public.json")
    client = GrammarClient(root / f"{split}-th.jsonl", context=8192, offline=offline)
    out = {}
    for idx, (uid, q) in enumerate(pub.items()):
        msg = [dict(role="user", content=CKPT_ONLY_PROMPT.format(q=q))]
        c = client.draw(uid, "ckpt_think_2048", msg, 2048, seed=seed_for(uid, 100), native=True)
        out[uid] = dict(ckpt_think_2048=dict(answer=c["answer"], draws=[c], route=c["route"], cpu_s=0.0))
        if not offline and ((idx + 1) % 4 == 0 or idx + 1 == len(pub)):
            print(f"s5b_{split}_th {idx + 1}/{len(pub)}", flush=True)
    if client.used != set(client.rows):
        raise ValueError("Orphan draw in Stage 5B th ledger")
    return out


def audit(split="test", root=ROOT, save=False, verify_hw=False):
    if (root / f"{split}-freeze.json").exists():
        lock(root, split)
    nt = run_nt(split, root, offline=True)
    th = run_th(split, root, offline=True) if (root / f"{split}-th.jsonl").exists() else {}
    keys = read_json(DATA / f"{split}_key.json")
    rows = []
    for uid, label in keys.items():
        arms = dict(direct2048=nt[uid]["direct2048"], parc_only=nt[uid]["parc_only"])
        if uid in th:
            ct = th[uid]["ckpt_think_2048"]
            arms["ckpt_think_2048"] = ct
            # Construct exact Unified PARC-Hybrid variants (Compile-or-Defer + CEGAR Gate):
            # 1) parc_hybrid_fast  : escalates to direct2048 (/no_think, single server, fast)
            # 2) parc_hybrid_think : escalates to ckpt_think_2048 (--think-budget 1536)
            s1 = nt[uid]["hyb_stage1"]
            d2 = nt[uid]["direct2048"]
            if s1["gate_pass"]:
                arms["parc_hybrid_fast"] = dict(
                    answer=s1["answer"], draws=list(s1["draws"]),
                    route=f"parc_{s1['mode']}", cpu_s=s1["cpu_s"],
                )
                arms["parc_hybrid_think"] = dict(
                    answer=s1["answer"], draws=list(s1["draws"]),
                    route=f"parc_{s1['mode']}", cpu_s=s1["cpu_s"],
                )
            else:
                arms["parc_hybrid_fast"] = dict(
                    answer=d2["answer"], draws=list(s1["draws"]) + list(d2["draws"]),
                    route=f"escalate_{s1['mode']}", cpu_s=s1["cpu_s"],
                )
                arms["parc_hybrid_think"] = dict(
                    answer=ct["answer"], draws=list(s1["draws"]) + list(ct["draws"]),
                    route=f"escalate_{s1['mode']}", cpu_s=s1["cpu_s"],
                )
        for m, rec in arms.items():
            ds = rec["draws"]
            rows.append(dict(
                uid=uid, group=label["group"], subgroup=label["subgroup"], method=m,
                answer=rec["answer"], correct=(rec["answer"] == label["answer"]),
                route=rec.get("route", rec.get("mode", "")),
                generated=sum(d["generated"] for d in ds),
                input=sum(d["prompt"] for d in ds),
                http_s=sum(d["seconds"] for d in ds),
                cpu_ms=rec.get("cpu_s", 0.0) * 1000,
                calls=len(ds), invalid=(not rec["answer"]),
                length_stops=sum(d["finish"] == "length" for d in ds),
            ))
    sections = {}
    for scope in ("all", "freeform_math", "exact_para"):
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
                http_s=st.mean(r["http_s"] for r in rs), cpu_ms=st.mean(r["cpu_ms"] for r in rs),
                routes=dict(Counter(r["route"] for r in rs)),
            )
        contrasts = {}
        for a, b in [
            ("parc_hybrid_fast", "direct2048"), ("parc_hybrid_fast", "parc_only"),
            ("parc_hybrid_fast", "ckpt_think_2048"), ("parc_hybrid_think", "direct2048"),
            ("parc_hybrid_think", "parc_only"), ("parc_hybrid_think", "ckpt_think_2048"),
            ("parc_hybrid_fast", "parc_hybrid_think"), ("ckpt_think_2048", "direct2048"),
            ("parc_only", "direct2048"),
        ]:
            if a in by_m and b in by_m:
                contrasts[f"{a}-{b}"] = paired_stats(by_m[a], by_m[b])
        sections[scope] = dict(metrics=metrics, contrasts=contrasts)

    out = dict(split=split, sections=sections)
    if verify_hw:
        hw = {}
        if (root / f"{split}-nt-gpu" / "session.json").exists():
            hw["nt"] = verify_session(root / f"{split}-nt-gpu", root / f"{split}-nt.jsonl", native=False, ctx=8192)
        if (root / f"{split}-th-gpu" / "session.json").exists():
            hw["th"] = verify_session(root / f"{split}-th-gpu", root / f"{split}-th.jsonl", native=True, ctx=8192)
        out["hardware"] = hw
    if save:
        write_jsonl(root / f"{split}-scored.jsonl", rows)
        atomic_json(root / f"{split}-analysis.json", out)
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("action", choices=["freeze", "run-nt", "run-th", "audit"])
    p.add_argument("--split", default="test")
    p.add_argument("--root", type=Path, default=ROOT)
    p.add_argument("--save", action="store_true")
    p.add_argument("--verify-hw", action="store_true")
    args = p.parse_args()
    if args.action == "freeze":
        lock(args.root, args.split, save=True)
        print("Locked", args.root / f"{args.split}-freeze.json")
    elif args.action == "run-nt":
        run_nt(args.split, args.root, offline=False)
    elif args.action == "run-th":
        run_th(args.split, args.root, offline=False)
    elif args.action == "audit":
        res = audit(args.split, args.root, save=args.save, verify_hw=args.verify_hw)
        for scope, sec in res["sections"].items():
            print(f"\n=== STAGE 5B HYBRID :: {args.split.upper()} :: {scope.upper()} ===")
            for m, s in sec["metrics"].items():
                print(f"  {m:16s}: {s['correct']:2d}/{s['n']:2d} ({100*s['accuracy']:5.1f}%) | "
                      f"inv={s['invalid']:2d} len={s['length_stops']:2d} calls={s['calls']:.2f} "
                      f"out={s['generated']:6.1f} s={s['http_s']:5.2f} routes={s['routes']}")
            for cname, c in sec["contrasts"].items():
                print(f"    {cname:30s}: {100*c['delta']:+6.2f} pp (W={c['wins']:2d},L={c['losses']:2d}) "
                      f"95%=[{100*c['bootstrap95'][0]:+5.1f},{100*c['bootstrap95'][1]:+5.1f}] p={c['mcnemar_exact']:.3g} dTok={c['output_delta']:+7.1f}")
