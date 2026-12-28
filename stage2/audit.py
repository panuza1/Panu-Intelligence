"""Offline cryptographic freeze, draw-identity replay, and hardware verifier for Stage 2A & 2B."""
import argparse
from collections import Counter, defaultdict
from pathlib import Path
import time

from panu.benchmark import atomic_json, read_json
from panu.tasks import digest, read_jsonl
from stage2.data import DATA, load_split
from stage2.gpu import verify_session
from stage2.sandbox import run_sandbox
from stage2.cm_nsv import run_study as replay_2a, summarize as summarize_2a, lock as lock_2a
from stage2.pot_cm_nsv import (
    summarize as summarize_2b, lock as lock_2b, majority_vote,
    seed_for as seed_2b, COT_CAP, POT_CAP, POT_FIX_CAP, run_native_audit
)


def audit_stage2a(root=Path("evidence/stage2a"), save=False):
    lock_2a(root)
    rows = replay_2a(root, offline=True)
    sec = summarize_2a(rows, root=root, save=save)
    hw = verify_session(root / "gpu", root / "draws.jsonl", native=False, ctx=2048)
    if save:
        atomic_json(root / "hardware.json", hw)
    elif (root / "hardware.json").exists():
        if read_json(root / "hardware.json") != hw:
            raise ValueError("Stage 2A hardware mismatch")
    # Route & consensus diagnostics
    by_item = defaultdict(dict)
    for r in rows:
        by_item[(r["suite"], r["uid"])][r["method"]] = r
    diag = {}
    for suite in ("gsm", "fresh"):
        items = [ms for (s, _), ms in by_item.items() if s == suite]
        routes = Counter((ms["cm_nsv"]["route"], ms["cm_nsv"]["correct"], ms["cm_nsv_no_judge"]["correct"]) for ms in items)
        c1 = [ms for ms in items if ms["cm_nsv"]["route"] == "consensus_1"]
        diag[suite] = dict(
            n=len(items),
            consensus1_n=len(c1),
            consensus1_ok=sum(ms["cm_nsv"]["correct"] for ms in c1),
            oracle_cot_dp=sum(ms["sc3"]["correct"] or ms["dp_nsv"]["correct"] for ms in items),
            routes={f"{k[0]}|cm={int(k[1])}|nj={int(k[2])}": v for k, v in sorted(routes.items())},
        )
    return dict(sections=sec, hardware=hw, diagnostics=diag)


def replay_stage2b_exact(root=Path("evidence/stage2b"), split="s2b_test"):
    """Exact draw-identity replay for Study 2B (immune to PYTHONHASHSEED set ordering in SymPy error text)."""
    lock_2b(root, split)
    draws = read_jsonl(root / "draws.jsonl")
    by_key = {}
    for r in draws:
        k = (r["uid"], r["rep"], r["tag"], r["seed"], r["cap"])
        if k in by_key:
            raise ValueError(f"Duplicate draw {k}")
        by_key[k] = r
    items = load_split(split)
    rows = []
    used = set()
    for item in items:
        uid, rep = item.uid, 73

        def get(tag, cap, off):
            k = (uid, rep, tag, seed_2b(uid, rep, off), cap)
            used.add(k)
            return by_key[k]

        cot1 = get("cot", COT_CAP, 0)
        pot1 = get("pot", POT_CAP, 10)
        t0 = time.perf_counter()
        ex1 = run_sandbox(pot1["code"]) if pot1["code"] else dict(answer="", error="no code", ok=False)
        cpu1 = time.perf_counter() - t0
        pot_rep_draws = [pot1]
        pot_rep_ex = ex1
        cpu_rep = cpu1
        fix_key = (uid, rep, "pot_fix", seed_2b(uid, rep, 11), POT_FIX_CAP)
        if fix_key in by_key:
            pf = get("pot_fix", POT_FIX_CAP, 11)
            t1 = time.perf_counter()
            exf = run_sandbox(pf["code"]) if pf["code"] else dict(answer="", error="no code", ok=False)
            cpu_rep += time.perf_counter() - t1
            pot_rep_draws.append(pf)
            if exf["ok"]:
                pot_rep_ex = exf
        a_c1 = cot1["answer"]
        a_pot = pot_rep_ex["answer"]
        cot2 = get("cot", COT_CAP, 1)
        cot3 = get("cot", COT_CAP, 2)
        a_c2, a_c3 = cot2["answer"], cot3["answer"]

        cm_draws = [cot1, *pot_rep_draws]
        if a_c1 and a_pot and a_c1 == a_pot:
            cm_ans, cm_route = a_c1, "consensus_1"
        else:
            cm_draws.append(cot2)
            if a_c2 and a_pot and a_c2 == a_pot:
                cm_ans, cm_route = a_pot, "consensus_2_pot"
            elif a_c1 and a_c2 and a_c1 == a_c2:
                cm_ans, cm_route = a_c1, "cot2_majority"
            else:
                cm_draws.append(cot3)
                pool = [a for a in (a_pot, a_c1, a_c2, a_c3) if a]
                cm_ans = majority_vote(pool)
                cm_route = ("pot_failed_sc3" if not a_pot else
                            "cot_all_failed_pot" if not any((a_c1, a_c2, a_c3)) else
                            "consensus_3_pot" if (a_c3 and a_c3 == a_pot) else "vote_4")

        def pack(method, ans, ds, cpu_s=0.0, route=""):
            return dict(
                uid=uid, rep=rep, method=method, answer=ans, route=route,
                draws=[d["id"] for d in ds], calls=len(ds),
                prompt=sum(d["prompt"] for d in ds), generated=sum(d["generated"] for d in ds),
                http_s=sum(d["seconds"] for d in ds), cpu_s=cpu_s,
                length=any(d["finish"] == "length" for d in ds),
            )

        rows.extend([
            pack("cot_direct", a_c1, [cot1], route=cot1.get("route", "")),
            pack("cot_sc3", majority_vote([a_c1, a_c2, a_c3]), [cot1, cot2, cot3]),
            pack("pot1", ex1["answer"], [pot1], cpu_s=cpu1, route="ok" if ex1["ok"] else ex1["error"][:40]),
            pack("pot_repair", a_pot, pot_rep_draws, cpu_s=cpu_rep, route="ok" if pot_rep_ex["ok"] else pot_rep_ex["error"][:40]),
            pack("pot_cm_nsv", cm_ans, cm_draws, cpu_s=cpu_rep, route=cm_route),
        ])
    if used != set(by_key):
        raise ValueError(f"Orphan draws in Study 2B: {len(by_key) - len(used)}")
    return rows


def audit_stage2b(root=Path("evidence/stage2b"), save=False):
    rows = replay_stage2b_exact(root, "s2b_test")
    native_rows = run_native_audit(root, offline=True) if (root / "native.jsonl").exists() else None
    sec = summarize_2b(rows, "s2b_test", root=root, save=save, native_rows=native_rows)
    hw = dict(main=verify_session(root / "gpu", root / "draws.jsonl", native=False, ctx=2048))
    if native_rows is not None and (root / "native-gpu" / "session.json").exists():
        hw["native"] = verify_session(root / "native-gpu", root / "native.jsonl", native=True, ctx=2048)
    hw["total"] = dict(
        calls=sum(v["calls"] for v in hw.values()),
        input=sum(v["input"] for v in hw.values()),
        prefill=sum(v["prefill"] for v in hw.values()),
        output=sum(v["output"] for v in hw.values()),
        http_s=sum(v["http_s"] for v in hw.values()),
        wall_s=sum(v["wall_s"] for v in hw.values()),
        peak_MiB=max(v["peak_MiB"] for v in hw.values()),
        peak_C=max(v["peak_C"] for v in hw.values()),
    )
    if save:
        atomic_json(root / "hardware.json", hw)
    by_item = defaultdict(dict)
    for r in rows:
        by_item[r["uid"]][r["method"]] = r
    c1 = [ms for ms in by_item.values() if ms["pot_cm_nsv"]["route"] == "consensus_1"]
    c2 = [ms for ms in by_item.values() if ms["pot_cm_nsv"]["route"] == "consensus_2_pot"]
    oracle = sum(ms["cot_sc3"]["correct"] or ms["pot_repair"]["correct"] for ms in by_item.values())
    diag = dict(
        n=len(by_item),
        consensus1_n=len(c1), consensus1_ok=sum(ms["pot_cm_nsv"]["correct"] for ms in c1),
        consensus2_n=len(c2), consensus2_ok=sum(ms["pot_cm_nsv"]["correct"] for ms in c2),
        oracle_sc3_pot=oracle,
        routes=dict(Counter(ms["pot_cm_nsv"]["route"] for ms in by_item.values())),
    )
    return dict(sections=sec, hardware=hw, diagnostics=diag)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--save", action="store_true")
    p.add_argument("--only", choices=["2a", "2b", "both"], default="both")
    args = p.parse_args()
    if args.only in ("2a", "both"):
        r2a = audit_stage2a(save=args.save)
        print("Stage 2A verified! Diagnostics:", r2a["diagnostics"])
    if args.only in ("2b", "both"):
        r2b = audit_stage2b(save=args.save)
        print("Stage 2B verified! Diagnostics:", r2b["diagnostics"])
        if "audit" in r2b["sections"]:
            print("\n=== S2B AUDIT (20 items: 10 L4 + 10 L5) ===")
            for m, s in r2b["sections"]["audit"]["metrics"].items():
                print(f"  {m:14s}: {s['correct']:2d}/{s['n']:2d} ({100*s['accuracy']:5.1f}%) | "
                      f"inv={s['invalid']:2d} len={s['length']:2d} out={s['output']:6.1f} s={s['mean_s']:5.2f}")
            for cname, c in r2b["sections"]["audit"]["contrasts"].items():
                print(f"    {cname:24s}: {100*c['delta']:+6.2f} pp (W={c['wins']:2d},L={c['losses']:2d}) "
                      f"95%=[{100*c['bootstrap95'][0]:+5.1f},{100*c['bootstrap95'][1]:+5.1f}] p={c['mcnemar_exact']:.3g} dTok={c['output_delta']:+6.1f}")
