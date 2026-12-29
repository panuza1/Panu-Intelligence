"""Stage 5C: True Out-of-Distribution (OOD) Generalization & Industrial MILP Solver (HiGHS) Benchmark.

Tests the EXACT frozen Stage 5 PARC compiler (zero new prompt examples, zero new memory cards,
zero domain regex — UNIFIED_PARC_GBNF only!) on 30 brand-new problems across 3 completely UNSEEN families:
  1. graph_coloring : 5-vertex named graph proper 3-coloring counting & min-cost coloring (finite_csp)
  2. job_scheduling : Precedence-constrained integer task scheduling min-cost (finite_csp + linear MILP)
  3. nt_div_totient : Divisor-count / Euler-totient / sum-of-divisors / Fibonacci-binomial NT sums (nt_loop)

Also benchmarks PARC's interval-pruned B&B solver directly against SciPy's industrial HiGHS MILP solver
(`scipy.optimize.milp`) on linear integer optimization tasks from both s5_test (vendor_mincost) and s5c_ood (job_scheduling).
"""
import argparse
import ast
from collections import defaultdict
from datetime import datetime, timezone
import hashlib
from itertools import product
import json
import math
from pathlib import Path
import random
import statistics as st
import time

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp

from panu.benchmark import atomic_json, read_json
from panu.tasks import digest, write_jsonl
from stage2.gpu import verify_session
from stage3.client import ask
from stage5.grammar import UNIFIED_PARC_GBNF
from stage5.ir import _divisors, _fibmod, _totient, parse_finite, solve_finite
from stage5.parc import BASE_PROMPT, GrammarClient, PARC_CAP, assess_parc, extract_model, paired_stats

DATA = Path("data/stage5c")
ROOT = Path("evidence/stage5c/ood")


# ==============================================================================
# 1. Independently Generated Unseen OOD Problem Families (Zero Prompt Examples!)
# ==============================================================================

def make_graph_coloring(r):
    """OOD Family 1: 5-vertex proper 3-coloring counting or minimum-cost coloring."""
    verts = ["v1", "v2", "v3", "v4", "v5"]
    all_edges = [(i, j) for i in range(5) for j in range(i + 1, 5)]
    # Connected 5-vertex graph with 6-7 edges (guaranteed 3-colorable by skipping K4)
    while True:
        k = r.randint(5, 7)
        edges = sorted(r.sample(all_edges, k))
        # Ensure 3-colorable and non-trivial
        ban_color = r.randint(1, 3)
        mode = r.choice(["COUNT", "MIN"])
        weights = [r.randrange(2, 9) for _ in range(5)]
        valid = []
        for col in product((1, 2, 3), repeat=5):
            if col[0] == ban_color:
                continue
            if all(col[u] != col[v] for u, v in edges):
                valid.append(col)
        if 4 <= len(valid) <= 120:
            break
    edge_str = ", ".join(f"({verts[u]}, {verts[v]})" for u, v in edges)
    if mode == "COUNT":
        q = (f"A graph has 5 vertices v1, v2, v3, v4, v5 with undirected edges {edge_str}. "
             f"Assign each vertex an integer color from 1 to 3 inclusive such that adjacent vertices "
             f"have different colors and v1 != {ban_color}. "
             "How many valid proper colorings (v1, v2, v3, v4, v5) exist?")
        return q, str(len(valid)), "graph_coloring"
    else:
        ans = min(sum(w * c for w, c in zip(weights, col)) for col in valid)
        q = (f"A graph has 5 vertices v1, v2, v3, v4, v5 with undirected edges {edge_str}. "
             f"Assign each vertex an integer color from 1 to 3 inclusive such that adjacent vertices "
             f"have different colors and v1 != {ban_color}. "
             f"The coloring cost is {weights[0]}*v1 + {weights[1]}*v2 + {weights[2]}*v3 + {weights[3]}*v4 + {weights[4]}*v5. "
             "What is the minimum possible coloring cost?")
        return q, str(ans), "graph_coloring"


def make_job_scheduling(r):
    """OOD Family 2: Precedence-constrained integer task scheduling (pure linear MILP!)."""
    # 4 jobs t1..t4 with integer start times in [0, H], durations d1..d4, precedence DAG + deadline
    while True:
        H = r.randint(7, 10)
        d = [r.randint(1, 3) for _ in range(4)]
        w = [r.randint(2, 9) for _ in range(4)]
        min_sum = r.randint(8, 16)
        # DAG precedence: t1+d1 <= t2, t1+d1 <= t3, t2+d2 <= t4, t3+d3 <= t4
        feasible = []
        for t1, t2, t3, t4 in product(range(H + 1), repeat=4):
            if t1 + d[0] <= t2 and t1 + d[0] <= t3 and t2 + d[1] <= t4 and t3 + d[2] <= t4:
                if t1 + t2 + t3 + t4 >= min_sum:
                    feasible.append((t1, t2, t3, t4))
        if len(feasible) >= 5:
            break
    ans = min(w[0]*a + w[1]*b + w[2]*c + w[3]*e for a, b, c, e in feasible)
    q = (f"Schedule four jobs with integer start times t1, t2, t3, t4 each from 0 to {H} inclusive. "
         f"Job 1 takes {d[0]} hours and must finish before Job 2 and Job 3 start (t1 + {d[0]} <= t2 and t1 + {d[0]} <= t3). "
         f"Job 2 takes {d[1]} hours and Job 3 takes {d[2]} hours, and both must finish before Job 4 starts "
         f"(t2 + {d[1]} <= t4 and t3 + {d[2]} <= t4). "
         f"Also require t1 + t2 + t3 + t4 >= {min_sum}. "
         f"What is the minimum possible weighted start cost {w[0]}*t1 + {w[1]}*t2 + {w[2]}*t3 + {w[3]}*t4?")
    return q, str(ans), "job_scheduling"


def make_nt_div_totient(r):
    """OOD Family 3: Unseen NT functions (totient, numdiv, sumdiv, fibmod, comb, lcm) with ZERO prompt examples."""
    kind = r.randrange(3)
    if kind == 0:
        A, B = r.randint(10, 60), r.randint(180, 450)
        k = r.choice([4, 6, 8])
        ans = sum(_totient(n) for n in range(A, B + 1) if len(_divisors(n)) == k)
        q = (f"Compute the sum of Euler's totient function phi(n) over all integers n from {A} to {B} inclusive "
             f"that have exactly {k} positive divisors.")
        return q, str(ans), "nt_div_totient"
    elif kind == 1:
        A, B = r.randint(15, 50), r.randint(120, 320)
        m = r.choice([5, 6, 7, 8])
        rem = r.randrange(1, m)
        ans = sum(sum(_divisors(n)) for n in range(A, B + 1) if n % m == rem)
        q = (f"For each positive integer n, let sigma(n) denote the sum of all positive divisors of n. "
             f"Find the sum of sigma(n) over all integers n from {A} to {B} inclusive with n = {rem} (mod {m}).")
        return q, str(ans), "nt_div_totient"
    else:
        n_fib = r.randint(500, 50000)
        mod = r.choice([97, 101, 127, 257, 997, 1000])
        nc = r.randint(12, 22)
        kc = r.randint(4, 8)
        ans = (_fibmod(n_fib, mod) + math.comb(nc, kc)) % mod
        q = (f"Let F_n be the Fibonacci sequence with F_0 = 0, F_1 = 1, and F_n = F_{{n-1}} + F_{{n-2}}. "
             f"Find the remainder when F_{n_fib} + C({nc}, {kc}) is divided by {mod}, "
             f"where C({nc}, {kc}) is the binomial coefficient.")
        return q, str(ans), "nt_div_totient"


def build_all():
    rng = random.Random(550303)
    pub, key = {}, {}
    makers = [make_graph_coloring, make_job_scheduling, make_nt_div_totient]
    for fam_idx, fn in enumerate(makers):
        for i in range(10):
            q, ans, gname = fn(rng)
            uid = f"s5cood-{fam_idx}-{i:02d}"
            pub[uid] = q
            key[uid] = dict(answer=ans, group=gname)
    uids = list(pub)
    rng.shuffle(uids)
    pub = {u: pub[u] for u in uids}
    DATA.mkdir(parents=True, exist_ok=True)
    atomic_json(DATA / "ood_public.json", pub)
    atomic_json(DATA / "ood_key.json", key)
    manifest = dict(
        ood_n=len(pub),
        digests=dict(ood_public=digest(DATA / "ood_public.json"), ood_key=digest(DATA / "ood_key.json")),
    )
    atomic_json(DATA / "manifest.json", manifest)
    return manifest


# ==============================================================================
# 2. Industrial Conventional Solver (SciPy HiGHS MILP) Cross-Benchmark
# ==============================================================================

def _linear_coeffs(tree, var_index):
    """Extract (coeffs_vector, constant) from an AST expression, or raise ValueError if nonlinear."""
    n = len(var_index)
    if isinstance(tree, ast.Constant) and isinstance(tree.value, int):
        return [0.0] * n, float(tree.value)
    if isinstance(tree, ast.Name):
        vec = [0.0] * n
        vec[var_index[tree.id]] = 1.0
        return vec, 0.0
    if isinstance(tree, ast.UnaryOp):
        v, c = _linear_coeffs(tree.operand, var_index)
        if isinstance(tree.op, ast.USub):
            return [-x for x in v], -c
        return v, c
    if isinstance(tree, ast.BinOp):
        lv, lc = _linear_coeffs(tree.left, var_index)
        rv, rc = _linear_coeffs(tree.right, var_index)
        if isinstance(tree.op, ast.Add):
            return [a + b for a, b in zip(lv, rv)], lc + rc
        if isinstance(tree.op, ast.Sub):
            return [a - b for a, b in zip(lv, rv)], lc - rc
        if isinstance(tree.op, ast.Mult):
            if all(x == 0 for x in lv):
                return [lc * b for b in rv], lc * rc
            if all(x == 0 for x in rv):
                return [rc * a for a in lv], lc * rc
    raise ValueError("nonlinear expression")


def solve_with_highs_milp(program):
    """Solve any linear MIN/MAX finite_csp PARC-IR model via SciPy HiGHS MILP."""
    t0 = time.perf_counter()
    domains, constraints, _, mode, target, _ = parse_finite(program)
    if mode not in ("MIN", "MAX") or target is None:
        raise ValueError("HiGHS MILP benchmark applies to linear MIN/MAX models")
    names = sorted(domains)
    vidx = {k: i for i, k in enumerate(names)}
    c_vec, c_const = _linear_coeffs(target, vidx)
    sign = 1.0 if mode == "MIN" else -1.0
    c = np.array([sign * x for x in c_vec], dtype=float)
    lb = np.array([domains[k][0] for k in names], dtype=float)
    ub = np.array([domains[k][1] for k in names], dtype=float)
    rows, lows, highs = [], [], []
    for a, op, b in constraints:
        av, ac = _linear_coeffs(a, vidx)
        bv, bc = _linear_coeffs(b, vidx)
        # (a - b) op 0  <=>  sum (av - bv) x op (bc - ac)
        vec = [x - y for x, y in zip(av, bv)]
        rhs = bc - ac
        if op in ("=", "=="):
            rows.append(vec); lows.append(rhs); highs.append(rhs)
        elif op == "<=":
            rows.append(vec); lows.append(-np.inf); highs.append(rhs)
        elif op == ">=":
            rows.append(vec); lows.append(rhs); highs.append(np.inf)
        elif op == "<":
            rows.append(vec); lows.append(-np.inf); highs.append(rhs - 1.0)
        elif op == ">":
            rows.append(vec); lows.append(rhs + 1.0); highs.append(np.inf)
        else:
            raise ValueError(f"MILP does not directly represent {op} without Big-M")
    lc = LinearConstraint(np.array(rows, dtype=float), np.array(lows, dtype=float), np.array(highs, dtype=float))
    res = milp(c=c, integrality=np.ones(len(names)), bounds=Bounds(lb, ub), constraints=lc)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    if not res.success:
        return dict(answer="", error=res.message, cpu_ms=elapsed_ms)
    val = int(round(sign * float(res.fun) + c_const))
    return dict(answer=str(val), error="", cpu_ms=elapsed_ms)


def benchmark_highs_vs_parc(programs):
    """Compare PARC interval-pruned B&B vs SciPy HiGHS MILP on exact agreement and CPU latency."""
    rows = []
    for uid, prog in programs:
        t0 = time.perf_counter()
        p_res = solve_finite(prog, prune=True)
        p_ms = (time.perf_counter() - t0) * 1000.0
        h_res = solve_with_highs_milp(prog)
        rows.append(dict(
            uid=uid, parc_ans=p_res["answer"], highs_ans=h_res["answer"],
            match=(p_res["answer"] == h_res["answer"] and bool(p_res["answer"])),
            parc_ms=p_ms, highs_ms=h_res["cpu_ms"],
        ))
    return dict(
        n=len(rows),
        exact_matches=sum(r["match"] for r in rows),
        parc_mean_ms=st.mean(r["parc_ms"] for r in rows) if rows else 0.0,
        highs_mean_ms=st.mean(r["highs_ms"] for r in rows) if rows else 0.0,
        rows=rows,
    )


# ==============================================================================
# 3. Zero-Shot Frozen-PARC OOD Runner & Auditor
# ==============================================================================

def seed_for(uid, offset=0):
    return int.from_bytes(hashlib.sha256(f"s5cood:{uid}:{offset}".encode()).digest()[:4], "big") % 2**31


def _run_ood_arm(client, uid, q, prefix, use_grammar=True, use_cegar=True):
    # Strictly frozen BASE_PROMPT, ZERO OOD examples, ZERO memory cards, UNIFIED_PARC_GBNF only!
    gram = UNIFIED_PARC_GBNF if use_grammar else None
    m1 = [dict(role="user", content=BASE_PROMPT + "\nProblem:\n" + q + "\n/no_think")]
    d1 = client.draw(uid, f"parc_{prefix}_1", m1, 256, seed=seed_for(uid, 10), grammar=gram)
    p1 = extract_model(d1["visible"])
    ev1 = assess_parc(p1, q)
    draws = [d1]
    best = ev1
    cpu_s = ev1["cpu_s"]
    repaired = False
    if use_cegar and ev1["issues"] and PARC_CAP - d1["generated"] >= 64:
        notes = " ".join(ev1["issues"])
        val_info = f" (solver returned {ev1['res']['answer']})" if ev1["res"]["answer"] else ""
        m2 = [dict(role="user", content=(
            BASE_PROMPT + "\nProblem:\n" + q
            + f"\nPrevious model: MODEL: {p1[:360]}{val_info}"
            + f"\nCEGAR Verifier: {notes}\n"
            + "Fix the exact conflict or missing constraint/domain. Output ONE corrected line: MODEL: ...\n/no_think"
        ))]
        d2 = client.draw(uid, f"parc_{prefix}_2", m2, PARC_CAP - d1["generated"],
                         seed=seed_for(uid, 11), grammar=gram)
        draws.append(d2)
        p2 = extract_model(d2["visible"])
        ev2 = assess_parc(p2, q)
        cpu_s += ev2["cpu_s"]
        if ev2["penalty"] < best["penalty"]:
            best = ev2
            repaired = True
    err = best["res"].get("error", "")
    syn_ok = (not err) or (err in ("no feasible solution found", "node budget exceeded"))
    return dict(
        answer=best["res"]["answer"], draws=draws, program=best["program"],
        mode=best["res"].get("mode", "none"), error=err, syntax_valid=syn_ok,
        cpu_s=cpu_s, repaired=repaired, pass1_answer=ev1["res"]["answer"],
    )


def lock(root=ROOT, save=False):
    files = ["stage5/ood.py", "stage5/ir.py", "stage5/grammar.py", "stage5/parc.py",
             "data/stage5c/ood_public.json", "data/stage5c/ood_key.json"]
    state = {f: digest(Path(f)) for f in files}
    path = root / "ood-freeze.json"
    if save:
        root.mkdir(parents=True, exist_ok=True)
        if path.exists():
            raise FileExistsError(path)
        atomic_json(path, dict(utc=datetime.now(timezone.utc).isoformat(), hashes=state))
    elif read_json(path)["hashes"] != state:
        raise ValueError("Stage 5C OOD freeze mismatch")


def run_nt(root=ROOT, offline=False):
    if (root / "ood-freeze.json").exists():
        lock(root)
    pub = read_json(DATA / "ood_public.json")
    client = GrammarClient(root / "ood-nt.jsonl", context=8192, offline=offline)
    out = {}
    for idx, (uid, q) in enumerate(pub.items()):
        d1024 = client.draw(uid, "direct1024", ask(q, native=False), 1024, seed=seed_for(uid, 0))
        p_raw = _run_ood_arm(client, uid, q, "raw", use_grammar=False, use_cegar=False)
        p_gbnf = _run_ood_arm(client, uid, q, "gbnf", use_grammar=True, use_cegar=False)
        p_cegar = _run_ood_arm(client, uid, q, "cegar", use_grammar=True, use_cegar=True)
        out[uid] = dict(
            direct1024=dict(answer=d1024["answer"], draws=[d1024], mode="direct", cpu_s=0.0, syntax_valid=bool(d1024["answer"])),
            parc_raw_ood=p_raw,
            parc_gbnf_ood=p_gbnf,
            parc_cegar_ood=p_cegar,
        )
        if not offline and ((idx + 1) % 5 == 0 or idx + 1 == len(pub)):
            print(f"s5c_ood_nt {idx + 1}/{len(pub)}", flush=True)
    if client.used != set(client.rows):
        raise ValueError("Orphan draw in Stage 5C OOD ledger")
    return out


def audit(root=ROOT, save=False, verify_hw=False):
    if (root / "ood-freeze.json").exists():
        lock(root)
    nt = run_nt(root, offline=True)
    keys = read_json(DATA / "ood_key.json")
    rows = []
    linear_progs = []
    for uid, label in keys.items():
        for m, rec in nt[uid].items():
            ds = rec["draws"]
            ok = (rec["answer"] == label["answer"])
            p1_ok = (rec.get("pass1_answer", "") == label["answer"])
            if m == "parc_cegar_ood" and label["group"] == "job_scheduling" and ok and rec.get("program"):
                linear_progs.append((uid, rec["program"]))
            rows.append(dict(
                uid=uid, group=label["group"], method=m, answer=rec["answer"], correct=ok,
                syntax_valid=bool(rec.get("syntax_valid", bool(rec["answer"]))),
                mode=rec.get("mode", ""), error=rec.get("error", ""),
                repaired=rec.get("repaired", False),
                cegar_recovered=(rec.get("repaired", False) and ok and not p1_ok),
                cegar_regressed=(rec.get("repaired", False) and not ok and p1_ok),
                generated=sum(d["generated"] for d in ds),
                input=sum(d["prompt"] for d in ds),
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
            syntax_valid=sum(r["syntax_valid"] for r in rs), executed_ok=sum(not r["invalid"] for r in rs),
            calls=st.mean(r["calls"] for r in rs), generated=st.mean(r["generated"] for r in rs),
            http_s=st.mean(r["http_s"] for r in rs), cpu_ms=st.mean(r["cpu_ms"] for r in rs),
            repaired=sum(r["repaired"] for r in rs),
            cegar_recovered=sum(r["cegar_recovered"] for r in rs),
            cegar_regressed=sum(r["cegar_regressed"] for r in rs),
        )
    contrasts = {}
    for a, b in [
        ("parc_cegar_ood", "direct1024"), ("parc_cegar_ood", "parc_raw_ood"),
        ("parc_cegar_ood", "parc_gbnf_ood"), ("parc_gbnf_ood", "parc_raw_ood"),
    ]:
        contrasts[f"{a}-{b}"] = paired_stats(by_m[a], by_m[b])
    by_fam = defaultdict(lambda: defaultdict(list))
    for r in rows:
        by_fam[r["group"]][r["method"]].append(r)
    families = {fam: {m: f"{sum(r['correct'] for r in rs)}/{len(rs)}" for m, rs in ms.items()}
                for fam, ms in sorted(by_fam.items())}
    # Also include s5_test vendor_mincost linear MILPs in HiGHS comparison!
    s5_progs = []
    if Path("evidence/stage5/parc/test-nt.jsonl").exists():
        s5_raw = {}
        for ln in Path("evidence/stage5/parc/test-nt.jsonl").open(encoding="utf-8"):
            r = json.loads(ln)
            s5_raw[(r["uid"], r["tag"])] = r
        for ln in Path("evidence/stage5/parc/test-scored.jsonl").open(encoding="utf-8"):
            r = json.loads(ln)
            if r["method"] == "parc_full" and r["group"] == "vendor_mincost" and r["correct"]:
                row = s5_raw.get((r["uid"], "parc_full_2"), s5_raw[(r["uid"], "parc_full_1")])
                s5_progs.append((r["uid"], extract_model(row["visible"])))
    highs_bench = benchmark_highs_vs_parc(s5_progs + linear_progs)
    out = dict(metrics=metrics, contrasts=contrasts, families=families, highs_vs_parc=highs_bench)
    if verify_hw and (root / "ood-nt-gpu" / "session.json").exists():
        out["hardware"] = verify_session(root / "ood-nt-gpu", root / "ood-nt.jsonl", native=False, ctx=8192)
    if save:
        write_jsonl(root / "ood-scored.jsonl", rows)
        atomic_json(root / "ood-analysis.json", out)
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("action", choices=["build", "freeze", "run-nt", "audit", "highs-check"])
    p.add_argument("--root", type=Path, default=ROOT)
    p.add_argument("--save", action="store_true")
    p.add_argument("--verify-hw", action="store_true")
    args = p.parse_args()
    if args.action == "build":
        print(json.dumps(build_all(), indent=2))
    elif args.action == "freeze":
        lock(args.root, save=True)
        print("Locked", args.root / "ood-freeze.json")
    elif args.action == "run-nt":
        run_nt(args.root, offline=False)
    elif args.action == "highs-check":
        # Quick standalone HiGHS vs PARC check on s5_test vendor_mincost
        s5_raw = {}
        for ln in Path("evidence/stage5/parc/test-nt.jsonl").open(encoding="utf-8"):
            r = json.loads(ln); s5_raw[(r["uid"], r["tag"])] = r
        progs = []
        for ln in Path("evidence/stage5/parc/test-scored.jsonl").open(encoding="utf-8"):
            r = json.loads(ln)
            if r["method"] == "parc_full" and r["group"] == "vendor_mincost" and r["correct"]:
                row = s5_raw.get((r["uid"], "parc_full_2"), s5_raw[(r["uid"], "parc_full_1")])
                progs.append((r["uid"], extract_model(row["visible"])))
        print(json.dumps(benchmark_highs_vs_parc(progs), indent=2))
    elif args.action == "audit":
        res = audit(args.root, save=args.save, verify_hw=args.verify_hw)
        print("\n=== STAGE 5C :: ZERO-SHOT OOD GENERALIZATION (3 UNSEEN FAMILIES, n=30) ===")
        for m, s in res["metrics"].items():
            print(f"  {m:16s}: {s['correct']:2d}/{s['n']:2d} ({100*s['accuracy']:5.1f}%) | "
                  f"syn={s['syntax_valid']:2d} exec={s['executed_ok']:2d} rep={s['repaired']:2d}(+{s['cegar_recovered']}/-{s['cegar_regressed']}) | "
                  f"out={s['generated']:6.1f} s={s['http_s']:5.2f} cpu={s['cpu_ms']:4.1f}ms")
        for cname, c in res["contrasts"].items():
            print(f"    {cname:30s}: {100*c['delta']:+6.2f} pp (W={c['wins']:2d},L={c['losses']:2d}) "
                  f"95%=[{100*c['bootstrap95'][0]:+5.1f},{100*c['bootstrap95'][1]:+5.1f}] p={c['mcnemar_exact']:.3g}")
        print("\n  By unseen OOD family:")
        for fam, ms in res["families"].items():
            print(f"    {fam:16s}: {ms}")
        hb = res["highs_vs_parc"]
        print(f"\n  HiGHS MILP vs PARC B&B: {hb['exact_matches']}/{hb['n']} exact match | "
              f"PARC={hb['parc_mean_ms']:.2f}ms vs HiGHS={hb['highs_mean_ms']:.2f}ms")
