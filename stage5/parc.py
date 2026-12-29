"""Stage 5: Panu Adaptive Reasoning Compiler (PARC) — Grammar-Constrained Compilation,
Automatic Solver Selection, UNSAT-Core/Counterexample-Guided Semantic Repair (CEGAR),
and Cross-Task Experience Memory (Zero Weight Updates).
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
import time
from urllib.request import Request, urlopen

from panu.benchmark import atomic_json, read_json, _append, _resume_rows
from panu.tasks import digest, write_jsonl
from semantics.gpu import URL, MODEL
from stage2.gpu import verify_session
from stage2.sandbox import read_math_response
from stage3.client import ask
from stage4b.fds_repair import FINITE_PROMPT as FDS_PROMPT, assess_finite as fds_assess, extract_model as fds_extract
from stage5.data import DATA
from stage5.grammar import FINITE_CSP_GBNF, NT_LOOP_GBNF, UNIFIED_PARC_GBNF
from stage5.ir import execute_parc, solve_finite

ROOT = Path("evidence/stage5/parc")
PARC_CAP = 512

BASE_PROMPT = """Compile the mathematical problem into ONE line of PARC-IR for an exact solver.
Start with `MODEL: ` followed by EITHER:
(A) Finite-Domain CSP (for counting/min/max over small integer variables):
  MODEL: VAR a lo hi; VAR b lo hi; constraint1; constraint2; AGGREGATE
  - Every variable MUST state BOTH lower and upper bounds (e.g. VAR a 0 6).
  - Constraints use =, !=, <=, >=, <, >, +, -, *, ^ (0..4), % (use % never 'mod'), or ALLDIFF(a,b,c,d).
  - Aggregate is COUNT, MIN expr, MAX expr, or SUM expr.
(B) Exact Number-Theory / Modular / Loop / Recurrence expression:
  MODEL: ?expr   (or   MODEL: var1=expr1; ?expr)
  - Functions: sum_i(n, lo, hi, expr), count_i(n, lo, hi, cond), prod_i, min_i, max_i, modpow(a,b,m), modinv(a,m), crt(r1,m1,r2,m2), recmod2(a0,a1,c1,c2,c0,n,m), isprime(n), numdiv(n), sumdiv(n), totient(n), fibmod(n,m), gcd(a,b), lcm(a,b), comb(n,k), fact(n).
  - For conditional sums in sum_i, multiply by boolean condition: sum_i(n, 1, 100, (n%5==1 and gcd(n,3)==1)*n).
Examples:
1) Choose x, y from 0 to 6 with x+y=7 and (3*x+2*y)%4=1. Count pairs.
MODEL: VAR x 0 6; VAR y 0 6; x+y=7; (3*x+2*y)%4=1; COUNT
2) Assign distinct a, b, c from 1 to 5 with a!=2, b<c. Minimize 3*a+2*b+c.
MODEL: VAR a 1 5; VAR b 1 5; VAR c 1 5; ALLDIFF(a,b,c); a!=2; b<c; MIN 3*a+2*b+c
3) Sum integers n in 1..500 with n=2 (mod 7) and gcd(n,3)=1.
MODEL: ?sum_i(n, 1, 500, (n%7==2 and gcd(n,3)==1)*n)
4) How many primes p between 10 and 200 satisfy p=1 (mod 4)?
MODEL: ?count_i(p, 10, 200, isprime(p) and p%4==1)
5) Let x = 7^500 mod 97 and y = inverse of 5 mod 97. Find (x+y) mod 97.
MODEL: ?(modpow(7, 500, 97) + modinv(5, 97)) % 97
6) Sequence a_0=1, a_1=3, a_k=(2*a_{k-1}+5*a_{k-2}+1) mod 37. Find a_100000.
MODEL: ?recmod2(1, 3, 2, 5, 1, 100000, 37)
Output ONLY the single `MODEL: ...` line. Do not solve manually.
"""

# Label-free Cross-Task Experience Memory (distilled strictly from prior dev & Stage 4B-2 error taxonomy; zero test data!)
EXPERIENCE_MEMORY = [
    ("mod_op", r"\b(modulo|mod\b|remainder)\b",
     "MEM: Always write `(expr)%m=r` with `%` (never the word `mod`); wrap sums in parentheses before `%`."),
    ("zero_lo", r"\b(from\s+0\s+up\s+to|from\s+zero\s+to)\b",
     "MEM: When variables range from 0 up to L1, L2, L3, L4, EVERY variable starts at 0: `VAR a 0 L1; VAR b 0 L2; ...`."),
    ("count_vs_weight", r"\b(exactly\s+\d+\s+batches|usable\s+samples|minimum\s+possible\s+total\s+cost)\b",
     "MEM: Distinguish UNWEIGHTED total count (`a+b+c+d=N`) from WEIGHTED sample constraint (`w1*a+w2*b+w3*c+w4*d>=R`) and objective (`MIN p1*a+...`)."),
    ("distinct_alldiff", r"\bdistinct\b",
     "MEM: For pairwise distinct variables use `ALLDIFF(a,b,c,d)`."),
    ("nt_recurrence", r"\b(a_0|a_1|a_\{?k)\b",
     "MEM: For sequences a_k=(c1*a_{k-1}+c2*a_{k-2}+c0) mod m use `?recmod2(a0, a1, c1, c2, c0, N, m)`."),
    ("nt_modpow_inv", r"\b(modular\s+inverse|divided\s+by\s+the\s+prime)\b",
     "MEM: Use `modpow(base, exp, m)` for large powers mod m (NEVER `^` for huge exponents) and `modinv(a, m)` for modular inverse, e.g. `?(modpow(b,e,m)+modinv(a,m))%m`."),
    ("nt_count_primes", r"\b(how\s+many\s+prime|count\b.*prime)\b",
     "MEM: To COUNT primes use `?count_i(p, A, B, isprime(p) and p%m==r)` (NEVER `sum_i(...)*p`)."),
]


def retrieve_memory(question):
    notes = [msg for _, pat, msg in EXPERIENCE_MEMORY if re.search(pat, question, re.I)]
    return " ".join(notes[:3])


def select_grammar(question):
    """Automatic zero-training grammar selector from public mathematical syntax cues."""
    if re.search(r"\b(a_0|a_1|a_\{?k|prime\s+numbers|modular\s+inverse|gcd\(|divided\s+by\s+the\s+prime)\b", question, re.I):
        return "nt_loop", NT_LOOP_GBNF
    if re.search(r"\b(four\s+suppliers|four\s+switches|vendors\s+A|workloads\s+a,\s*b,\s*c,\s*d|four\s+distinct\s+integers)\b", question, re.I):
        return "finite_csp", FINITE_CSP_GBNF
    return "unified", UNIFIED_PARC_GBNF


def post(route, data):
    req = Request(URL.removesuffix("/v1") + route, data=json.dumps(data).encode(),
                  headers={"Content-Type": "application/json"})
    with urlopen(req, timeout=155) as resp:
        return json.load(resp)


class GrammarClient:
    """Exact cryptographic ledger supporting optional per-request GBNF grammar in llama.cpp."""
    def __init__(self, path, context=8192, offline=False):
        self.path = Path(path)
        self.context = context
        self.offline = offline
        rows = _resume_rows(self.path)
        self.rows = {r["id"]: r for r in rows}
        self.used = set()
        if len(rows) != len(self.rows):
            raise ValueError("Duplicate draw")

    def draw(self, uid, tag, messages, cap, seed=501, native=False, grammar=None):
        body = dict(model=MODEL, messages=messages, max_tokens=cap, seed=seed,
                    temperature=0.6 if native else 0.7, top_p=0.95 if native else 0.8,
                    top_k=20, min_p=0, stream=False)
        if grammar:
            body["grammar"] = grammar
        key = hashlib.sha256(json.dumps([uid, tag, body], sort_keys=True).encode()).hexdigest()
        self.used.add(key)
        if key in self.rows:
            return self.rows[key]
        if self.offline:
            raise ValueError(f"Missing draw in offline replay: {uid} {tag}")
        start = time.perf_counter()
        r = post("/v1/chat/completions", body)
        elapsed = time.perf_counter() - start
        choice = r["choices"][0]
        content = choice["message"].get("content") or ""
        reason = choice["message"].get("reasoning_content") or ""
        pt, ct = r["usage"]["prompt_tokens"], r["usage"]["completion_tokens"]
        if not (0 <= ct <= cap and pt + cap <= self.context and ct == r["timings"]["predicted_n"]):
            raise ValueError(f"Inconsistent token accounting: {r['usage']}")
        parsed = read_math_response(content)
        row = dict(id=key, uid=uid, tag=tag, cap=cap, seed=seed, prompt=pt, generated=ct,
                   usage=r["usage"], seconds=elapsed, finish=choice["finish_reason"],
                   timings=r["timings"], reasoning_chars=len(reason), visible_chars=len(content),
                   grammar_used=bool(grammar), **parsed)
        if tag.startswith("parc"):
            row["visible"] = content
        _append(self.path, row)
        self.rows[key] = row
        return row


def seed_for(uid, offset=0):
    return int.from_bytes(hashlib.sha256(f"s5parc:{uid}:{offset}".encode()).digest()[:4], "big") % 2**31


def extract_model(text):
    text = text.replace("`", "").strip()
    lines = re.findall(r"(?im)^[ \t*#>-]*MODEL\*{0,2}\s*:\*{0,2}[ \t]*(.+)$", text)
    if lines:
        return lines[-1].strip().strip("* ")
    for ln in reversed(text.splitlines()):
        s = ln.strip()
        if re.match(r"(?i)^(VAR\s+|\?)", s):
            return s
    return ""


def assess_parc(program, question):
    """Public CEGAR verifier: compiler errors, UNSAT Core, degenerate domains, intent check, witness & missing inputs."""
    t0 = time.perf_counter()
    res = execute_parc(program, question, with_core=True)
    cpu_s = time.perf_counter() - t0
    cleaned_q = re.sub(r"a_\{?[^}\s]+\}?", " ", question)
    q_nums = {int(s) for s in re.findall(r"(?<![a-zA-Z0-9._])\d+(?!\d)", cleaned_q) if int(s) > 1}
    prog_nums = {int(s) for s in re.findall(r"(?<![a-zA-Z0-9._])\d+(?!\d)", program)}
    issues = []
    if res["error"]:
        msg = f"Solver error: {res['error']}."
        if res.get("unsat_core"):
            msg += " UNSAT CORE CONFLICT: " + " AND ".join(res["unsat_core"]) + ". Fix the contradictory constraint!"
        miss_err = sorted(q_nums - prog_nums)
        if miss_err:
            msg += " Also missing problem integer(s): " + ", ".join(map(str, miss_err[:8])) + "."
        return dict(program=program, res=res, penalty=[1, 0, len(miss_err)], issues=[msg], cpu_s=cpu_s)
    if res.get("mode") == "finite_csp":
        degen = [f"{k}({lo}..{hi})" for k, (lo, hi) in res["domains"].items() if lo == hi]
        if degen:
            issues.append("Degenerate single-value domain(s): " + ", ".join(degen)
                          + ". Declare full range e.g. 'VAR b 0 U'.")
        if res["feasible"] == 0 and not re.search(r"\bCOUNT\b", program, re.I):
            core_str = (" UNSAT CORE: " + " AND ".join(res["unsat_core"])) if res.get("unsat_core") else ""
            issues.append(f"No feasible assignment exists.{core_str}")
    if res.get("mode") == "nt_loop":
        if re.search(r"\b(how\s+many|count\s+the)\b", question, re.I) and "sum_i(" in program and "count_i(" not in program:
            issues.append("Question asks to COUNT ('How many'), not SUM — use count_i(var, lo, hi, cond) instead of sum_i.")
        if re.search(r"\b(find\s+the\s+sum|sum\s+of\s+all)\b", question, re.I) and "count_i(" in program and "sum_i(" not in program:
            issues.append("Question asks for a SUM, not a COUNT — use sum_i(var, lo, hi, (cond)*var) instead of count_i.")
    strong = len(issues)
    used = set(res.get("literals", []))
    missing = sorted(q_nums - used)
    if missing:
        wit = f" Concrete witness: {res['witness']} -> {res['answer']}." if res.get("witness") else ""
        issues.append("Unreferenced problem integer(s): " + ", ".join(map(str, missing[:8]))
                      + f". Check all coefficients, limits, moduli, and bounds.{wit}")
    return dict(program=program, res=res, penalty=[0, strong, len(missing)], issues=issues, cpu_s=cpu_s)


def _run_fds_incumbent(client, uid, q, offset_base=30):
    """Incumbent Stage 4B-2 FDS-Repair baseline (512 cap, no GBNF, no NT backend, no Stage 5 memory)."""
    t0 = time.perf_counter()
    m1 = [dict(role="user", content=FDS_PROMPT + "\nProblem:\n" + q + "\n/no_think")]
    f1 = client.draw(uid, "parc_fds_1", m1, 256, seed=seed_for(uid, offset_base), grammar=None)
    p1 = fds_extract(f1["visible"])
    ev1 = fds_assess(p1, q)
    draws = [f1]
    best = ev1
    repaired = False
    if ev1["issues"] and PARC_CAP - f1["generated"] >= 64:
        notes = " ".join(ev1["issues"])
        val_str = f" (solver returned {ev1['res']['answer']})" if ev1["res"]["answer"] else ""
        m2 = [dict(role="user", content=(
            FDS_PROMPT + "\nProblem:\n" + q
            + f"\nPrevious model: {p1[:360]}{val_str}"
            + f"\nPublic checker: {notes}\n"
            + "Fix the specific domain, constraint, or aggregate error. Do NOT repeat the broken model unchanged. "
            + "Output ONE corrected line: MODEL: ...\n/no_think"
        ))]
        f2 = client.draw(uid, "parc_fds_2", m2, PARC_CAP - f1["generated"], seed=seed_for(uid, offset_base + 1), grammar=None)
        draws.append(f2)
        p2 = fds_extract(f2["visible"])
        ev2 = fds_assess(p2, q)
        if ev2["penalty"] < best["penalty"]:
            best = ev2
            repaired = True
    cpu_s = time.perf_counter() - t0
    return dict(
        answer=best["res"]["answer"], draws=draws, program=best["program"],
        mode="fds_incumbent", error=best["res"].get("error", ""),
        syntax_valid=(not bool(best["res"].get("error")) or best["res"].get("error") == "no feasible solution found"),
        grammar="none", cpu_s=cpu_s, repaired=repaired,
        pass1_answer=ev1["res"]["answer"], unsat_core=False,
    )


def _run_parc_arm(client, uid, q, prefix, use_grammar=True, use_cegar=True, use_memory=True, offset_base=10):
    mem = ("\n" + retrieve_memory(q)) if use_memory else ""
    gname, gram = select_grammar(q) if use_grammar else ("none", None)
    m1 = [dict(role="user", content=BASE_PROMPT + mem + "\nProblem:\n" + q + "\n/no_think")]
    d1 = client.draw(uid, f"parc_{prefix}_1", m1, 256, seed=seed_for(uid, offset_base), grammar=gram)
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
            BASE_PROMPT + mem + "\nProblem:\n" + q
            + f"\nPrevious model: MODEL: {p1[:360]}{val_info}"
            + f"\nCEGAR Verifier: {notes}\n"
            + "Fix the exact conflict or missing constraint/domain. Do NOT copy the broken model unchanged. "
            + "Output ONE corrected line: MODEL: ...\n/no_think"
        ))]
        d2 = client.draw(uid, f"parc_{prefix}_2", m2, PARC_CAP - d1["generated"],
                         seed=seed_for(uid, offset_base + 1), grammar=gram)
        draws.append(d2)
        p2 = extract_model(d2["visible"])
        ev2 = assess_parc(p2, q)
        cpu_s += ev2["cpu_s"]
        if ev2["penalty"] < best["penalty"]:
            best = ev2
            repaired = True
    err = best["res"].get("error", "")
    # Distinguish syntax/parse validity from runtime feasibility or semantic correctness!
    syn_ok = (not err) or (err in ("no feasible solution found", "node budget exceeded"))
    return dict(
        answer=best["res"]["answer"], draws=draws, program=best["program"],
        mode=best["res"].get("mode", "none"), error=err,
        syntax_valid=syn_ok,
        grammar=gname, cpu_s=cpu_s, repaired=repaired,
        pass1_answer=ev1["res"]["answer"],
        unsat_core=bool(ev1["res"].get("unsat_core")),
    )


def lock(root=ROOT, split="test", save=False):
    files = ["stage5/ir.py", "stage5/grammar.py", "stage5/parc.py", "stage5/data.py",
             f"data/stage5/{split}_public.json", f"data/stage5/{split}_key.json"]
    state = {f: digest(Path(f)) for f in files}
    path = root / f"{split}-freeze.json"
    if save:
        root.mkdir(parents=True, exist_ok=True)
        if path.exists():
            raise FileExistsError(path)
        atomic_json(path, dict(utc=datetime.now(timezone.utc).isoformat(), hashes=state))
    elif read_json(path)["hashes"] != state:
        raise ValueError(f"Stage 5 PARC freeze mismatch ({split})")


def run_nt(split="test", root=ROOT, offline=False):
    if (root / f"{split}-freeze.json").exists():
        lock(root, split)
    pub = read_json(DATA / f"{split}_public.json")
    client = GrammarClient(root / f"{split}-nt.jsonl", context=8192, offline=offline)
    results = {}
    for idx, (uid, q) in enumerate(pub.items()):
        # 1. Strong non-thinking baseline: direct1024 (2x PARC cap!)
        d1024 = client.draw(uid, "direct1024", ask(q, native=False), 1024, seed=seed_for(uid, 0))
        # 2. Incumbent Stage 4B-2 FDS-Repair baseline (512 cap)
        p_fds = _run_fds_incumbent(client, uid, q, offset_base=30)
        # 3. Full PARC ablation ladder on the exact same item!
        p_raw = _run_parc_arm(client, uid, q, "raw", use_grammar=False, use_cegar=False, use_memory=False, offset_base=10)
        p_gbnf = _run_parc_arm(client, uid, q, "gbnf", use_grammar=True, use_cegar=False, use_memory=False, offset_base=10)
        p_cegar = _run_parc_arm(client, uid, q, "cegar", use_grammar=True, use_cegar=True, use_memory=False, offset_base=10)
        p_full = _run_parc_arm(client, uid, q, "full", use_grammar=True, use_cegar=True, use_memory=True, offset_base=10)
        results[uid] = dict(
            direct1024=dict(answer=d1024["answer"], draws=[d1024], mode="direct", cpu_s=0.0, syntax_valid=bool(d1024["answer"])),
            fds_repair=p_fds,
            parc_raw=p_raw,
            parc_gbnf=p_gbnf,
            parc_gbnf_cegar=p_cegar,
            parc_full=p_full,
        )
        if not offline and ((idx + 1) % 6 == 0 or idx + 1 == len(pub)):
            print(f"s5_{split}_nt {idx + 1}/{len(pub)}", flush=True)
    if client.used != set(client.rows):
        raise ValueError("Orphan draw in Stage 5 nt ledger")
    return results


def run_th(split="test", root=ROOT, offline=False):
    """Budgeted Native Thinking baseline (--thinking --think-budget 1536, cap 2048 = 4x PARC cap!)."""
    if (root / f"{split}-freeze.json").exists():
        lock(root, split)
    pub = read_json(DATA / f"{split}_public.json")
    client = GrammarClient(root / f"{split}-th.jsonl", context=8192, offline=offline)
    results = {}
    for idx, (uid, q) in enumerate(pub.items()):
        r2048 = client.draw(uid, "reserve_think_2048", ask(q, native=True), 2048, seed=seed_for(uid, 90), native=True)
        results[uid] = dict(reserve_think_2048=dict(answer=r2048["answer"], draws=[r2048], mode="think", cpu_s=0.0))
        if not offline and ((idx + 1) % 6 == 0 or idx + 1 == len(pub)):
            print(f"s5_{split}_th {idx + 1}/{len(pub)}", flush=True)
    if client.used != set(client.rows):
        raise ValueError("Orphan draw in Stage 5 th ledger")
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


def audit(split="test", root=ROOT, save=False, verify_hw=False):
    nt = run_nt(split, root, offline=True)
    th = run_th(split, root, offline=True) if (root / f"{split}-th.jsonl").exists() else {}
    keys = read_json(DATA / f"{split}_key.json")
    rows = []
    pruning_checks = []
    for uid, label in keys.items():
        arms = dict(nt[uid])
        if uid in th:
            arms.update(th[uid])
        for m, rec in arms.items():
            ds = rec["draws"]
            if m.startswith("parc") or m == "fds_repair":
                if sum(d["generated"] for d in ds) > PARC_CAP:
                    raise ValueError(f"PARC budget overrun {uid} {m}")
                if m == "parc_full" and rec.get("mode") == "finite_csp" and rec.get("program"):
                    pr = solve_finite(rec["program"], prune=True)
                    ex = solve_finite(rec["program"], prune=False)
                    if not ex["error"] and ex["answer"] != pr["answer"]:
                        raise ValueError(f"Pruning mismatch on {uid}")
                    pruning_checks.append(dict(uid=uid, pruned=pr["visits"], exhaustive=ex["visits"]))
            p1_ok = (rec.get("pass1_answer", "") == label["answer"])
            ok = (rec["answer"] == label["answer"])
            rows.append(dict(
                uid=uid, group=label["group"], method=m, answer=rec["answer"],
                correct=ok,
                syntax_valid=bool(rec.get("syntax_valid", bool(rec["answer"]))),
                mode=rec.get("mode", ""), error=rec.get("error", ""),
                repaired=rec.get("repaired", False), unsat_core=rec.get("unsat_core", False),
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
            syntax_valid=sum(r["syntax_valid"] for r in rs),
            executed_ok=sum(not r["invalid"] for r in rs),
            invalid=sum(r["invalid"] for r in rs), length_stops=sum(r["length_stops"] for r in rs),
            calls=st.mean(r["calls"] for r in rs), generated=st.mean(r["generated"] for r in rs),
            http_s=st.mean(r["http_s"] for r in rs), cpu_ms=st.mean(r["cpu_ms"] for r in rs),
            repaired=sum(r["repaired"] for r in rs), unsat_cores=sum(r["unsat_core"] for r in rs),
            cegar_recovered=sum(r["cegar_recovered"] for r in rs),
            cegar_regressed=sum(r["cegar_regressed"] for r in rs),
        )
    contrasts = {}
    for a, b in [
        ("parc_full", "direct1024"), ("parc_full", "reserve_think_2048"), ("parc_full", "fds_repair"),
        ("parc_full", "parc_raw"), ("parc_full", "parc_gbnf"), ("parc_full", "parc_gbnf_cegar"),
        ("parc_gbnf_cegar", "parc_gbnf"), ("parc_gbnf", "parc_raw"), ("fds_repair", "direct1024"),
    ]:
        if a in by_m and b in by_m:
            contrasts[f"{a}-{b}"] = paired_stats(by_m[a], by_m[b])
    by_fam = defaultdict(lambda: defaultdict(list))
    for r in rows:
        by_fam[r["group"]][r["method"]].append(r)
    families = {fam: {m: f"{sum(r['correct'] for r in rs)}/{len(rs)}" for m, rs in ms.items()}
                for fam, ms in sorted(by_fam.items())}
    out = dict(split=split, metrics=metrics, contrasts=contrasts, families=families,
               pruning_checked=len(pruning_checks))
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
        print(f"\n=== STAGE 5 PARC :: {args.split.upper()} ===")
        for m, s in res["metrics"].items():
            print(f"  {m:19s}: {s['correct']:2d}/{s['n']:2d} ({100*s['accuracy']:5.1f}%) | "
                  f"syn={s['syntax_valid']:2d} exec={s['executed_ok']:2d} rep={s['repaired']:2d}(+{s['cegar_recovered']}/-{s['cegar_regressed']}) | "
                  f"calls={s['calls']:.2f} out={s['generated']:6.1f} s={s['http_s']:5.2f} cpu={s['cpu_ms']:4.1f}ms")
        for cname, c in res["contrasts"].items():
            print(f"    {cname:32s}: {100*c['delta']:+6.2f} pp (W={c['wins']:2d},L={c['losses']:2d}) "
                  f"95%=[{100*c['bootstrap95'][0]:+5.1f},{100*c['bootstrap95'][1]:+5.1f}] p={c['mcnemar_exact']:.3g} dTok={c['output_delta']:+6.1f}")
        print("\n  By family:")
        for fam, ms in res["families"].items():
            print(f"    {fam:16s}: {ms}")
