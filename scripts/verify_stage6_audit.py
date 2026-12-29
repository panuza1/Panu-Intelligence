"""Independent, read-only Stage 6 verification script for Panu Intelligence (v1.0-stage6-audited).

Re-verifies directly from raw repository evidence without modifying any file or running LLM inference:
  1. Cryptographic SHA-256 freeze hashes (when local data/ is present) & pre-run freeze timestamps.
  2. Token-by-token server.log.gz + gpu.csv hardware parity across all 13 Stage 4B/5A-5D GPU sessions.
  3. Independent recomputation of accuracy, McNemar exact two-sided p-values, and token/latency ratios.
  4. Independent SciPy HiGHS MILP cross-check across all 20 linear MILP tasks (s5_test + s5c_ood).

Usage:
    python scripts/verify_stage6_audit.py
"""
import csv
import gzip
import hashlib
import json
import math
from pathlib import Path
import re
import statistics as st
import sys

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from semantics.gpu import SHA as PINNED_SHA

TIMING_RE = re.compile(rb"\|\s+(prompt )?eval time =\s+([\d.]+) ms /\s*(\d+) tokens?")

FREEZES = [
    ("4B-2 finite",  "evidence/stage4b/finite/freeze.json",            ["evidence/stage4b/finite/nt-gpu/session.json", "evidence/stage4b/finite/th-gpu/session.json"]),
    ("4B-1 contest", "evidence/stage4b/contest/freeze.json",           ["evidence/stage4b/contest/nt-gpu/session.json", "evidence/stage4b/contest/unr-gpu/session.json", "evidence/stage4b/contest/contest1536-gpu/session.json"]),
    ("5A parc",      "evidence/stage5/parc/test-freeze.json",          ["evidence/stage5/parc/test-nt-gpu/session.json", "evidence/stage5/parc/test-th-gpu/session.json"]),
    ("5B hybrid",    "evidence/stage5b/hybrid/test-freeze.json",       ["evidence/stage5b/hybrid/test-nt-gpu/session.json", "evidence/stage5b/hybrid/test-th-gpu/session.json"]),
    ("5B fresh",     "evidence/stage5b/fresh_guards/fresh-freeze.json",["evidence/stage5b/fresh_guards/fresh-nt-gpu/session.json"]),
    ("5C ood",       "evidence/stage5c/ood/ood-freeze.json",           ["evidence/stage5c/ood/ood-nt-gpu/session.json"]),
    ("5D bt_cas",    "evidence/stage5d/bt_cas/contest-freeze.json",    ["evidence/stage5d/bt_cas/contest-pot-nt-gpu/session.json", "evidence/stage5d/bt_cas/contest-bt-cas-gpu/session.json"]),
]

SESSIONS = [
    ("4B-2 nt",    "evidence/stage4b/finite/nt-gpu",             "evidence/stage4b/finite/nonthinking.jsonl",       False),
    ("4B-2 th",    "evidence/stage4b/finite/th-gpu",             "evidence/stage4b/finite/thinking.jsonl",          True),
    ("4B-1 nt",    "evidence/stage4b/contest/nt-gpu",            "evidence/stage4b/contest/nt.jsonl",               False),
    ("4B-1 unr",   "evidence/stage4b/contest/unr-gpu",           "evidence/stage4b/contest/unrestricted.jsonl",     True),
    ("4B-1 c1536", "evidence/stage4b/contest/contest1536-gpu",   "evidence/stage4b/contest/contest1536.jsonl",      True),
    ("5A nt",      "evidence/stage5/parc/test-nt-gpu",           "evidence/stage5/parc/test-nt.jsonl",              False),
    ("5A th",      "evidence/stage5/parc/test-th-gpu",           "evidence/stage5/parc/test-th.jsonl",              True),
    ("5B nt",      "evidence/stage5b/hybrid/test-nt-gpu",        "evidence/stage5b/hybrid/test-nt.jsonl",           False),
    ("5B th",      "evidence/stage5b/hybrid/test-th-gpu",        "evidence/stage5b/hybrid/test-th.jsonl",           True),
    ("5B fresh",   "evidence/stage5b/fresh_guards/fresh-nt-gpu", "evidence/stage5b/fresh_guards/fresh-nt.jsonl",    False),
    ("5C ood",     "evidence/stage5c/ood/ood-nt-gpu",            "evidence/stage5c/ood/ood-nt.jsonl",               False),
    ("5D pot",     "evidence/stage5d/bt_cas/contest-pot-nt-gpu", "evidence/stage5d/bt_cas/contest-pot-nt.jsonl",    False),
    ("5D btcas",   "evidence/stage5d/bt_cas/contest-bt-cas-gpu", "evidence/stage5d/bt_cas/contest-bt-cas.jsonl",    True),
]


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def mcnemar_exact(w: int, l: int) -> float:
    n = w + l
    if n == 0:
        return 1.0
    return min(1.0, 2 * sum(math.comb(n, i) for i in range(min(w, l) + 1)) / (2 ** n))


def verify_freezes():
    print("=== 1. FREEZE HASHES & PRE-RUN TIMESTAMPS ===")
    failures = 0
    for name, fp, sess_paths in FREEZES:
        fr = json.loads((ROOT / fp).read_text(encoding="utf-8"))
        checked = missing = bad = 0
        for rel, expected in fr["hashes"].items():
            p = ROOT / rel
            if not p.exists():
                missing += 1
                continue
            checked += 1
            if sha256_file(p) != expected:
                bad += 1
                print(f"  MISMATCH in {name}: {rel}")
        order_ok = all(fr["utc"] <= json.loads((ROOT / s).read_text(encoding="utf-8"))["utc"] for s in sess_paths)
        if bad or not order_ok:
            failures += 1
        print(f"  {name:14s}: checked={checked}/{len(fr['hashes'])} (missing_local_data={missing}) mismatches={bad} freeze_before_run={order_ok}")
    return failures == 0


def verify_hardware():
    print("\n=== 2. RAW SERVER.LOG.GZ & GPU.CSV HARDWARE PARITY (13 SESSIONS) ===")
    failures = 0
    tot_calls = tot_tok = 0
    for label, gdir_rel, ledger_rel, native in SESSIONS:
        gdir = ROOT / gdir_rel
        meta = json.loads((gdir / "session.json").read_text(encoding="utf-8"))
        rows = [json.loads(l) for l in (ROOT / ledger_rel).read_text(encoding="utf-8").splitlines() if l.strip()]
        flags = meta["flags"]
        ok_flags = (
            meta["sha256"] == PINNED_SHA
            and "df263f8d2" in meta["version"]
            and "RTX 3050" in meta["gpu"]
            and "--offline" in flags
            and flags[flags.index("--host") + 1] == "127.0.0.1"
        )
        toks, pps = [], []
        offload = mode_ok = False
        g_err = 0
        with gzip.open(gdir / "server.log.gz", "rb") as f:
            for ln in f:
                if b"offloaded 37/37 layers to GPU" in ln:
                    offload = True
                if f"thinking = {int(native)}".encode() in ln:
                    mode_ok = True
                if b"failed to parse grammar" in ln:
                    g_err += 1
                if b"eval time =" in ln:
                    m = TIMING_RE.search(ln)
                    if m:
                        (pps if m[1] else toks).append(int(m[3]))
        tok_eq = toks == [r["generated"] for r in rows]
        pp_eq = pps == [r["timings"]["prompt_n"] for r in rows]
        with (gdir / "gpu.csv").open(encoding="utf-8") as f:
            samples = [r for r in csv.reader(f) if len(r) == 4 and all(x.strip().isdigit() for x in r[1:])]
        peak_mib = max(int(r[1]) for r in samples)
        csv_eq = peak_mib == meta["peak_MiB"] and len(samples) == meta["samples"]
        ok = ok_flags and offload and mode_ok and tok_eq and pp_eq and csv_eq and g_err == 0
        if not ok:
            failures += 1
        tot_calls += len(rows)
        tot_tok += sum(toks)
        print(f"  {label:10s}: ok={ok} calls={len(rows):3d} tok={sum(toks):6d} peak={peak_mib}MiB")
    print(f"  TOTAL: {tot_calls} calls, {tot_tok} output tokens, failures={failures}")
    return failures == 0


def verify_stats():
    print("\n=== 3. INDEPENDENT RAW-LEDGER HEADLINE STATISTICS ===")
    checks = [
        ("Stage 4B-2 finite (n=24)",  "evidence/stage4b/finite/scored.jsonl",              [("fds_repair", "direct2048"), ("fds_repair", "reserve_think_2048")]),
        ("Stage 4B-1 contest (n=29)", "evidence/stage4b/contest/scored.jsonl",             [("reserve2048", "native2048"), ("ckpt_only_2048", "native2048"), ("reserve2048", "direct2048")]),
        ("Stage 5A parc (n=60)",      "evidence/stage5/parc/test-scored.jsonl",            [("parc_full", "reserve_think_2048"), ("parc_full", "direct1024"), ("parc_full", "fds_repair"), ("parc_full", "parc_gbnf_cegar")]),
        ("Stage 5B hybrid (n=32)",    "evidence/stage5b/hybrid/test-scored.jsonl",         [("parc_hybrid_fast", "direct2048"), ("parc_hybrid_fast", "ckpt_think_2048"), ("parc_hybrid_fast", "parc_only")]),
        ("Stage 5B fresh (n=16)",     "evidence/stage5b/fresh_guards/fresh-scored.jsonl",  [("hybrid_guarded", "direct2048"), ("hybrid_guarded", "parc_only")]),
        ("Stage 5C ood (n=30)",       "evidence/stage5c/ood/ood-scored.jsonl",             [("parc_cegar_ood", "direct1024"), ("parc_cegar_ood", "parc_raw_ood")]),
        ("Stage 5D bt_cas (n=9)",     "evidence/stage5d/bt_cas/contest-scored.jsonl",      [("bt_cas_1pass", "pot2048"), ("bt_cas_repair", "pot2048")]),
    ]
    for title, path, pairs in checks:
        rows = [json.loads(l) for l in (ROOT / path).read_text(encoding="utf-8").splitlines() if l.strip()]
        by_m = {}
        for r in rows:
            by_m.setdefault(r["method"], []).append(r)
        print(f"  {title}:")
        for a, b in pairs:
            la = {r["uid"]: r for r in by_m[a]}
            lb = {r["uid"]: r for r in by_m[b]}
            wa = sum(r["correct"] for r in la.values())
            wb = sum(r["correct"] for r in lb.values())
            w = sum(la[u]["correct"] and not lb[u]["correct"] for u in la)
            l = sum(not la[u]["correct"] and lb[u]["correct"] for u in la)
            p = mcnemar_exact(w, l)
            ta, tb = st.mean(r["generated"] for r in la.values()), st.mean(r["generated"] for r in lb.values())
            print(f"    {a} ({wa}/{len(la)}, {ta:.1f} tok) vs {b} ({wb}/{len(lb)}, {tb:.1f} tok): {100*(w-l)/len(la):+.2f} pp ({w}W/{l}L) p={p:.3g}")
    return True


def verify_highs():
    print("\n=== 4. INDEPENDENT HiGHS MILP CROSS-CHECK (20 LINEAR MILPS) ===")
    from stage5.ir import solve_finite
    from stage5.ood import solve_with_highs_milp
    from stage5.parc import extract_model

    s5_raw = {(r["uid"], r["tag"]): r for r in (json.loads(l) for l in (ROOT / "evidence/stage5/parc/test-nt.jsonl").open(encoding="utf-8"))}
    s5c_raw = {(r["uid"], r["tag"]): r for r in (json.loads(l) for l in (ROOT / "evidence/stage5c/ood/ood-nt.jsonl").open(encoding="utf-8"))}
    s5_uids = sorted({r["uid"] for r in (json.loads(l) for l in (ROOT / "evidence/stage5/parc/test-scored.jsonl").open(encoding="utf-8")) if r["group"] == "vendor_mincost"})
    s5c_uids = sorted({r["uid"] for r in (json.loads(l) for l in (ROOT / "evidence/stage5c/ood/ood-scored.jsonl").open(encoding="utf-8")) if r["group"] == "job_scheduling"})
    matches = 0
    for u in s5_uids:
        row = s5_raw.get((u, "parc_full_2"), s5_raw[(u, "parc_full_1")])
        prog = extract_model(row["visible"])
        matches += int(solve_finite(prog, prune=True)["answer"] == solve_with_highs_milp(prog)["answer"])
    for u in s5c_uids:
        row = s5c_raw.get((u, "parc_cegar_2"), s5c_raw[(u, "parc_cegar_1")])
        prog = extract_model(row["visible"])
        matches += int(solve_finite(prog, prune=True)["answer"] == solve_with_highs_milp(prog)["answer"])
    total = len(s5_uids) + len(s5c_uids)
    print(f"  PARC B&B == SciPy HiGHS MILP: {matches}/{total} exact matches")
    return matches == total


if __name__ == "__main__":
    ok = verify_freezes() & verify_hardware() & verify_stats() & verify_highs()
    print("\nSTAGE 6 AUDIT VERIFICATION:", "PASSED" if ok else "FAILED")
    sys.exit(0 if ok else 1)
