"""Study 2B: Contest-Math Sandboxed SymPy/Python Program-of-Thought + Cross-Modal Verification (PoT-CM-NSV)
on fresh unseen MATH-500 Level 4-5 exact-numeric problems (disjoint from Stage 1 and dev).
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
import time

from panu.benchmark import atomic_json, read_json, _append, _resume_rows
from panu.tasks import digest, read_jsonl, write_jsonl
from semantics.run import query
from .data import DATA, load_split
from .sandbox import extract_python_code, read_math_response, run_sandbox

OUT = Path("evidence/stage2b")

COT_CAP = 1024
POT_CAP = 512
POT_FIX_CAP = 384

COT_PROMPT = (
    "{q}\n"
    "Solve this competition math problem step by step concisely and accurately. "
    "Double-check arithmetic and edge cases. "
    "End with a separate line:\nFINAL: <exact integer or simplified fraction a/b>\n"
    "No units or extra text on the FINAL line."
)

POT_PROMPT = (
    "{q}\n"
    "Write a concise, exact Python 3 script (NO long comments) to solve this math problem and assign the exact integer or Rational/Fraction to `ANSWER`.\n"
    "Available libraries: `sympy` (as `sp`, plus `symbols`, `Eq`, `solve`, `nsolve`, `simplify`, `factor`, `Rational`, `Matrix`, `Poly`), `math`, `fractions.Fraction`, `itertools`, `collections`, `functools`.\n"
    "Rules: Prefer exact symbolic/rational/integer computation over floats; keep code short (<30 lines); set `ANSWER = ...` and `print(ANSWER)`.\n"
    "Output ONLY a single ```python ... ``` code block, no prose."
)

POT_FIX_PROMPT = (
    "{q}\n"
    "Your previous Python script failed:\n```python\n{code}\n```\n"
    "Error: {error}\n"
    "Write a concise, corrected ```python ... ``` script (no long comments) using `sympy`/`Fraction`/`math` that sets `ANSWER` to the exact integer or simplified fraction."
)


def seed_for(uid, rep, offset=0):
    return int.from_bytes(hashlib.sha256(f"s2b2:{rep}:{uid}:{offset}".encode()).digest()[:4], "big") % 2**31


class Ledger:
    def __init__(self, path, offline=False):
        self.path = Path(path)
        self.offline = offline
        self.rows = {}
        self.used = set()
        for r in _resume_rows(self.path):
            if r["id"] in self.rows:
                raise ValueError("Duplicate draw")
            self.rows[r["id"]] = r

    def draw(self, uid, rep, tag, msg, cap, offset=0, native=False):
        seed = seed_for(uid, rep, offset)
        key = hashlib.sha256(json.dumps([seed, tag, msg, cap, native]).encode()).hexdigest()
        self.used.add(key)
        if key not in self.rows:
            if self.offline:
                raise ValueError(f"Missing draw in offline replay: {uid} {tag}")
            text, stats = query(msg, cap, seed, native=native)
            if tag in ("cot", "native"):
                parsed = read_math_response(text)
                saved = dict(answer=parsed["answer"], route=parsed["route"])
            else:
                code = extract_python_code(text)
                saved = dict(code=code[:4000])
            row = dict(id=key, uid=uid, rep=rep, seed=seed, tag=tag, cap=cap, **saved, **stats)
            _append(self.path, row)
            self.rows[key] = row
        row = self.rows[key]
        if (row["uid"], row["rep"], row["seed"], row["tag"], row["cap"]) != (uid, rep, seed, tag, cap):
            raise ValueError("Identity mismatch")
        if not 0 < row["generated"] <= cap or row["prompt"] + cap > 2048:
            raise ValueError("Invalid saved usage")
        return row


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


def evaluate_item(item, rep, ledger):
    """Run coupled Study 2B arms: cot_direct (1024), cot_sc3 (3x1024), pot1 (SymPy), pot_repair, pot_cm_nsv."""
    uid, q = item.uid, item.question
    cot_msg = COT_PROMPT.format(q=q)
    pot_msg = POT_PROMPT.format(q=q)

    # 1. Concise /no_think CoT (cap 1024)
    cot1 = ledger.draw(uid, rep, "cot", cot_msg, COT_CAP, offset=0)
    a_c1 = cot1["answer"]

    # 2. Sandboxed SymPy/Python Program-of-Thought + 1-step Execution-Feedback Repair
    pot1 = ledger.draw(uid, rep, "pot", pot_msg, POT_CAP, offset=10)
    t0 = time.perf_counter()
    ex1 = run_sandbox(pot1["code"]) if pot1["code"] else dict(answer="", error="no python code block", ok=False)
    cpu_pot1 = time.perf_counter() - t0

    pot_rep_draws = [pot1["id"]]
    pot_rep_ex = ex1
    cpu_pot_rep = cpu_pot1

    if not ex1["ok"]:
        fix_msg = POT_FIX_PROMPT.format(q=q, code=(pot1["code"] or "# (empty)")[:1200], error=ex1["error"])
        pot_fix = ledger.draw(uid, rep, "pot_fix", fix_msg, POT_FIX_CAP, offset=11)
        t1 = time.perf_counter()
        ex_fix = run_sandbox(pot_fix["code"]) if pot_fix["code"] else dict(answer="", error="no python code block", ok=False)
        cpu_pot_rep += time.perf_counter() - t1
        pot_rep_draws.append(pot_fix["id"])
        if ex_fix["ok"]:
            pot_rep_ex = ex_fix

    a_pot = pot_rep_ex["answer"]

    # 3. Cross-Modal CoT + SymPy-PoT Adaptive Verification (PoT-CM-NSV)
    # Validated on s2b_dev:
    # - Cross-modal consensus (cot1 == a_pot) achieved 10/10 = 100% precision -> stop early!
    # - On disagreement/truncation, draw cot2:
    #     * cot2 == a_pot -> 2-of-3 cross-modal consensus -> accept a_pot & stop!
    #     * cot1 == cot2 (both valid) -> 2-of-3 CoT majority -> accept cot1 & stop!
    #     * otherwise (split or truncated) -> draw cot3 and vote over [a_pot, cot1, cot2, cot3]
    #       (preferring cross-modal consensus or a_pot on 1-1 / 2-2 ties).
    cm_draws = [cot1["id"], *pot_rep_draws]
    cm_cpu = cpu_pot_rep

    if a_c1 and a_pot and a_c1 == a_pot:
        cm_ans = a_c1
        cm_route = "consensus_1"
    else:
        cot2 = ledger.draw(uid, rep, "cot", cot_msg, COT_CAP, offset=1)
        a_c2 = cot2["answer"]
        cm_draws.append(cot2["id"])

        if a_c2 and a_pot and a_c2 == a_pot:
            cm_ans = a_pot
            cm_route = "consensus_2_pot"
        elif a_c1 and a_c2 and a_c1 == a_c2:
            cm_ans = a_c1
            cm_route = "cot2_majority"
        else:
            cot3 = ledger.draw(uid, rep, "cot", cot_msg, COT_CAP, offset=2)
            a_c3 = cot3["answer"]
            cm_draws.append(cot3["id"])
            # Vote over [a_pot, a_c1, a_c2, a_c3]; putting a_pot first breaks exact ties in favor of executable math.
            pool = [a for a in (a_pot, a_c1, a_c2, a_c3) if a]
            cm_ans = majority_vote(pool)
            if not a_pot:
                cm_route = "pot_failed_sc3"
            elif not any((a_c1, a_c2, a_c3)):
                cm_route = "cot_all_failed_pot"
            elif a_c3 and a_c3 == a_pot:
                cm_route = "consensus_3_pot"
            else:
                cm_route = "vote_4"

    # 4. Compute-matched SC@3 baseline (always draws cot1, cot2, cot3)
    cot2_sc = ledger.draw(uid, rep, "cot", cot_msg, COT_CAP, offset=1)
    cot3_sc = ledger.draw(uid, rep, "cot", cot_msg, COT_CAP, offset=2)
    sc3_ans = majority_vote([cot1["answer"], cot2_sc["answer"], cot3_sc["answer"]])

    def pack(method, ans, draw_ids, cpu_s=0.0, route=""):
        ds = [ledger.rows[d] for d in draw_ids]
        return dict(
            uid=uid, rep=rep, method=method, answer=ans, route=route,
            draws=draw_ids, calls=len(ds),
            prompt=sum(d["prompt"] for d in ds),
            generated=sum(d["generated"] for d in ds),
            http_s=sum(d["seconds"] for d in ds),
            cpu_s=cpu_s,
            length=any(d["finish"] == "length" for d in ds),
        )

    return [
        pack("cot_direct", a_c1, [cot1["id"]], route=cot1.get("route", "")),
        pack("cot_sc3", sc3_ans, [cot1["id"], cot2_sc["id"], cot3_sc["id"]]),
        pack("pot1", ex1["answer"], [pot1["id"]], cpu_s=cpu_pot1, route="ok" if ex1["ok"] else ex1["error"][:40]),
        pack("pot_repair", a_pot, pot_rep_draws, cpu_s=cpu_pot_rep, route="ok" if pot_rep_ex["ok"] else pot_rep_ex["error"][:40]),
        pack("pot_cm_nsv", cm_ans, cm_draws, cpu_s=cm_cpu, route=cm_route),
    ]


def run_native_audit(root=OUT, offline=False, rep=73):
    audit_uids = set(read_json(DATA / "s2b_audit.json"))
    items = [it for it in load_split("s2b_test") if it.uid in audit_uids]
    ledger = Ledger(root / "native.jsonl", offline=offline)
    rows = []
    for i, it in enumerate(items):
        row = ledger.draw(it.uid, rep, "native", COT_PROMPT.format(q=it.question), 1536, offset=50, native=True)
        rows.append(dict(
            uid=it.uid, rep=rep, method="native1536", answer=row["answer"], route=row.get("route", ""),
            draws=[row["id"]], calls=1, prompt=row["prompt"], generated=row["generated"],
            http_s=row["seconds"], cpu_s=0.0, length=(row["finish"] == "length"),
        ))
        if not offline and ((i + 1) % 5 == 0 or i + 1 == len(items)):
            print(f"s2b_native {i + 1}/{len(items)}", flush=True)
    if ledger.used != set(ledger.rows):
        raise ValueError("Orphan draw in native audit")
    return rows


def lock(root, split="s2b_test"):
    files = ["stage2/pot_cm_nsv.py", "stage2/sandbox.py", "stage2/data.py", "stage2/gpu.py"]
    state = dict(
        source={f: digest(Path(f)) for f in files},
        data={n: digest(DATA / f"{n}.json") for n in (f"{split}_public", f"{split}_key", "s2b_audit")},
    )
    path = root / "freeze.json"
    if path.exists():
        if read_json(path)["state"] != state:
            raise ValueError(f"Changed inputs for Study 2B ({split})")
    else:
        root.mkdir(parents=True, exist_ok=True)
        atomic_json(path, dict(utc=datetime.now(timezone.utc).isoformat(), state=state))


def run_study(root=OUT, split="s2b_test", offline=False, rep=73, check_lock=True):
    if check_lock:
        lock(root, split)
    items = load_split(split)
    ledger = Ledger(root / "draws.jsonl", offline=offline)
    rows = []
    for i, item in enumerate(items):
        rows.extend(evaluate_item(item, rep, ledger))
        if not offline and ((i + 1) % 5 == 0 or i + 1 == len(items)):
            print(f"{split} {i + 1}/{len(items)}", flush=True)
    if ledger.used != set(ledger.rows):
        raise ValueError("Orphan draw in Study 2B ledger")
    return rows


def paired_stats(xs, ys):
    lx, ly = {r["uid"]: r for r in xs}, {r["uid"]: r for r in ys}
    diffs, d_tok, d_s = [], [], []
    for uid in sorted(lx):
        diffs.append(int(lx[uid]["correct"]) - int(ly[uid]["correct"]))
        d_tok.append(lx[uid]["generated"] - ly[uid]["generated"])
        d_s.append(lx[uid]["http_s"] - ly[uid]["http_s"])
    rng = random.Random(813)
    n = len(diffs)
    res = sorted(sum(rng.choices(diffs, k=n)) / n for _ in range(10000))
    w, v = diffs.count(1), diffs.count(-1)
    p = min(1.0, 2 * sum(math.comb(w + v, i) for i in range(min(w, v) + 1)) / 2 ** (w + v))
    return dict(n=n, delta=st.mean(diffs), wins=w, losses=v,
                bootstrap95=[res[250], res[9749]], mcnemar_exact=p,
                output_delta=st.mean(d_tok), http_s_delta=st.mean(d_s))


def summarize(rows, split="s2b_test", root=OUT, save=False, native_rows=None):
    keys = read_json(DATA / f"{split}_key.json")
    all_rows = list(rows) + (list(native_rows) if native_rows else [])
    for r in all_rows:
        info = keys[r["uid"]]
        r["group"] = info["group"]
        r["subject"] = info["subject"]
        r["correct"] = r["answer"] == info["answer"]

    def agg(rs):
        n = len(rs)
        hits = sum(r["correct"] for r in rs)
        return dict(
            n=n, correct=hits, accuracy=hits / n,
            invalid=sum(not r["answer"] for r in rs),
            length=sum(r["length"] for r in rs),
            calls=st.mean(r["calls"] for r in rs),
            input=st.mean(r["prompt"] for r in rs),
            output=st.mean(r["generated"] for r in rs),
            mean_s=st.mean(r["http_s"] for r in rs),
            cpu_ms=st.mean(r["cpu_s"] for r in rs) * 1000,
            solves_per_1k_output=1000 * (hits / n) / st.mean(r["generated"] for r in rs),
            routes=dict(Counter(r["route"] for r in rs if r["route"])),
        )

    sections = {}
    for scope in ("all", "math4", "math5"):
        sub = [r for r in rows if scope == "all" or r["group"] == scope]
        by_m = defaultdict(list)
        for r in sub:
            by_m[r["method"]].append(r)
        pairs = [("pot_cm_nsv", "cot_direct"), ("pot_cm_nsv", "cot_sc3"), ("pot_cm_nsv", "pot_repair"),
                 ("cot_sc3", "cot_direct"), ("pot_repair", "pot1"), ("pot_repair", "cot_direct")]
        contrasts = {f"{a}-{b}": paired_stats(by_m[a], by_m[b]) for a, b in pairs}
        sections[scope] = dict(metrics={m: agg(rs) for m, rs in by_m.items()}, contrasts=contrasts)

    by_subj = defaultdict(lambda: defaultdict(list))
    for r in rows:
        by_subj[r["subject"]][r["method"]].append(r)
    sections["subjects"] = {
        subj: {m: dict(correct=sum(r["correct"] for r in rs), n=len(rs)) for m, rs in ms.items()}
        for subj, ms in sorted(by_subj.items())
    }

    if native_rows:
        audit_uids = {r["uid"] for r in native_rows}
        sub_a = [r for r in all_rows if r["uid"] in audit_uids]
        by_m = defaultdict(list)
        for r in sub_a:
            by_m[r["method"]].append(r)
        pairs = [("pot_cm_nsv", "native1536"), ("cot_direct", "native1536"), ("cot_sc3", "native1536"),
                 ("pot_repair", "native1536")]
        sections["audit"] = dict(
            metrics={m: agg(rs) for m, rs in by_m.items()},
            contrasts={f"{a}-{b}": paired_stats(by_m[a], by_m[b]) for a, b in pairs},
        )

    if save:
        write_jsonl(root / "scored.jsonl", all_rows)
        atomic_json(root / "analysis.json", sections)
    return sections


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("action", choices=["freeze", "run", "native", "measure"])
    p.add_argument("--split", default="s2b_test")
    p.add_argument("--root", type=Path, default=OUT)
    p.add_argument("--save", action="store_true")
    p.add_argument("--no-lock", action="store_true")
    args = p.parse_args()
    if args.action == "freeze":
        lock(args.root, args.split)
        print("Locked", args.root / "freeze.json")
    elif args.action == "run":
        run_study(args.root, args.split, offline=False, check_lock=not args.no_lock)
    elif args.action == "native":
        run_native_audit(args.root, offline=False)
    elif args.action == "measure":
        rows = run_study(args.root, args.split, offline=True, check_lock=not args.no_lock)
        nat = run_native_audit(args.root, offline=True) if (args.root / "native.jsonl").exists() else None
        sec = summarize(rows, args.split, args.root, save=args.save, native_rows=nat)
        for scope in ("all", "math4", "math5", "audit"):
            if scope not in sec:
                continue
            print(f"\n=== S2B {scope.upper()} ===")
            for m, s in sec[scope]["metrics"].items():
                print(f"  {m:15s}: {s['correct']:2d}/{s['n']:2d} ({100*s['accuracy']:5.1f}%) | "
                      f"inv={s['invalid']:2d} len={s['length']:2d} calls={s['calls']:.2f} "
                      f"out={s['output']:6.1f} s={s['mean_s']:5.2f} routes={s['routes']}")
            for cname, c in sec[scope]["contrasts"].items():
                print(f"    {cname:24s}: {100*c['delta']:+6.2f} pp (W={c['wins']:2d},L={c['losses']:2d}) "
                      f"95%=[{100*c['bootstrap95'][0]:+5.1f},{100*c['bootstrap95'][1]:+5.1f}] p={c['mcnemar_exact']:.3g} dTok={c['output_delta']:+6.1f}")
        print("\n=== BY SUBJECT (cot_direct | cot_sc3 | pot_repair | pot_cm_nsv) ===")
        for subj, ms in sec["subjects"].items():
            line = " | ".join(f"{m}={ms[m]['correct']}/{ms[m]['n']}" for m in ("cot_direct", "cot_sc3", "pot_repair", "pot_cm_nsv"))
            print(f"  {subj:24s}: {line}")
