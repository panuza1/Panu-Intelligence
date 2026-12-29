"""Stage 5B Semantic-Gate Guard Ablation & Fresh Prospective Validation.

Preserves frozen stage5/hybrid.py and evidence/stage5b/hybrid/ untouched.
Tests two generalizable, label-free semantic-gate guards:
  1. Literal fidelity check : force escalation if the problem contains explicit non-integer
     decimals (e.g. 5.6) or fractions that cannot be faithfully represented as integer-only
     literals in an nt_loop program.
  2. Zero-output verification : escalate counting programs (count_i / COUNT) returning '0'
     to neural fallback (guards against vacuous/contradictory counting predicates).

Evaluates:
  - Offline verification on s5b_dev (runs/stage5b_dev_v2)
  - Clearly labeled post-hoc ablation on frozen s5b_test (evidence/stage5b/hybrid)
  - Fresh prospective held-out confirmation on s5b_fresh (16 brand-new unseen items:
    8 untouched MATH-500 L3-L5 + 8 brand-new paraphrased exact CSP/NT items).
"""
import argparse
from collections import Counter, defaultdict
from datetime import datetime, timezone
import json
from pathlib import Path
import random
import re
import statistics as st

from panu.benchmark import atomic_json, read_json
from panu.tasks import digest, write_jsonl
from stage2.gpu import verify_session
from stage2.sandbox import canonical_math_answer
from stage3.client import ask
from stage3.data import norm
from stage4b.data import PREV_FILES
from stage5.hybrid import _run_unified_parc, run_nt as base_run_nt, seed_for
from stage5.hybrid_data import DATA as S5B_DATA, make_paraphrased_exact
from stage5.parc import GrammarClient, paired_stats

FRESH_DATA = Path("data/stage5b_fresh")
FRESH_ROOT = Path("evidence/stage5b/fresh_guards")


def check_extra_guards(question, stage1_rec):
    """Return list of triggered generalizable semantic-gate guards (empty = pass)."""
    if not stage1_rec.get("gate_pass"):
        return []
    prog = stage1_rec.get("program") or ""
    mode = stage1_rec.get("mode") or ""
    ans = stage1_rec.get("answer") or ""
    reasons = []
    # Guard 1: Literal fidelity check for non-integer decimals / fractions in nt_loop
    if mode == "nt_loop":
        has_decimal = bool(re.search(r"(?<![0-9.])\d+\.\d+(?![0-9.])", question))
        has_frac = bool(re.search(r"\\(?:d|t)?frac\{|(?<![0-9.])\d+/\d+(?![0-9.])", question))
        if has_decimal and "/" not in prog:
            reasons.append("literal_fidelity_decimal")
        elif has_frac and "/" not in prog:
            reasons.append("literal_fidelity_fraction")
    # Guard 2: Zero-output verification on counting programs
    if ans == "0" and (re.search(r"\bcount_i\s*\(", prog, re.I) or re.search(r"\bCOUNT\b", prog, re.I)):
        reasons.append("zero_output_count")
    return reasons


def eval_guards_offline(split, root, data_dir=S5B_DATA):
    """Offline evaluation of Base vs Guarded semantic gate on existing recorded ledger."""
    pub = read_json(data_dir / f"{split}_public.json")
    keys = read_json(data_dir / f"{split}_key.json")
    nt = base_run_nt(split, root, offline=True) if data_dir == S5B_DATA else _run_fresh_nt(root, offline=True)
    rows = []
    guard_events = []
    for uid, label in keys.items():
        q = pub[uid]
        s1 = nt[uid]["hyb_stage1"]
        d2 = nt[uid]["direct2048"]
        base_pass = s1["gate_pass"]
        triggers = check_extra_guards(q, s1)
        guarded_pass = base_pass and (not triggers)
        if triggers:
            guard_events.append(dict(uid=uid, group=label["group"], triggers=triggers,
                                     parc_ok=(s1["answer"] == label["answer"]),
                                     direct_ok=(d2["answer"] == label["answer"])))
        arms = {
            "direct2048": dict(answer=d2["answer"], draws=d2["draws"], route=d2["route"]),
            "parc_only": dict(answer=nt[uid]["parc_only"]["answer"], draws=nt[uid]["parc_only"]["draws"],
                              route=nt[uid]["parc_only"]["mode"]),
            "hybrid_base": dict(
                answer=s1["answer"] if base_pass else d2["answer"],
                draws=list(s1["draws"]) if base_pass else list(s1["draws"]) + list(d2["draws"]),
                route=f"parc_{s1['mode']}" if base_pass else f"escalate_{s1['mode']}",
            ),
            "hybrid_guarded": dict(
                answer=s1["answer"] if guarded_pass else d2["answer"],
                draws=list(s1["draws"]) if guarded_pass else list(s1["draws"]) + list(d2["draws"]),
                route=f"parc_{s1['mode']}" if guarded_pass else (f"guard_{'+'.join(triggers)}" if triggers else f"escalate_{s1['mode']}"),
            ),
        }
        for m, rec in arms.items():
            ds = rec["draws"]
            rows.append(dict(
                uid=uid, group=label["group"], method=m, answer=rec["answer"],
                correct=(rec["answer"] == label["answer"]), route=rec["route"],
                generated=sum(d["generated"] for d in ds),
                http_s=sum(d["seconds"] for d in ds), calls=len(ds),
            ))
    sections = {}
    for scope in ("all", "freeform_math", "exact_para"):
        sub = [r for r in rows if scope == "all" or r["group"] == scope]
        by_m = defaultdict(list)
        for r in sub:
            by_m[r["method"]].append(r)
        metrics = {
            m: dict(n=len(rs), correct=sum(r["correct"] for r in rs), accuracy=st.mean(r["correct"] for r in rs),
                    generated=st.mean(r["generated"] for r in rs), http_s=st.mean(r["http_s"] for r in rs),
                    routes=dict(Counter(r["route"] for r in rs)))
            for m, rs in by_m.items()
        }
        contrasts = {
            f"{a}-{b}": paired_stats(by_m[a], by_m[b])
            for a, b in [("hybrid_guarded", "hybrid_base"), ("hybrid_guarded", "direct2048"),
                         ("hybrid_guarded", "parc_only"), ("hybrid_base", "direct2048")]
        }
        sections[scope] = dict(metrics=metrics, contrasts=contrasts)
    return dict(split=split, sections=sections, guard_events=guard_events, rows=rows)


def build_fresh():
    """Build 16 brand-new unseen items strictly disjoint from Stages 1-5B."""
    used = set()
    for p in list(PREV_FILES) + [
        "data/stage4b/dev_hard_public.json", "data/stage4b/contest_public.json",
        "data/stage5/dev_public.json", "data/stage5/test_public.json",
        "data/stage5b/dev_public.json", "data/stage5b/test_public.json",
    ]:
        fp = Path(p)
        if fp.exists():
            for v in read_json(fp).values():
                if isinstance(v, str):
                    used.add(norm(v))
    math_pool = []
    with Path("data/public/math500.jsonl").open(encoding="utf-8") as f:
        for ln in f:
            row = json.loads(ln)
            ans = canonical_math_answer(row["answer"])
            if ans and row["level"] >= 3 and norm(row["problem"]) not in used:
                math_pool.append(dict(q=row["problem"], answer=ans, level=row["level"], subject=row["subject"]))
    rng = random.Random(550404)
    rng.shuffle(math_pool)
    by_subj = {}
    for it in math_pool:
        by_subj.setdefault(it["subject"], []).append(it)
    picked = []
    subjs = sorted(by_subj)
    while len(picked) < 8 and any(by_subj.values()):
        for s in subjs:
            if by_subj[s] and len(picked) < 8:
                picked.append(by_subj[s].pop(0))
    pub, key = {}, {}
    for i, it in enumerate(picked):
        uid = f"s5bfresh-math-{i:02d}"
        pub[uid] = it["q"]
        key[uid] = dict(answer=it["answer"], group="freeform_math", subgroup=f"L{it['level']}_{it['subject']}")
    for kind in range(4):
        for j in range(2):
            q, ans, sg = make_paraphrased_exact(kind, rng)
            uid = f"s5bfresh-exact-{kind}-{j:02d}"
            pub[uid] = q
            key[uid] = dict(answer=ans, group="exact_para", subgroup=sg)
    uids = list(pub)
    rng.shuffle(uids)
    pub = {u: pub[u] for u in uids}
    FRESH_DATA.mkdir(parents=True, exist_ok=True)
    atomic_json(FRESH_DATA / "fresh_public.json", pub)
    atomic_json(FRESH_DATA / "fresh_key.json", key)
    manifest = dict(fresh_n=len(pub),
                    digests=dict(fresh_public=digest(FRESH_DATA / "fresh_public.json"),
                                 fresh_key=digest(FRESH_DATA / "fresh_key.json")))
    atomic_json(FRESH_DATA / "manifest.json", manifest)
    return manifest


def lock_fresh(root=FRESH_ROOT, save=False):
    files = ["stage5/hybrid_gates.py", "stage5/hybrid.py", "stage5/ir.py", "stage5/parc.py",
             "data/stage5b_fresh/fresh_public.json", "data/stage5b_fresh/fresh_key.json"]
    state = {f: digest(Path(f)) for f in files}
    path = root / "fresh-freeze.json"
    if save:
        root.mkdir(parents=True, exist_ok=True)
        if path.exists():
            raise FileExistsError(path)
        atomic_json(path, dict(utc=datetime.now(timezone.utc).isoformat(), hashes=state))
    elif read_json(path)["hashes"] != state:
        raise ValueError("Stage 5B Fresh Guards freeze mismatch")


def _run_fresh_nt(root=FRESH_ROOT, offline=False):
    if (root / "fresh-freeze.json").exists():
        lock_fresh(root)
    pub = read_json(FRESH_DATA / "fresh_public.json")
    client = GrammarClient(root / "fresh-nt.jsonl", context=8192, offline=offline)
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
            print(f"s5b_fresh_nt {idx + 1}/{len(pub)}", flush=True)
    if client.used != set(client.rows):
        raise ValueError("Orphan draw in fresh-nt")
    return out


def _print_report(tag, res):
    print(f"\n=== {tag} ===")
    print("  guard_events:", res["guard_events"])
    for scope in ("all", "freeform_math", "exact_para"):
        sec = res["sections"][scope]
        print(f"  [{scope.upper()}]")
        for m, s in sec["metrics"].items():
            print(f"    {m:15s}: {s['correct']:2d}/{s['n']:2d} ({100*s['accuracy']:5.1f}%) | out={s['generated']:6.1f} s={s['http_s']:5.2f} routes={s['routes']}")
        for cname, c in sec["contrasts"].items():
            print(f"      {cname:28s}: {100*c['delta']:+6.2f} pp (W={c['wins']:2d},L={c['losses']:2d}) p={c['mcnemar_exact']:.3g} dTok={c['output_delta']:+6.1f}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("action", choices=["ablate-existing", "build-fresh", "freeze-fresh", "run-fresh", "audit-fresh"])
    p.add_argument("--save", action="store_true")
    p.add_argument("--verify-hw", action="store_true")
    args = p.parse_args()
    if args.action == "ablate-existing":
        dev_res = eval_guards_offline("dev", Path("runs/stage5b_dev_v2"))
        _print_report("DEV CHECK (runs/stage5b_dev_v2, n=8)", dev_res)
        test_res = eval_guards_offline("test", Path("evidence/stage5b/hybrid"))
        _print_report("POST-HOC ABLATION ON FROZEN s5b_test (n=32)", test_res)
        if args.save:
            atomic_json(Path("evidence/stage5b/hybrid/posthoc-guards-ablation.json"),
                        dict(dev=dict(sections=dev_res["sections"], guard_events=dev_res["guard_events"]),
                             posthoc_test=dict(sections=test_res["sections"], guard_events=test_res["guard_events"])))
    elif args.action == "build-fresh":
        print(json.dumps(build_fresh(), indent=2))
    elif args.action == "freeze-fresh":
        lock_fresh(save=True)
        print("Locked", FRESH_ROOT / "fresh-freeze.json")
    elif args.action == "run-fresh":
        _run_fresh_nt(offline=False)
    elif args.action == "audit-fresh":
        res = eval_guards_offline("fresh", FRESH_ROOT, data_dir=FRESH_DATA)
        out = dict(sections=res["sections"], guard_events=res["guard_events"])
        if args.verify_hw and (FRESH_ROOT / "fresh-nt-gpu" / "session.json").exists():
            out["hardware"] = verify_session(FRESH_ROOT / "fresh-nt-gpu", FRESH_ROOT / "fresh-nt.jsonl", native=False, ctx=8192)
        if args.save:
            write_jsonl(FRESH_ROOT / "fresh-scored.jsonl", res["rows"])
            atomic_json(FRESH_ROOT / "fresh-analysis.json", out)
        _print_report("PROSPECTIVE FRESH HELD-OUT CHECK (s5b_fresh, n=16)", res)
