"""Study 2A: Cross-Modal Neuro-Symbolic Verification (CM-NSV) vs Compute-Matched Self-Consistency (SC@3)."""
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
from semantics.data import Task
from semantics.field import read_answer
from semantics.run import query, direct
from semantics.solver import execute
from semantics.translator import (
    HEADER, guidance, prompt as sym_prompt, extract as extract_model,
    project, assess, translate as dp_nsv_translate, _format_trace
)
from .data import DATA, load_split
from .sandbox import canonical_math_answer

OUT = Path("evidence/stage2a")


def seed_for(uid, rep, offset=0):
    return int.from_bytes(hashlib.sha256(f"s2a:{rep}:{uid}:{offset}".encode()).digest()[:4], "big") % 2**31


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

    def draw(self, task, rep, tag, msg, cap, offset=0):
        uid = task.uid
        seed = seed_for(uid, rep, offset)
        key = hashlib.sha256(json.dumps([seed, tag, msg, cap]).encode()).hexdigest()
        self.used.add(key)
        if key not in self.rows:
            if self.offline:
                raise ValueError(f"Missing draw in offline replay: {uid} {tag}")
            text, stats = query(msg, cap, seed, native=False)
            if tag == "cot":
                saved = read_answer(text)
            elif tag == "cm_judge":
                cand = extract_model(text)
                fa = read_answer(text)
                saved = dict(candidate=cand, fallback_answer=fa["answer"])
            else:
                saved = dict(candidate=extract_model(text))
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


def cm_judge_prompt(q, best_sym, cot_ans):
    return (
        HEADER + "\nProblem:\n" + q + "\n" + guidance(q)
        + f"\nA symbolic model gave: {best_sym['source'][:280]} ({_format_trace(best_sym)})\n"
        + f"An independent step-by-step reasoning derivation gave: {cot_ans}\n"
        + "These two answers disagree. Check every entity count, unit conversion, transfer, inequality bound, "
        + "and exact question asked in 2 short lines (do NOT trust either answer blindly). "
        + "Then output the single verified symbolic model line: MODEL: ... ?target"
    )


def evaluate_item(item, rep, ledger):
    """Run coupled arms for Study 2A: direct256, sc3, sym1, dp_nsv, cm_nsv_no_judge, cm_nsv."""
    q = item.question
    t = Task(item.uid, q)
    cot_msg = direct(q)

    # 1. Neural CoT draws (coupled across direct256, sc3, cm_nsv)
    cot1 = ledger.draw(t, rep, "cot", cot_msg, 256, offset=100)
    a_c1 = cot1["answer"]

    # 2. Pure symbolic DP-NSV draws (reuses program, revision, plan, judge via same ledger!)
    dp_arms = dict(dp_nsv_translate(t, rep, ledger, budget=256))
    sym1_id = dp_arms["program"]["draws"][0]
    sym1_row = ledger.rows[sym1_id]
    t0 = time.perf_counter()
    sym1_ev = assess(project(sym1_row["candidate"], q), q)
    cpu_sym1 = time.perf_counter() - t0
    a_s1 = sym1_ev["result"]["answer"]
    s1_strong_ok = bool(a_s1) and sym1_ev["penalty"][:2] == [0, 0]

    # 3. Cross-Modal Neuro-Symbolic Verification (CM-NSV)
    cm_draws = [cot1["id"], sym1_id]
    cm_cpu = cpu_sym1
    cm_route = ""
    cm_source = sym1_ev["source"] if a_s1 else ""

    # Determine secondary symbolic candidate from DP-NSV draws ONLY if needed (charged only when used!)
    if a_c1 and a_s1 and a_c1 == a_s1:
        # Cross-modal consensus on Pass 1! Stop immediately!
        cm_ans = a_c1
        cm_nj_ans = a_c1
        cm_nj_draws = list(cm_draws)
        cm_route = "consensus_1"
    else:
        # Disagreement or one modality invalid -> draw cot2!
        cot2 = ledger.draw(t, rep, "cot", cot_msg, 256, offset=101)
        a_c2 = cot2["answer"]
        cm_draws.append(cot2["id"])

        if a_c2 and s1_strong_ok and a_c2 == a_s1:
            cm_ans = a_s1
            cm_nj_ans = a_s1
            cm_nj_draws = list(cm_draws)
            cm_route = "consensus_2_sym1"
        else:
            # Escalate symbolic side to full DP-NSV (reusing its exact draws!)
            for did in dp_arms["adaptive"]["draws"]:
                if did not in cm_draws:
                    cm_draws.append(did)
            cm_cpu += dp_arms["adaptive"]["seconds_cpu"]
            a_dp = dp_arms["adaptive"]["answer"]
            dp_src = dp_arms["adaptive"]["source"]
            t1 = time.perf_counter()
            dp_ev = assess(dp_src, q) if dp_src else dict(source="", result=dict(answer="", error="empty", variables={}), penalty=[1, 0, 0], issues=["empty"])
            cm_cpu += time.perf_counter() - t1
            dp_strong_ok = bool(a_dp) and dp_ev["penalty"][:2] == [0, 0]

            # Collect cross-modal evidence
            cots = [a for a in (a_c1, a_c2) if a]
            syms = []
            if s1_strong_ok:
                syms.append((a_s1, sym1_ev))
            if dp_strong_ok and a_dp:
                syms.append((a_dp, dp_ev))

            # Cross-modal agreement check: any answer supported by BOTH a CoT and a clean symbolic model
            sym_ans_set = {a for a, _ in syms}
            cross_hits = [a for a in cots if a in sym_ans_set]

            # Best clean symbolic model (prefer DP-NSV adaptive if clean, else sym1)
            best_sym = dp_ev if dp_strong_ok else (sym1_ev if s1_strong_ok else None)

            if cross_hits:
                chosen = majority_vote(cross_hits)
                cm_ans = cm_nj_ans = chosen
                cm_nj_draws = list(cm_draws)
                cm_source = dp_src if a_dp == chosen else sym1_ev["source"]
                cm_route = "cross_modal_vote"
            elif best_sym is None:
                # Both symbolic paradigms failed -> fall back cleanly to CoT (draw cot3 if cot1 != cot2)
                if a_c1 and a_c1 == a_c2:
                    cm_ans = cm_nj_ans = a_c1
                    cm_nj_draws = list(cm_draws)
                    cm_route = "sym_failed_cot_agree"
                else:
                    cot3 = ledger.draw(t, rep, "cot", cot_msg, 256, offset=102)
                    cm_draws.append(cot3["id"])
                    cm_ans = cm_nj_ans = majority_vote([a_c1, a_c2, cot3["answer"]])
                    cm_nj_draws = list(cm_draws)
                    cm_route = "sym_failed_cot_sc3"
                cm_source = ""
            elif not cots:
                # Both CoTs failed/truncated -> trust clean exact symbolic model!
                cm_ans = cm_nj_ans = best_sym["result"]["answer"]
                cm_nj_draws = list(cm_draws)
                cm_source = best_sym["source"]
                cm_route = "cot_failed_sym"
            else:
                # Genuine cross-modal conflict: clean symbolic model != CoT answer(s)!
                # No-judge ablation: if 2 clean sym agree & CoTs split -> pick sym; else if CoTs agree -> pick CoT; else sym
                if a_s1 and a_dp and a_s1 == a_dp and s1_strong_ok and dp_strong_ok and a_c1 != a_c2:
                    cm_nj_ans = a_dp
                elif a_c1 and a_c1 == a_c2:
                    cm_nj_ans = a_c1
                else:
                    cm_nj_ans = best_sym["result"]["answer"]
                cm_nj_draws = list(cm_draws)

                # If 2 independent clean symbolic paradigms agree AND CoTs are split, trust symbolic consensus!
                if a_s1 and a_dp and a_s1 == a_dp and s1_strong_ok and dp_strong_ok and a_c1 != a_c2:
                    cm_ans = a_dp
                    cm_source = best_sym["source"]
                    cm_route = "sym_consensus_over_split_cot"
                else:
                    # Run Cross-Modal Exact-Trace Adjudication!
                    cot_rep = a_c1 if (a_c1 == a_c2 or not a_c2) else f"{a_c1} (and {a_c2})"
                    jmsg = cm_judge_prompt(q, best_sym, cot_rep)
                    jrow = ledger.draw(t, rep, "cm_judge", jmsg, 128, offset=103)
                    cm_draws.append(jrow["id"])
                    t2 = time.perf_counter()
                    jev = assess(project(jrow["candidate"], q), q) if jrow["candidate"] else None
                    cm_cpu += time.perf_counter() - t2
                    if jev and jev["result"]["answer"] and jev["penalty"][:2] == [0, 0]:
                        cm_ans = jev["result"]["answer"]
                        cm_source = jev["source"]
                        cm_route = "cm_judge_sym"
                    elif jrow.get("fallback_answer") in set(cots) | sym_ans_set:
                        cm_ans = jrow["fallback_answer"]
                        cm_source = best_sym["source"] if cm_ans == best_sym["result"]["answer"] else ""
                        cm_route = "cm_judge_fallback"
                    else:
                        cm_ans = cm_nj_ans
                        cm_source = best_sym["source"] if cm_ans == best_sym["result"]["answer"] else ""
                        cm_route = "cm_judge_default"

    # 4. Compute-matched SC@3 baseline (always draws cot1, cot2, cot3)
    cot2_sc = ledger.draw(t, rep, "cot", cot_msg, 256, offset=101)
    cot3_sc = ledger.draw(t, rep, "cot", cot_msg, 256, offset=102)
    sc3_ans = majority_vote([cot1["answer"], cot2_sc["answer"], cot3_sc["answer"]])

    def pack(method, ans, draw_ids, cpu_s=0.0, src="", route=""):
        ds = [ledger.rows[d] for d in draw_ids]
        return dict(
            uid=item.uid, rep=rep, method=method, answer=ans, source=src, route=route,
            draws=draw_ids, calls=len(ds),
            prompt=sum(d["prompt"] for d in ds),
            generated=sum(d["generated"] for d in ds),
            http_s=sum(d["seconds"] for d in ds),
            cpu_s=cpu_s,
            length=any(d["finish"] == "length" for d in ds),
        )

    return [
        pack("direct256", a_c1, [cot1["id"]], route=cot1.get("route", "")),
        pack("sc3", sc3_ans, [cot1["id"], cot2_sc["id"], cot3_sc["id"]]),
        pack("sym1", dp_arms["projected"]["answer"], dp_arms["projected"]["draws"],
             cpu_s=dp_arms["projected"]["seconds_cpu"], src=dp_arms["projected"]["source"]),
        pack("dp_nsv", dp_arms["adaptive"]["answer"], dp_arms["adaptive"]["draws"],
             cpu_s=dp_arms["adaptive"]["seconds_cpu"], src=dp_arms["adaptive"]["source"]),
        pack("cm_nsv_no_judge", cm_nj_ans, cm_nj_draws, cpu_s=cm_cpu, src=cm_source, route=cm_route),
        pack("cm_nsv", cm_ans, cm_draws, cpu_s=cm_cpu, src=cm_source, route=cm_route),
    ]


def lock(root):
    files = ["stage2/cm_nsv.py", "stage2/data.py", "stage2/gpu.py",
             "semantics/solver.py", "semantics/translator.py", "semantics/field.py"]
    state = dict(
        source={f: digest(Path(f)) for f in files},
        data={n: digest(DATA / f"{n}.json") for n in ("s2a_public", "s2a_key")},
    )
    path = root / "freeze.json"
    if path.exists():
        if read_json(path)["state"] != state:
            raise ValueError("Changed inputs for Study 2A")
    else:
        root.mkdir(parents=True, exist_ok=True)
        atomic_json(path, dict(utc=datetime.now(timezone.utc).isoformat(), state=state))


def run_study(root=OUT, offline=False, rep=73):
    lock(root)
    items = load_split("s2a")
    ledger = Ledger(root / "draws.jsonl", offline=offline)
    rows = []
    for i, item in enumerate(items):
        rows.extend(evaluate_item(item, rep, ledger))
        if not offline and ((i + 1) % 12 == 0 or i + 1 == len(items)):
            print(f"s2a {i + 1}/{len(items)}", flush=True)
    if ledger.used != set(ledger.rows):
        raise ValueError("Orphan draw in Study 2A ledger")
    return rows


def paired_stats(xs, ys, key="correct"):
    lx, ly = {r["uid"]: r for r in xs}, {r["uid"]: r for r in ys}
    diffs, d_tok, d_s = [], [], []
    groups = defaultdict(list)
    for uid in sorted(lx):
        d = int(lx[uid][key]) - int(ly[uid][key])
        diffs.append(d)
        d_tok.append(lx[uid]["generated"] - ly[uid]["generated"])
        d_s.append(lx[uid]["http_s"] - ly[uid]["http_s"])
        groups[lx[uid]["group"]].append(d)

    def boot(vals):
        rng = random.Random(813)
        n = len(vals)
        res = sorted(sum(rng.choices(vals, k=n)) / n for _ in range(10000))
        return [res[250], res[9749]]

    w, v = diffs.count(1), diffs.count(-1)
    p = min(1.0, 2 * sum(math.comb(w + v, i) for i in range(min(w, v) + 1)) / 2 ** (w + v))
    out = dict(n=len(diffs), delta=st.mean(diffs), wins=w, losses=v,
               bootstrap95=boot(diffs), mcnemar_exact=p,
               output_delta=st.mean(d_tok), http_s_delta=st.mean(d_s))
    if len(groups) == 6 and all(k.startswith("fresh") for k in groups):
        out["template_bootstrap95"] = boot([st.mean(vs) for vs in groups.values()])
    return out


def summarize(rows, root=OUT, save=False):
    keys = read_json(DATA / "s2a_key.json")
    questions = read_json(DATA / "s2a_public.json")
    for r in rows:
        info = keys[r["uid"]]
        r["group"] = info["group"]
        r["suite"] = "gsm" if info["group"] == "gsm" else "fresh"
        r["correct"] = r["answer"] == info["answer"]
        if r["suite"] == "fresh" and r["method"] in ("sym1", "dp_nsv", "cm_nsv"):
            src = r["source"]
            q = questions[r["uid"]]
            ok_orig = bool(src) and execute(src, q)["answer"] == r["answer"] and bool(r["answer"])
            probes = [execute(src, q, p["values"])["answer"] if ok_orig else "" for p in info["probes"]]
            r["probe_hits"] = sum(a == p["answer"] for a, p in zip(probes, info["probes"], strict=True))
            r["robust"] = r["correct"] and r["probe_hits"] == 3

    def agg(rs):
        n = len(rs)
        hits = sum(r["correct"] for r in rs)
        out = dict(
            n=n, correct=hits, accuracy=hits / n,
            invalid=sum(not r["answer"] for r in rs),
            length=sum(r["length"] for r in rs),
            calls=st.mean(r["calls"] for r in rs),
            input=st.mean(r["prompt"] for r in rs),
            output=st.mean(r["generated"] for r in rs),
            mean_s=st.mean(r["http_s"] for r in rs),
            solves_per_1k_output=1000 * (hits / n) / st.mean(r["generated"] for r in rs),
            routes=dict(Counter(r["route"] for r in rs if r["route"])),
        )
        if all("robust" in r for r in rs):
            out["robust"] = sum(r["robust"] for r in rs)
        return out

    sections = {}
    for suite in ("gsm", "fresh", "all"):
        sub = [r for r in rows if suite == "all" or r["suite"] == suite]
        by_m = defaultdict(list)
        for r in sub:
            by_m[r["method"]].append(r)
        pairs = [("cm_nsv", "direct256"), ("cm_nsv", "sc3"), ("cm_nsv", "dp_nsv"),
                 ("cm_nsv", "cm_nsv_no_judge"), ("sc3", "direct256"), ("dp_nsv", "direct256"),
                 ("dp_nsv", "sc3")]
        contrasts = {f"{a}-{b}": paired_stats(by_m[a], by_m[b]) for a, b in pairs}
        sections[suite] = dict(metrics={m: agg(rs) for m, rs in by_m.items()}, contrasts=contrasts)

    if save:
        write_jsonl(root / "scored.jsonl", rows)
        atomic_json(root / "analysis.json", sections)
    return sections


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("action", choices=["freeze", "run", "measure"])
    p.add_argument("--root", type=Path, default=OUT)
    p.add_argument("--save", action="store_true")
    args = p.parse_args()
    if args.action == "freeze":
        lock(args.root)
        print("Locked", args.root / "freeze.json")
    elif args.action == "run":
        run_study(args.root, offline=False)
    elif args.action == "measure":
        rows = run_study(args.root, offline=True)
        sec = summarize(rows, args.root, save=args.save)
        for suite in ("gsm", "fresh", "all"):
            print(f"\n=== S2A {suite.upper()} ===")
            for m, s in sec[suite]["metrics"].items():
                rob = f" robust={s['robust']}/{s['n']}" if "robust" in s else ""
                print(f"  {m:16s}: {s['correct']:3d}/{s['n']:3d} ({100*s['accuracy']:5.1f}%) | "
                      f"calls={s['calls']:.2f} out={s['output']:5.1f} s={s['mean_s']:4.2f}{rob}")
            for cname, c in sec[suite]["contrasts"].items():
                print(f"    {cname:22s}: {100*c['delta']:+6.2f} pp (W={c['wins']:2d},L={c['losses']:2d}) "
                      f"95%=[{100*c['bootstrap95'][0]:+5.1f},{100*c['bootstrap95'][1]:+5.1f}] p={c['mcnemar_exact']:.3g} dTok={c['output_delta']:+6.1f}")
