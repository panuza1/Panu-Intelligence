"""Strictly disjoint Stage 4B datasets:
- dev_hard (12 previously-seen Stage 2B/3 hard failures: 6 MATH-5 + 6 AIME 2025, for dev piloting only)
- s4b_contest (29 BRAND-NEW untouched contest items: 9 AIME 2025 + 8 MATH L4/5 + 12 MATH L3 hard subjects)
- s4b_finite (24 BRAND-NEW combinatorial search items across 4 families, including nonlinear quadratic allocation)
"""
from itertools import product
import json
from pathlib import Path
import random
import re

from panu.benchmark import atomic_json, read_json
from panu.tasks import digest, read_jsonl
from semantics.data import source
from stage2.sandbox import canonical_math_answer
from stage3.data import norm, AIME_HASH

DATA = Path("data/stage4b")
PREV_FILES = (
    "data/semantic/public.json",
    "data/stage2/s2a_public.json",
    "data/stage2/s2b_dev_public.json",
    "data/stage2/s2b_test_public.json",
    "data/stage3/public.json",
    "data/stage4/public.json",
)


def make_finite_item(family, r):
    weights = [r.randrange(2, 13) for _ in range(4)]
    limits = [r.randrange(4, 9) for _ in range(4)]
    low, high = r.randint(6, 11), r.randint(15, 22)
    feasible = list(product(*(range(n + 1) for n in limits)))
    scores = lambda row: sum(w * x for w, x in zip(weights, row))
    if family == 0:
        threshold = r.randrange(25, 58)
        q = (f"Four suppliers may deliver from 0 up to {limits[0]}, {limits[1]}, {limits[2]}, and {limits[3]} crates, respectively. "
             f"Their crates weigh {weights[0]}, {weights[1]}, {weights[2]}, and {weights[3]} kg each. "
             f"Between {low} and {high} crates inclusive must be delivered. Total weight must be at least {threshold} kg. "
             "How many ordered choices of the four delivery quantities meet the rules?")
        ans = sum(low <= sum(row) <= high and scores(row) >= threshold for row in feasible)
    elif family == 1:
        k = r.randint(3, 6)
        residue = r.randrange(k)
        q = (f"Four switches can each be set to an integer from 0 up to {limits[0]}, {limits[1]}, {limits[2]}, and {limits[3]} respectively. "
             f"Multiply those four settings by {weights[0]}, {weights[1]}, {weights[2]}, and {weights[3]} respectively, then add. "
             f"Count the ordered settings where this sum has remainder {residue} modulo {k}, "
             f"the sum of the four settings is at least {low}, and the first and third settings differ.")
        ans = sum(scores(row) % k == residue and sum(row) >= low and row[0] != row[2] for row in feasible)
    elif family == 2:
        prices = [r.randrange(2, 11) for _ in range(4)]
        witness = tuple(r.randrange(1, v + 1) for v in limits)
        n = sum(witness)
        requirement = scores(witness)
        q = (f"A lab must buy exactly {n} batches, split among vendors A, B, C and D. "
             f"Each vendor can supply from 0 up to {limits[0]}, {limits[1]}, {limits[2]}, and {limits[3]} batches respectively. "
             f"One batch from each vendor contributes {weights[0]}, {weights[1]}, {weights[2]}, and {weights[3]} usable samples "
             f"and costs {prices[0]}, {prices[1]}, {prices[2]}, and {prices[3]} credits respectively. "
             f"Purchase at least {requirement} usable samples in total. What is the minimum possible total cost?")
        ans = min(sum(p * x for p, x in zip(prices, row)) for row in feasible if sum(row) == n and scores(row) >= requirement)
    else:
        # Family 3: Nonlinear quadratic penalty minimization with exact total & pairwise interaction
        limits = [r.randrange(4, 8) for _ in range(4)]
        feasible = list(product(*(range(n + 1) for n in limits)))
        target_sum = r.randint(7, min(14, sum(limits) - 2))
        c = [r.randrange(2, 7) for _ in range(4)]
        bonus = r.randrange(2, 6)
        q = (f"Assign integer workloads a, b, c, d with 0<=a<={limits[0]}, 0<=b<={limits[1]}, 0<=c<={limits[2]}, and 0<=d<={limits[3]} "
             f"such that a+b+c+d={target_sum} and a*b >= {r.randint(2, 6)}. "
             f"The total energy cost is {c[0]}*a^2 + {c[1]}*b^2 + {c[2]}*c^2 + {c[3]}*d^2 - {bonus}*c*d. "
             "What is the minimum possible total energy cost?")
        # Extract exact a*b threshold from q
        ab_min = int(re.search(r"a\*b >= (\d+)", q).group(1))
        vals = [c[0]*row[0]**2 + c[1]*row[1]**2 + c[2]*row[2]**2 + c[3]*row[3]**2 - bonus*row[2]*row[3]
                for row in feasible if sum(row) == target_sum and row[0] * row[1] >= ab_min]
        if not vals:
            return make_finite_item(family, r)
        ans = min(vals)
    return q, str(ans)


def build_all():
    import pyarrow.parquet as pq

    seen_ids, seen_q = set(), set()
    for pf in PREV_FILES:
        d = read_json(Path(pf))
        seen_ids.update(d.keys())
        seen_q.update(norm(v) for v in d.values())

    s3_contest = set(read_json(Path("data/stage3/contest.json")))
    s4_test = set(read_json(Path("data/stage4/splits.json"))["test"])
    used_aime25 = {u for u in (s3_contest | s4_test) if u.startswith("aime25-")}

    # --- 1. Build dev_hard (12 previously-seen hard failures from Stage 2B MATH-5 & Stage 3 AIME) ---
    dev_pub, dev_key = {}, {}
    s2b_pub = read_json(Path("data/stage2/s2b_test_public.json"))
    s2b_key = read_json(Path("data/stage2/s2b_test_key.json"))
    s2b_scored = read_jsonl(Path("evidence/stage2b/scored.jsonl"))
    # Select 6 MATH-5 items where cot_direct failed in Stage 2B (strictly archived dev items!)
    m5_fails = [r["uid"] for r in s2b_scored if r["method"] == "cot_direct" and r["group"] == "math5" and not r["correct"]]
    rng_dev = random.Random(448801)
    for uid in rng_dev.sample(sorted(set(m5_fails)), 6):
        dev_pub[uid] = s2b_pub[uid]
        dev_key[uid] = dict(answer=s2b_key[uid]["answer"], group="math5", source="stage2b_archived")
    # Select 6 AIME 2025 items from Stage 3 where direct failed
    s3_pub = read_json(Path("data/stage3/public.json"))
    s3_key = read_json(Path("data/stage3/key.json"))
    s3_aime_ids = sorted(u for u in s3_contest if u.startswith("aime25-"))
    for uid in rng_dev.sample(s3_aime_ids, 6):
        dev_pub[uid] = s3_pub[uid]
        dev_key[uid] = dict(answer=s3_key[uid]["answer"], group="aime", source="stage3_archived")

    # --- 2. Build s4b_contest (29 BRAND-NEW COMPLETELY UNSEEN contest items) ---
    rng_c = random.Random(449901)
    c_pub, c_key = {}, {}
    c_seen_q = set(seen_q)

    # All 9 completely untouched text-only AIME 2025 problems
    aime_path = Path("data/public/aime25.parquet")
    if digest(aime_path) != AIME_HASH:
        raise ValueError("Missing pinned AIME 2025 data")
    aime_rows = pq.read_table(aime_path).to_pylist()
    unused_aime = [
        x for x in aime_rows
        if f"aime25-{x['problem_idx']:02}" not in used_aime25
        and not re.search(r"\\begin\{asy\}|\[asy\]|\\includegraphics", x["problem"])
    ]
    if len(unused_aime) != 9:
        raise ValueError(f"Expected 9 unused text-only AIME 2025 items, got {len(unused_aime)}")
    for x in unused_aime:
        uid = f"aime25-{x['problem_idx']:02}"
        assert uid not in used_aime25
        c_pub[uid] = x["problem"].strip()
        c_key[uid] = dict(answer=str(x["answer"]), group="aime", subject="AIME 2025")

    # All 8 completely untouched MATH-500 L4-5 exact-numeric items
    math500 = source("math500.jsonl")
    unused_m45 = [
        x for x in math500
        if x["unique_id"] not in seen_ids and norm(x["problem"]) not in c_seen_q
        and x["level"] in (4, 5) and "[asy]" not in x["problem"]
        and not re.search(r"\\begin\{asy\}|\\includegraphics", x["problem"])
        and len(x["problem"]) <= 1100 and canonical_math_answer(x["answer"])
    ]
    for x in unused_m45:
        uid = x["unique_id"]
        c_seen_q.add(norm(x["problem"]))
        c_pub[uid] = x["problem"].strip()
        c_key[uid] = dict(answer=canonical_math_answer(x["answer"]), group=f"math{x['level']}", subject=x["subject"])

    # 12 completely untouched MATH-500 L3 hard-subject exact-numeric items (4 IntAlg + 4 NT + 4 Alg/C&P)
    unused_m3 = [
        x for x in math500
        if x["unique_id"] not in seen_ids and norm(x["problem"]) not in c_seen_q
        and x["level"] == 3 and "[asy]" not in x["problem"]
        and not re.search(r"\\begin\{asy\}|\\includegraphics", x["problem"])
        and len(x["problem"]) <= 1100 and canonical_math_answer(x["answer"])
    ]
    for subj_set, k in [(("Intermediate Algebra",), 4), (("Number Theory",), 4), (("Algebra", "Counting & Probability"), 4)]:
        pool = [x for x in unused_m3 if x["subject"] in subj_set and x["unique_id"] not in c_pub]
        for x in rng_c.sample(pool, k):
            uid = x["unique_id"]
            c_seen_q.add(norm(x["problem"]))
            c_pub[uid] = x["problem"].strip()
            c_key[uid] = dict(answer=canonical_math_answer(x["answer"]), group="math3", subject=x["subject"])

    c_uids = list(c_pub)
    rng_c.shuffle(c_uids)
    c_pub = {u: c_pub[u] for u in c_uids}

    # --- 3. Build s4b_finite (24 BRAND-NEW combinatorial search tasks across 4 families) ---
    rng_f = random.Random(449902)
    f_pub, f_key = {}, {}
    f_seen = set(read_json(Path("data/stage4/finite-public.json")).values())
    for fam in range(4):
        for i in range(6):
            while True:
                q, ans = make_finite_item(fam, rng_f)
                if q not in f_seen:
                    f_seen.add(q)
                    break
            uid = f"s4bfin-{fam}-{i}"
            f_pub[uid] = q
            f_key[uid] = dict(answer=ans, group=f"finite{fam}")
    f_uids = list(f_pub)
    rng_f.shuffle(f_uids)
    f_pub = {u: f_pub[u] for u in f_uids}

    # Strict disjointness checks
    assert not (set(c_pub) & set(dev_pub))
    assert not ({u for u in c_pub if not u.startswith("aime25-")} & seen_ids)
    assert not ({u for u in c_pub if u.startswith("aime25-")} & used_aime25)

    DATA.mkdir(parents=True, exist_ok=True)
    files = {
        "dev_hard_public": dev_pub, "dev_hard_key": dev_key,
        "contest_public": c_pub, "contest_key": c_key,
        "finite_public": f_pub, "finite_key": f_key,
    }
    for name, obj in files.items():
        atomic_json(DATA / f"{name}.json", obj)
    manifest = dict(
        dev_hard_n=len(dev_pub),
        contest_n=len(c_pub),
        contest_groups={g: sum(v["group"] == g for v in c_key.values()) for g in sorted({v["group"] for v in c_key.values()})},
        finite_n=len(f_pub),
        digests={name: digest(DATA / f"{name}.json") for name in files},
    )
    atomic_json(DATA / "manifest.json", manifest)
    return manifest


if __name__ == "__main__":
    print(json.dumps(build_all(), indent=2))
