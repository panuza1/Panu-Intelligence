"""Stage 5B Heterogeneous Benchmark Builder:
Combines genuinely untouched competition math (MATH-500 L3-L5, disjoint from Stages 1-4B)
with freshly paraphrased exact combinatorial, optimization, and number-theory problems
(zero template-word overlap with Stage 5 PARC's regex cues).

Splits:
- hybrid_dev  : 8 items (4 untouched MATH-500 L3-L5 + 4 paraphrased exact problems)
- hybrid_test : 32 items (16 untouched MATH-500 L3-L5 + 16 paraphrased exact problems)
"""
from itertools import permutations, product
import json
import math
from pathlib import Path
import random

from panu.benchmark import atomic_json, read_json
from panu.tasks import digest
from stage2.sandbox import canonical_math_answer
from stage3.data import norm
from stage4b.data import PREV_FILES

DATA = Path("data/stage5b")


def make_paraphrased_exact(kind, r):
    """4 diverse exact families phrased in fresh domains (no 'suppliers'/'switches'/'vendors')."""
    if kind == 0:
        # Paraphrased finite-domain counting with modular + sum + inequality constraints
        caps = [r.randrange(4, 8) for _ in range(4)]
        mults = [r.randrange(2, 12) for _ in range(4)]
        m = r.randint(3, 7)
        rem = r.randrange(m)
        min_tot = r.randint(6, 12)
        feasible = [row for row in product(*(range(c + 1) for c in caps))
                    if sum(w * x for w, x in zip(mults, row)) % m == rem
                    and sum(row) >= min_tot and row[0] != row[3]]
        q = (f"Four power relays p, q, r, s can each be dialed to an integer level from 0 up to "
             f"{caps[0]}, {caps[1]}, {caps[2]}, and {caps[3]} respectively. "
             f"Their weighted load is {mults[0]}*p + {mults[1]}*q + {mults[2]}*r + {mults[3]}*s. "
             f"How many ordered level tuples (p, q, r, s) have weighted load leaving remainder {rem} "
             f"modulo {m}, total level p + q + r + s >= {min_tot}, and p != s?")
        return q, str(len(feasible)), "para_mod_count"
    elif kind == 1:
        # Paraphrased quadratic/linear integer optimization
        caps = [r.randrange(4, 7) for _ in range(4)]
        qa = [r.randrange(2, 7) for _ in range(4)]
        cross = r.randrange(2, 6)
        witness = tuple(r.randrange(1, c) for c in caps)
        tot = sum(witness)
        min_prod = max(2, witness[0] * witness[1] - 1)
        feasible = [row for row in product(*(range(c + 1) for c in caps))
                    if sum(row) == tot and row[0] * row[1] >= min_prod]
        ans = min(qa[0]*a*a + qa[1]*b*b + qa[2]*c*c + qa[3]*d*d - cross*b*c for a, b, c, d in feasible)
        q = (f"Four server clusters receive integer task counts x, y, z, w with "
             f"0 <= x <= {caps[0]}, 0 <= y <= {caps[1]}, 0 <= z <= {caps[2]}, 0 <= w <= {caps[3]}. "
             f"They must handle x + y + z + w = {tot} tasks in total with x * y >= {min_prod}. "
             f"The heat penalty is {qa[0]}*x^2 + {qa[1]}*y^2 + {qa[2]}*z^2 + {qa[3]}*w^2 - {cross}*y*z. "
             "What is the minimum possible heat penalty?")
        return q, str(ans), "para_quad_opt"
    elif kind == 2:
        # Paraphrased distinct assignment (ALLDIFF) optimization
        hi = r.randint(5, 7)
        costs = [r.randrange(2, 10) for _ in range(4)]
        ban = r.randint(1, hi)
        min_s = r.randint(11, min(4 * hi - 4, 17))
        feasible = [row for row in permutations(range(1, hi + 1), 4)
                    if row[0] != ban and row[2] < row[3] and sum(row) >= min_s]
        if not feasible:
            return make_paraphrased_exact(kind, r)
        ans = min(sum(c * x for c, x in zip(costs, row)) for row in feasible)
        q = (f"Pick four pairwise distinct integer badge IDs u, v, w, t from 1 to {hi} inclusive "
             f"such that u != {ban}, w < t, and u + v + w + t >= {min_s}. "
             f"What is the smallest possible value of {costs[0]}*u + {costs[1]}*v + {costs[2]}*w + {costs[3]}*t?")
        return q, str(ans), "para_alldiff_opt"
    else:
        # Paraphrased exact number theory (coprime congruence sum, prime count, or modular recurrence)
        sub = r.randrange(3)
        if sub == 0:
            A, B = r.randint(30, 150), r.randint(600, 1900)
            m = r.choice([4, 6, 8, 10, 12])
            rem = r.choice([x for x in range(1, m) if math.gcd(x, m) == 1])
            def is_p(n):
                if n < 2: return False
                d = 2
                while d * d <= n:
                    if n % d == 0: return False
                    d += 1
                return True
            ans = sum(1 for n in range(A, B + 1) if is_p(n) and n % m == rem)
            q = (f"Count all prime integers p with {A} <= p <= {B} whose remainder upon division by {m} is {rem}.")
            return q, str(ans), "para_nt"
        elif sub == 1:
            m1 = r.choice([5, 7, 9, 11])
            m2 = r.choice([m for m in [4, 6, 8, 10, 13] if math.gcd(m, m1) == 1])
            r1, r2 = r.randrange(m1), r.randrange(m2)
            k = r.choice([3, 5, 7])
            N = r.randint(500, 1600)
            ans = sum(n for n in range(1, N + 1) if n % m1 == r1 and n % m2 == r2 and math.gcd(n, k) == 1)
            q = (f"Compute the sum of every integer n in the range 1 <= n <= {N} satisfying "
                 f"n = {r1} (mod {m1}), n = {r2} (mod {m2}), and gcd(n, {k}) = 1.")
            return q, str(ans), "para_nt"
        else:
            b0, b1 = r.randint(1, 8), r.randint(1, 8)
            c1, c2, c0 = r.randint(1, 5), r.randint(1, 5), r.randint(0, 6)
            mod = r.choice([31, 43, 47, 59, 67, 79, 83])
            N = r.randint(80000, 4000000)
            state = (b0 % mod, b1 % mod)
            seen = {state: 0}
            seq = [b0 % mod, b1 % mod]
            ans = None
            for step in range(1, N + 1):
                nxt = (c1 * state[1] + c2 * state[0] + c0) % mod
                state = (state[1], nxt)
                seq.append(nxt)
                if step + 1 == N:
                    ans = nxt
                    break
                if state in seen:
                    start = seen[state]
                    ans = seq[start + (N - start) % (step - start)]
                    break
                seen[state] = step
            q = (f"Define the integer sequence b_0 = {b0}, b_1 = {b1}, and "
                 f"b_k = ({c1}*b_{{k-1}} + {c2}*b_{{k-2}} + {c0}) mod {mod} for all k >= 2. "
                 f"Find the exact value of b_{N}.")
            return q, str(ans), "para_nt"


def build_all():
    used = set()
    for p in list(PREV_FILES) + ["data/stage4b/dev_hard_public.json", "data/stage4b/contest_public.json"]:
        fp = Path(p)
        if fp.exists():
            for v in read_json(fp).values():
                if isinstance(v, str):
                    used.add(norm(v))
    for p in ("data/stage5/dev_public.json", "data/stage5/test_public.json"):
        fp = Path(p)
        if fp.exists():
            for v in read_json(fp).values():
                used.add(norm(v))

    # Load all genuinely untouched numeric MATH-500 L3-L5 items
    math_pool = []
    with Path("data/public/math500.jsonl").open(encoding="utf-8") as f:
        for ln in f:
            row = json.loads(ln)
            ans = canonical_math_answer(row["answer"])
            if ans and row["level"] >= 3 and norm(row["problem"]) not in used:
                math_pool.append(dict(q=row["problem"], answer=ans, level=row["level"], subject=row["subject"]))

    rng = random.Random(550202)
    rng.shuffle(math_pool)
    # Stratified draw prioritizing diverse subjects across L3-L5
    by_subj = {}
    for item in math_pool:
        by_subj.setdefault(item["subject"], []).append(item)
    ordered_math = []
    subjs = sorted(by_subj)
    while len(ordered_math) < 20 and any(by_subj.values()):
        for s in subjs:
            if by_subj[s] and len(ordered_math) < 20:
                ordered_math.append(by_subj[s].pop(0))
    dev_math, test_math = ordered_math[:4], ordered_math[4:20]

    splits = {}
    for split_name, m_items, n_per_kind in (("dev", dev_math, 1), ("test", test_math, 4)):
        pub, key = {}, {}
        for i, it in enumerate(m_items):
            uid = f"s5b{split_name}-math-{i:02d}"
            pub[uid] = it["q"]
            key[uid] = dict(answer=it["answer"], group="freeform_math",
                            subgroup=f"L{it['level']}_{it['subject']}")
        for kind in range(4):
            for j in range(n_per_kind):
                q, ans, sg = make_paraphrased_exact(kind, rng)
                uid = f"s5b{split_name}-exact-{kind}-{j:02d}"
                pub[uid] = q
                key[uid] = dict(answer=ans, group="exact_para", subgroup=sg)
        uids = list(pub)
        rng.shuffle(uids)
        splits[f"{split_name}_public"] = {u: pub[u] for u in uids}
        splits[f"{split_name}_key"] = key

    DATA.mkdir(parents=True, exist_ok=True)
    for name, obj in splits.items():
        atomic_json(DATA / f"{name}.json", obj)
    manifest = dict(
        dev_n=len(splits["dev_public"]),
        test_n=len(splits["test_public"]),
        digests={name: digest(DATA / f"{name}.json") for name in splits},
    )
    atomic_json(DATA / "manifest.json", manifest)
    return manifest


if __name__ == "__main__":
    print(json.dumps(build_all(), indent=2))
