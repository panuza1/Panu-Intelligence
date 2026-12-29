"""Diverse 6-family combinatorial, constraint-optimization, and number-theory benchmark for Stage 5 PARC.

Disjoint from all Stages 1-4B datasets. Produces:
- s5_dev  : 12 items (6 families x 2) for experience-memory distillation and pilot checks.
- s5_test : 60 items (6 families x 10) for frozen held-out confirmatory evaluation.
"""
from itertools import product, permutations
import json
import math
from pathlib import Path
import random
import re

from panu.benchmark import atomic_json, read_json
from panu.tasks import digest
from stage4b.data import make_finite_item

DATA = Path("data/stage5")


def make_alldiff_item(r):
    """Family 4: 4 distinct integer assignments (ALLDIFF) with forbidden pair and cost optimization."""
    slots = r.randint(5, 7)  # 0..slots-1 (or 1..slots)
    lo, hi = 1, slots
    costs = [r.randrange(2, 11) for _ in range(4)]
    weights = [r.randrange(2, 9) for _ in range(4)]
    forbid_val = r.randint(lo, hi)
    min_sum = r.randint(10, min(4 * hi - 4, 18))
    mode = r.choice(["MIN", "COUNT"])
    feasible = []
    for row in permutations(range(lo, hi + 1), 4):
        if row[0] == forbid_val or row[1] >= row[2]:
            continue
        if sum(row) < min_sum:
            continue
        feasible.append(row)
    if not feasible:
        return make_alldiff_item(r)
    if mode == "COUNT":
        q = (f"Assign four distinct integers a, b, c, d each from {lo} to {hi} inclusive. "
             f"Require a != {forbid_val}, b < c, and a + b + c + d >= {min_sum}. "
             "How many valid ordered assignments (a, b, c, d) exist?")
        return q, str(len(feasible))
    else:
        ans = min(sum(c * x for c, x in zip(costs, row)) for row in feasible)
        q = (f"Assign four distinct integers a, b, c, d each from {lo} to {hi} inclusive. "
             f"Require a != {forbid_val}, b < c, and a + b + c + d >= {min_sum}. "
             f"The total cost is {costs[0]}*a + {costs[1]}*b + {costs[2]}*c + {costs[3]}*d. "
             "What is the minimum possible total cost?")
        return q, str(ans)


def make_nt_item(r):
    """Family 5: Number theory & modular arithmetic (CRT/coprime sums, prime-residue counts, modular recurrences)."""
    kind = r.randrange(4)
    if kind == 0:
        # Sum of integers in [1, N] satisfying two congruences and coprimality
        m1 = r.choice([5, 7, 8, 9, 11])
        m2 = r.choice([m for m in [4, 6, 7, 9, 10, 13] if math.gcd(m, m1) == 1])
        r1, r2 = r.randrange(m1), r.randrange(m2)
        k = r.choice([3, 5, 6, 7, 10])
        N = r.randint(400, 1800)
        ans = sum(n for n in range(1, N + 1) if n % m1 == r1 and n % m2 == r2 and math.gcd(n, k) == 1)
        q = (f"Find the sum of all integers n from 1 to {N} inclusive such that "
             f"n leaves remainder {r1} when divided by {m1}, leaves remainder {r2} when divided by {m2}, "
             f"and gcd(n, {k}) = 1.")
        return q, str(ans)
    elif kind == 1:
        # Count primes in [A, B] with modular residue condition
        A = r.randint(20, 180)
        B = r.randint(500, 2000)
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
        q = (f"How many prime numbers p between {A} and {B} inclusive satisfy p = {rem} (mod {m})?")
        return q, str(ans)
    elif kind == 2:
        # Modular power + modular inverse + totient/divisor expression
        base = r.randint(3, 19)
        exp = r.randint(500, 9999)
        mod = r.choice([97, 101, 103, 127, 257, 503, 997])
        a = r.randint(2, mod - 2)
        c = r.randint(120, 900)
        # Compute (base^exp + inv(a, mod) + totient(c)) mod mod
        val = (pow(base, exp, mod) + pow(a, -1, mod)) % mod
        ans = val
        q = (f"Let x be the remainder when {base}^{exp} is divided by the prime {mod}, "
             f"and let y be the modular inverse of {a} modulo {mod} (with 0 <= y < {mod}). "
             f"What is (x + y) mod {mod}?")
        return q, str(ans)
    else:
        # 2nd-order modular recurrence with huge index N (tests cycle detection!)
        a0, a1 = r.randint(1, 9), r.randint(1, 9)
        c1, c2, c0 = r.randint(1, 5), r.randint(1, 5), r.randint(0, 7)
        mod = r.choice([29, 37, 41, 53, 61, 73, 89, 97])
        N = r.randint(50000, 5000000)
        # Independent cycle-detected reference
        state = (a0 % mod, a1 % mod)
        seen = {state: 0}
        seq = [a0 % mod, a1 % mod]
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
                period = step - start
                ans = seq[start + (N - start) % period]
                break
            seen[state] = step
        q = (f"A sequence is defined by a_0 = {a0}, a_1 = {a1}, and "
             f"a_k = ({c1}*a_{{k-1}} + {c2}*a_{{k-2}} + {c0}) mod {mod} for k >= 2. "
             f"What is a_{N}?")
        return q, str(ans)


def _gen_family(fam, rng):
    if fam < 4:
        return make_finite_item(fam, rng)
    if fam == 4:
        return make_alldiff_item(rng)
    return make_nt_item(rng)


FAM_NAMES = ("weighted_count", "modular_count", "vendor_mincost", "quad_opt", "alldiff_assign", "nt_modular")


def build_all():
    seen = set()
    for p in (Path("data/stage4/finite-public.json"), Path("data/stage4b/finite_public.json")):
        if p.exists():
            seen.update(read_json(p).values())

    rng = random.Random(550101)
    splits = {}
    for split_name, per_fam in (("dev", 2), ("test", 10)):
        pub, key = {}, {}
        for fam, fname in enumerate(FAM_NAMES):
            for i in range(per_fam):
                while True:
                    q, ans = _gen_family(fam, rng)
                    if q not in seen:
                        seen.add(q)
                        break
                uid = f"s5{split_name}-{fam}-{i:02d}"
                pub[uid] = q
                key[uid] = dict(answer=ans, group=fname, family=fam)
        uids = list(pub)
        rng.shuffle(uids)
        pub = {u: pub[u] for u in uids}
        splits[f"{split_name}_public"] = pub
        splits[f"{split_name}_key"] = key

    DATA.mkdir(parents=True, exist_ok=True)
    for name, obj in splits.items():
        atomic_json(DATA / f"{name}.json", obj)
    manifest = dict(
        dev_n=len(splits["dev_public"]),
        test_n=len(splits["test_public"]),
        families=list(FAM_NAMES),
        digests={name: digest(DATA / f"{name}.json") for name in splits},
    )
    atomic_json(DATA / "manifest.json", manifest)
    return manifest


if __name__ == "__main__":
    print(json.dumps(build_all(), indent=2))
