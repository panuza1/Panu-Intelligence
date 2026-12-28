"""Strictly disjoint dataset builders for Stage 2A (GSM8K + Fresh) and Stage 2B (MATH-500 L4-5)."""
from dataclasses import dataclass
import json
from pathlib import Path
import random
import re

from panu.tasks import digest, number, read_jsonl
from panu.benchmark import read_json
from semantics.data import fresh, quantities, INPUTS
from .sandbox import canonical_math_answer

DATA = Path("data/stage2")
OLD_RTX_FREEZE = Path("evidence/rtx/transfer/freeze.json")
OLD_S1_PUBLIC = Path("data/semantic/public.json")


@dataclass(frozen=True)
class Item:
    uid: str
    question: str
    group: str


def _write_json(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes((json.dumps(obj, ensure_ascii=False, indent=2) + "\n").encode())


def build_all():
    """Build strictly disjoint Stage 2A and Stage 2B dev & test splits."""
    gsm_path = Path("data/public/gsm8k.jsonl")
    math_path = Path("data/public/math500.jsonl")
    if digest(gsm_path) != INPUTS["gsm8k.jsonl"][1]:
        raise ValueError("GSM8K source digest mismatch")
    if digest(math_path) != INPUTS["math500.jsonl"][1]:
        raise ValueError("MATH-500 source digest mismatch")

    gsm = read_jsonl(gsm_path)
    math = read_jsonl(math_path)
    rtx_ids = set(read_json(OLD_RTX_FREEZE)["plan"]["ids"])
    s1_pub = read_json(OLD_S1_PUBLIC)
    s1_ids = set(s1_pub.keys())
    s1_questions = set(s1_pub.values())

    used_gsm_questions = {
        r["question"].strip()
        for i, r in enumerate(gsm)
        if f"gsm-{i:06d}" in rtx_ids or f"gsm-{i:06d}" in s1_ids
    }
    unused_gsm_idx = [i for i, r in enumerate(gsm) if r["question"].strip() not in used_gsm_questions]

    # --- Study 2A Held-Out Split: 120 BRAND-NEW unseen GSM8K + 48 BRAND-NEW Fresh (6 families x 8) ---
    rng_2a = random.Random(920631)
    pub_2a, key_2a = {}, {}
    seen_q = set(used_gsm_questions) | set(s1_questions)

    for i in rng_2a.sample(unused_gsm_idx, 120):
        uid = f"gsm-{i:06d}"
        q = gsm[i]["question"].strip()
        if q in seen_q or uid in key_2a or uid in rtx_ids or uid in s1_ids:
            raise ValueError(f"GSM overlap: {uid}")
        seen_q.add(q)
        pub_2a[uid] = q
        key_2a[uid] = dict(answer=str(number(gsm[i]["answer"].split("####")[-1])), group="gsm", probes=[])

    for f in range(6):
        seen_vals = set()
        for i in range(8):
            variants = []
            while len(variants) < 4:
                q, y = fresh(f, rng_2a)
                vals = quantities(q)
                if q in seen_q or vals in seen_vals or y in [v[1] for v in variants] or len(vals) != len(set(vals)):
                    continue
                seen_vals.add(vals)
                variants.append((q, y))
            q0, y0 = variants[0]
            seen_q.add(q0)
            uid = f"s2fresh-{f * 8 + i:02d}"
            probes = [dict(values=list(quantities(oq)), answer=str(oy)) for oq, oy in variants[1:]]
            pub_2a[uid] = q0
            key_2a[uid] = dict(answer=str(number(str(y0))), group=f"fresh{f}", probes=probes)

    uids_2a = list(pub_2a.keys())
    rng_2a.shuffle(uids_2a)
    pub_2a = {u: pub_2a[u] for u in uids_2a}

    # --- Study 2B: Disjoint MATH-500 Level 4-5 Exact-Numeric Dev (20) & Held-Out Test (80) ---
    rng_2b = random.Random(950405)
    pool_by_level = {4: [], 5: []}
    for r in math:
        uid = r["unique_id"]
        if uid in s1_ids or "[asy]" in r["problem"] or len(r["problem"]) > 900:
            continue
        if r["level"] not in (4, 5):
            continue
        ans = canonical_math_answer(r["answer"])
        if not ans:
            continue
        pool_by_level[r["level"]].append((uid, r["problem"].strip(), ans, r["level"], r["subject"]))

    dev_math_pub, dev_math_key = {}, {}
    test_math_pub, test_math_key = {}, {}
    audit_math = []
    for lv in (4, 5):
        items = list(pool_by_level[lv])
        rng_2b.shuffle(items)
        if len(items) < 50:
            raise ValueError(f"Insufficient unused MATH level {lv}: {len(items)}")
        for uid, q, ans, level, subj in items[:10]:
            dev_math_pub[uid] = q
            dev_math_key[uid] = dict(answer=ans, group=f"math{level}", subject=subj)
        test_slice = items[10:50]
        for uid, q, ans, level, subj in test_slice:
            test_math_pub[uid] = q
            test_math_key[uid] = dict(answer=ans, group=f"math{level}", subject=subj)
        audit_math.extend(uid for uid, *_ in test_slice[:10])

    # Shuffle test order
    uids_2b = list(test_math_pub.keys())
    rng_2b.shuffle(uids_2b)
    test_math_pub = {u: test_math_pub[u] for u in uids_2b}

    # Verify strict pairwise disjointness
    assert not (set(pub_2a) & rtx_ids)
    assert not (set(pub_2a) & s1_ids)
    assert not (set(dev_math_pub) & s1_ids)
    assert not (set(test_math_pub) & s1_ids)
    assert not (set(dev_math_pub) & set(test_math_pub))

    _write_json(DATA / "s2a_public.json", pub_2a)
    _write_json(DATA / "s2a_key.json", key_2a)
    _write_json(DATA / "s2b_dev_public.json", dev_math_pub)
    _write_json(DATA / "s2b_dev_key.json", dev_math_key)
    _write_json(DATA / "s2b_test_public.json", test_math_pub)
    _write_json(DATA / "s2b_test_key.json", test_math_key)
    _write_json(DATA / "s2b_audit.json", audit_math)

    manifest = dict(
        s2a_n=len(pub_2a),
        s2b_dev_n=len(dev_math_pub),
        s2b_test_n=len(test_math_pub),
        s2b_audit_n=len(audit_math),
        digests={
            name: digest(DATA / f"{name}.json")
            for name in ("s2a_public", "s2a_key", "s2b_dev_public", "s2b_dev_key",
                         "s2b_test_public", "s2b_test_key", "s2b_audit")
        },
    )
    _write_json(DATA / "manifest.json", manifest)
    return manifest


def load_split(prefix):
    pub = read_json(DATA / f"{prefix}_public.json")
    return [Item(uid=k, question=q, group="gsm" if k.startswith("gsm-") else "fresh" if k.startswith("s2fresh-") else "math")
            for k, q in pub.items()]


if __name__ == "__main__":
    print(json.dumps(build_all(), indent=2))
