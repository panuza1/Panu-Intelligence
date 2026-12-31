"""Fail-closed v1 replay plus the Stage 7 commit gate. Run from repository root."""
import argparse
from contextlib import chdir
from hashlib import sha256
import json
from pathlib import Path
import shutil
import subprocess
from tempfile import TemporaryDirectory
from urllib.request import urlopen

from panu.benchmark import read_json
from panu.tasks import read_jsonl
from scripts import verify_stage6_audit as audit
from semantics.data import INPUTS
from stage3.data import AIME, AIME_HASH

BASE = "184b9028af72defea9ed6aa25c9d5f7541982b6b"


def git(*args):
    return subprocess.check_output(["git", *args], text=True).strip()


def clean():
    if git("rev-parse", "--show-prefix") or git("status", "--porcelain", "-uall"):
        raise ValueError("Use a clean checkout at its root")
    git("merge-base", "--is-ancestor", BASE, "HEAD")
    if git("diff", "--no-renames", "--diff-filter=DMRTUXB", "--name-only", BASE):
        raise ValueError("Audited v1 files changed")


def frozen():
    clean()
    commits = git("log", "--diff-filter=A", "--format=%H", "--", "stage7/FREEZE.md").splitlines()
    if len(commits) != 1 or git("diff", "--name-only", commits[0], "--",
                                ".", ":(exclude)evidence/stage7/**", ":(exclude)evidence/stage7b/**",
                                ":(exclude)docs/STAGE7*.md", ":(exclude)stage7/verify.py"):
        raise ValueError("Missing or changed pre-run Stage 7 commit")
    # The release adds the second evidence directory. Pin this verifier at that amendment.
    release = git("log", "--diff-filter=A", "--format=%H", "--", "docs/STAGE7_RELEASE.md").splitlines()
    if len(release) != 1 or git("diff", "--name-only", release[0], "--", "stage7/verify.py"):
        raise ValueError("Missing or changed release verifier")
    return commits[0]


def require(path, digest):
    if path.is_symlink() or not path.is_file() or audit.sha256_file(path) != digest:
        raise ValueError(f"Missing or mismatched file: {path}")


def fetch(path, url, digest):
    if not path.exists():
        with urlopen(url, timeout=90) as response:
            data = response.read()
        if sha256(data).hexdigest() != digest:
            raise ValueError(f"Source digest mismatch: {url}")
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("xb") as f:
            f.write(data)
    require(path, digest)


def prepare():
    """Rebuild in isolation. Only install missing data files with their exact pinned bytes."""
    from semantics import data as s1
    from stage2 import data as s2
    from stage3 import data as s3
    from stage4 import data as s4, finite_study
    from stage4b import data as s4b
    from stage5 import data as s5, hybrid_data, hybrid_gates, ood

    sources = {**INPUTS, "aime25.parquet": (AIME, AIME_HASH)}
    inputs = [Path("data/public") / name for name in sources]
    for path in inputs:
        fetch(path, *sources[path.name])
    hashes = {k: v for _, file, _ in audit.FREEZES for k, v in read_json(Path(file))["hashes"].items()
              if k.startswith("data/")}
    with TemporaryDirectory() as tmp:
        # finite_study.prepare writes a manifest. Keep that write outside the checkout.
        prereq = read_json(Path("evidence/stage4/finite-freeze.json"))
        for src in inputs + [s1.OLD, Path("evidence/stage2b/scored.jsonl")] + [
                Path(k) for k in prereq if not k.startswith("data/")]:
            dst = Path(tmp) / src
            dst.parent.mkdir(exist_ok=True, parents=True)
            shutil.copyfile(src, dst)
        with chdir(tmp):
            finite_study.ROOT.mkdir(parents=True)
            for build in (s1.build, s2.build_all, s3.build, s4.build, finite_study.prepare,
                          s4b.build_all, s5.build_all, hybrid_data.build_all, hybrid_gates.build_fresh, ood.build_all):
                build()
        for name, expected in hashes.items():
            dest = Path(name)
            # Windows text output was frozen with CRLF. Never normalize an existing file.
            raw = (Path(tmp) / name).read_bytes().replace(b"\r\n", b"\n").replace(b"\n", b"\r\n")
            if sha256(raw).hexdigest() != expected:
                raise ValueError(f"Regeneration failed: {name}")
            if not dest.exists():
                dest.parent.mkdir(parents=True, exist_ok=True)
                with dest.open("xb") as f:
                    f.write(raw)
            require(dest, expected)
    print(f"Reconstructed {len(hashes)} unique pinned data files")


def strict():
    checked = decisions = 0
    for label, file, sessions in audit.FREEZES:
        manifest = Path(file)
        hashes = read_json(manifest)["hashes"]
        for name, digest in hashes.items():
            require(Path(name), digest)
            checked += 1
        for session in sessions:
            if read_json(Path(session))["returncode"] != 0:
                raise ValueError(f"Unsuccessful session: {session}")
        key_file, = [Path(k) for k in hashes if k.endswith("_key.json")]
        keys = read_json(key_file)
        if label == "5D bt_cas":
            keys = {u: k for u, k in keys.items() if k["group"] == "aime"}
        ledger, = manifest.parent.glob("*scored.jsonl")
        rows = read_jsonl(ledger)
        methods = {r["method"] for r in rows}
        pairs = {(r["uid"], r["method"]) for r in rows}
        if len(rows) != len(pairs) or pairs != {(u, m) for u in keys for m in methods}:
            raise ValueError(f"Incomplete or duplicate scores in {ledger}")
        for r in rows:
            if r["correct"] is not (r["answer"] == keys[r["uid"]]["answer"]):
                raise ValueError(f"Bad score: {r['uid']} {r['method']}")
        decisions += len(rows)
    if (checked, decisions) != (42, 1090):
        raise ValueError("Unexpected freeze or decision count")
    if not (audit.verify_freezes() and audit.verify_hardware() and audit.verify_highs()):
        raise ValueError("Archived audit failed")
    print(f"Strict PASS: {checked} hash entries, {decisions} rescored decisions")


def frontier(live=False):
    from stage4b.frontier import OUT, DATA, read
    keys = read_json(DATA / "contest_key.json")
    ids = {u for u, k in keys.items() if k["group"] == "aime"}
    ref = read_json(OUT)
    if len(ids) != 9 or len(ref["results"]) != 9 or ids != {r["uid"] for r in ref["results"]}:
        raise ValueError("Unmatched AIME items")
    correct = [0] * 4
    for item in ref["results"]:
        uid = item["uid"]
        if live and read(uid, keys) != item:
            raise ValueError(f"Trace changed: {uid}")
        if len(item["runs"]) != 4 or not all(
                a["parsed"] and a["answer"] == a["publisher_answer"]
                for a in item["runs"]):
            raise ValueError(f"Reference mismatch: {uid}")
        for i, run in enumerate(item["runs"]):
            hit = run["answer"] == keys[uid]["answer"]
            if hit != run["correct"]:
                raise ValueError(f"Reference score mismatch: {uid}")
            correct[i] += hit
    rows = read_jsonl(OUT.parent / "scored.jsonl") + read_jsonl(Path("evidence/stage5d/bt_cas/contest-scored.jsonl"))
    local = {}
    for r in rows:
        if r["uid"] in ids:
            local.setdefault(r["method"], {})[r["uid"]] = int(r["answer"] == keys[r["uid"]]["answer"])
    if len(local) != 10 or any(set(x) != ids for x in local.values()):
        raise ValueError("Local item sets differ")
    return dict(items=sorted(ids), reference=ref["model"], reference_each_draw=correct,
                local_correct={m: sum(x.values()) for m, x in local.items()})


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--prepare", action="store_true", help="fetch pinned sources and rebuild missing data")
    parser.add_argument("--traces", action="store_true", help="fetch/reuse and verify nine original MathArena pages")
    args = parser.parse_args()
    clean()
    if args.prepare:
        prepare()
    strict()
    print(json.dumps(frontier(args.traces), sort_keys=True))
