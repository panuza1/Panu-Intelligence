"""Pinned external inputs. The network is used only by the explicit fetch command."""
from pathlib import Path
import re

from stage7.verify import fetch, require

ROOT = Path("data/stage7")
OR = "https://people.brunel.ac.uk/~mastjjb/jeb/orlib/files/"
NL = "https://raw.githubusercontent.com/nl4opt/nl4opt-competition/49f1e0d66b7fdcd33305a7f281c2a7c13f5620ea/generation_data/"
PINS = {
    "dev.jsonl": (NL, "6538ce1fe76861f89879672a6c9a02c8f41156952256f3cfde82c2808ba320ee"),
    "test.jsonl": (NL, "2a4a20a11935aacc99068ee4207d5265f15c0b387d4720c548c196d8ff2fcf5b"),
    "mknap2.txt": (OR, "5acd4c5eee04273f56800f95cac7ea847a95b252db3df345826ee598e646faeb"),
    "mknapcb1.txt": (OR, "53011406c49617c8fe0bd783cf4bd3f0552657a70d56529c926304f750d995c3"),
    "mkcbres.txt": (OR, "b7965362550910ce93220f0522a0f5dbd7e6e3ea30640576ba1359a4ddfe9607"),
}


def source(name):
    path = ROOT / name
    require(path, PINS[name][1])
    return path.read_text(encoding="utf-8")


def instances():
    # The two OR-Library formats put capacities in different positions.
    parts = re.split(r"\bproblem\s+(\S+\.DAT)\s+\++", source("mknap2.txt"))
    if len(parts) != 97:
        raise ValueError("Expected 48 mknap2 records")
    for name, block in zip(parts[1::2], parts[2::2]):
        m, n, *payload, optimum = map(int, block.split("+")[0].split())
        if len(payload) != n + m + n*m:
            raise ValueError(name)
        if 20 <= n <= 100:
            rows = [payload[n+m+i*n:n+m+(i+1)*n] for i in range(m)]
            yield name, dict(op="pack", values=payload[:n], caps=payload[n:n+m], rows=rows), optimum, "optimum"
    best = re.findall(r"^5\.100-(\d\d)\s+(\d+)\s*$", source("mkcbres.txt"), re.M)
    if len(best) != 30:
        raise ValueError("Missing Chu-Beasley reference")
    numbers = iter(map(int, source("mknapcb1.txt").split()))
    if next(numbers) != 30:
        raise ValueError("Truncated Chu-Beasley set")
    for i, (idx, ref) in enumerate(best):
        n, m, opt = next(numbers), next(numbers), next(numbers)
        if (n,m,opt,int(idx)) != (100,5,0,i):
            raise ValueError(idx)
        values = [next(numbers) for _ in range(n)]
        rows = [[next(numbers) for _ in range(n)] for _ in range(m)]
        caps = [next(numbers) for _ in range(m)]
        yield f"5.100-{idx}", dict(op="pack", values=values, caps=caps, rows=rows), int(ref), "best_feasible"
    if next(numbers, None) is not None:
        raise ValueError("Unexpected trailing values")


if __name__ == "__main__":
    for name, (prefix, digest) in PINS.items():
        fetch(ROOT / name, prefix+name, digest)
        print(f"{name} verified")
