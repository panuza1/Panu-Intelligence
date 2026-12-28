"""Public problem data and private scoring; no reference answer in model prompts."""
from dataclasses import dataclass, asdict
from fractions import Fraction
import ast
import hashlib
import json
import random
import re
from pathlib import Path

FAMILIES = ("countdown", "subset", "coloring", "wordmath")


@dataclass(frozen=True)
class Problem:
    id: str
    family: str
    difficulty: int
    question: str
    data: dict


@dataclass(frozen=True)
class Item:
    problem: Problem
    gold: str | None = None


@dataclass(frozen=True)
class Verdict:
    valid: bool
    score: float
    feedback: str


def final_answer(text: str) -> str:
    """Require an explicit final line, ignoring Qwen's optional think block."""
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.S)
    if "<think>" in text:
        return ""
    matches = re.findall(r"^[ \t]*FINAL:[ \t]*(\S[^\r\n]*)\r?$", text, re.M)
    return matches[-1].strip() if matches else ""


def number(answer: str) -> Fraction:
    answer = answer.strip()
    if len(answer) > 100 or not re.fullmatch(r"[+-]?(?:(?:\d+|\d{1,3}(?:,\d{3})+)(?:\.\d+)?|\d+/\d+)", answer):
        raise ValueError("Expected a number")
    return Fraction(answer.replace(",", ""))


def _expression(answer: str, numbers: list[int]) -> Fraction:
    if len(answer) > 256:
        raise ValueError("Expression too long")
    tree = ast.parse(answer, mode="eval")
    used = []

    def visit(node):
        if isinstance(node, ast.Constant) and type(node.value) is int and 0 < node.value <= 1000:
            used.append(node.value)
            return Fraction(node.value)
        if isinstance(node, ast.BinOp) and type(node.op) in (ast.Add, ast.Sub, ast.Mult, ast.Div):
            a, b = visit(node.left), visit(node.right)
            if isinstance(node.op, ast.Add):
                return a + b
            if isinstance(node.op, ast.Sub):
                return a - b
            if isinstance(node.op, ast.Mult):
                return a * b
            return a / b
        raise ValueError("Only integer literals and + - * / parentheses are allowed")

    value = visit(tree.body)
    if sorted(used) != sorted(numbers):
        raise ValueError("Use each supplied number exactly once")
    return value


def _integer_list(answer: str) -> list[int]:
    if len(answer) > 1024:
        raise ValueError("List too long")
    x = json.loads(answer)
    if not isinstance(x, list) or any(type(v) is not int for v in x):
        raise ValueError("Expected a JSON list of integers")
    return x


def verify(problem: Problem, answer: str) -> Verdict | None:
    """Only public, computable constraints. No access to Item.gold."""
    if problem.family == "wordmath":
        return None
    d = problem.data
    try:
        if problem.family == "countdown":
            val = _expression(answer, d["numbers"])
            gap = abs(val - d["target"])
            ok = gap == 0
            return Verdict(ok, 1.0 if ok else 0.8 / (1 + float(gap)),
                           "Valid expression." if ok else f"Expression evaluates to {val}, target is {d['target']}.")
        if problem.family == "subset":
            indices = _integer_list(answer)
            if len(set(indices)) != len(indices) or any(i < 0 or i >= len(d["numbers"]) for i in indices):
                raise ValueError("Indices must be unique and in range")
            val = sum(d["numbers"][i] for i in indices)
            gap = abs(val - d["target"])
            return Verdict(gap == 0, 1.0 if gap == 0 else 0.8 / (1 + gap),
                           "Valid subset." if gap == 0 else f"Selected sum is {val}, target is {d['target']}.")
        if problem.family == "coloring":
            colors = _integer_list(answer)
            if len(colors) != d["n"] or any(c < 0 or c >= d["k"] for c in colors):
                raise ValueError("Return one in-range color per vertex")
            conflicts = [(u, v) for u, v in d["edges"] if colors[u] == colors[v]]
            ok = not conflicts
            return Verdict(ok, 1.0 if ok else 0.8 * (1 - len(conflicts) / len(d["edges"])),
                           "Valid coloring." if ok else f"Conflicting edges: {conflicts[:8]}.")
    except (ValueError, SyntaxError, TypeError, ZeroDivisionError, OverflowError, RecursionError) as exc:
        return Verdict(False, 0.0, str(exc)[:200])
    raise ValueError(f"Unknown family: {problem.family}")


def correct(item: Item, answer: str) -> bool:
    verdict = verify(item.problem, answer)
    if verdict is not None:
        return verdict.valid
    try:
        return number(answer) == number(item.gold or "")
    except (ValueError, ZeroDivisionError):
        return False


def canonical(problem: Problem, answer: str) -> str:
    """Vote normalization does not check correctness."""
    try:
        if problem.family == "wordmath":
            return str(number(answer))
        if problem.family in ("subset", "coloring"):
            vals = _integer_list(answer)
            return json.dumps(sorted(vals) if problem.family == "subset" else vals)
        return re.sub(r"\s+", "", answer)
    except (ValueError, ZeroDivisionError, RecursionError):
        return answer.strip()


def _make(family: str, level: int, rng: random.Random, pid: str) -> Item:
    if family == "countdown":
        nums = [rng.randint(1, 12 + 4 * level) for _ in range(3 + level)]
        target = nums[0]
        for n in nums[1:]:
            target = target + n if rng.random() < 0.55 else target * n
        rng.shuffle(nums)
        data = {"numbers": nums, "target": target}
        q = f"Use each number in {nums} exactly once to form {target}. Allowed operators: + - * / and parentheses. Return an expression."
    elif family == "subset":
        nums = [rng.randint(1, 80 + level * 40) for _ in range(5 + 3 * level)]
        target = sum(nums[i] for i in rng.sample(range(len(nums)), 2 + level))
        data = {"numbers": nums, "target": target}
        q = f"Numbers at zero-based indices: {nums}. Find distinct indices with sum {target}. Return a JSON list of indices."
    elif family == "coloring":
        n, k = 5 + 3 * level, 3 + (level == 3)
        labels = [i % k for i in range(n)]
        rng.shuffle(labels)
        edges = [[i, j] for i in range(n) for j in range(i + 1, n)
                 if labels[i] != labels[j] and rng.random() < 0.35 + 0.12 * level]
        if not edges:
            edges = [[0, next(j for j in range(1, n) if labels[j] != labels[0])]]
        data = {"n": n, "k": k, "edges": edges}
        q = f"Color {n} vertices numbered 0 to {n-1} using colors 0 to {k-1}. Edges {edges}. Adjacent vertices must differ. Return a JSON list of {n} colors in vertex order."
    elif family == "wordmath":
        a, b, c = rng.randint(8, 70), rng.randint(2, 9), rng.randint(1, 8)
        if level == 1:
            q, gold = f"A store has {a} boxes with {b} items in each. It sells {c} individual items. How many items remain?", a*b-c
        elif level == 2:
            d = rng.randint(2, 8)
            q, gold = f"A shop buys {a} items at {b} dollars each and sells every item at {b+c} dollars. It pays a delivery fee of {d*c} dollars. What is the profit in dollars?", a*c-d*c
        else:
            d = rng.choice([2, 4, 5, 10])
            a *= d
            q, gold = f"A warehouse starts with {a} items. It ships one { {2:'half',4:'quarter',5:'fifth',10:'tenth'}[d] } of them, then receives {b} crates of {c} items. Finally it discards exactly {b} items. How many items remain?", a-a//d+b*c-b
        return Item(Problem(pid, family, level, q + " Return a single number.", {}), str(gold))
    else:
        raise ValueError(family)
    return Item(Problem(pid, family, level, q, data))


def generate(out: Path, per_cell: int, seed: int) -> dict:
    """Equal family/difficulty counts in each split, with exact prompt deduplication."""
    if per_cell < 1 or per_cell > 500:
        raise ValueError("per-cell must be in [1, 500]")
    if out.exists() and any(out.iterdir()):
        raise ValueError(f"Refusing to overwrite existing dataset: {out}")
    out.mkdir(parents=True, exist_ok=True)
    rng = random.Random(seed)
    seen = set()
    sizes = {}
    for split in ("dev", "validation", "test"):
        items = []
        for family in FAMILIES:
            for level in (1, 2, 3):
                for _ in range(per_cell):
                    for attempt in range(10000):
                        it = _make(family, level, rng, f"{split}-{len(items):05d}")
                        if it.problem.question not in seen:
                            break
                    else:
                        raise RuntimeError("Could not generate unique question")
                    seen.add(it.problem.question)
                    items.append(it)
        rng.shuffle(items)
        write_jsonl(out / f"{split}.jsonl", [asdict(x) for x in items])
        sizes[split] = len(items)
    meta = {"generator": "panu-synthetic-v1", "seed": seed, "per_cell": per_cell, "sizes": sizes,
            "sha256": {s: digest(out/f"{s}.jsonl") for s in sizes}}
    (out/"manifest.json").write_text(json.dumps(meta, indent=2)+"\n", encoding="utf-8")
    return meta


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_jsonl(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def write_jsonl(path: Path, rows: list[dict]):
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False)+"\n")


def load(path: Path) -> list[Item]:
    items = [Item(Problem(**r["problem"]), r.get("gold")) for r in read_jsonl(path)]
    if not items or len({x.problem.id for x in items}) != len(items):
        raise ValueError("Empty dataset or duplicate IDs")
    for it in items:
        if it.problem.family not in FAMILIES or it.problem.difficulty not in (1, 2, 3):
            raise ValueError("Unknown task family or difficulty")
        if it.problem.family == "wordmath":
            number(it.gold or "")
    return items


def import_gsm(source: Path, out: Path):
    """Import a locally supplied official GSM8K JSONL split. Gold is kept evaluator-side."""
    rows = read_jsonl(source)
    items = [Item(Problem(f"gsm-{i:06d}", "wordmath", 3,
                         row["question"] + "\nReturn a single number.", {}),
                  str(number(row["answer"].rsplit("####", 1)[1].strip())))
             for i, row in enumerate(rows)]
    if out.exists():
        raise ValueError("Output already exists")
    out.parent.mkdir(parents=True, exist_ok=True)
    write_jsonl(out, [asdict(x) for x in items])
    return len(items)
