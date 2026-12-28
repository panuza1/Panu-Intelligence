"""Bounded public search over four-leaf expression trees, with and without a model."""
import ast
from fractions import Fraction
from itertools import combinations
import random
import time

from .tasks import verify


def trees():
    """All 15 unordered binary trees on four indexed leaves, balanced first."""
    for j in range(1, 4):
        yield ((0, j), tuple(i for i in range(1, 4) if i != j))
    for a, b in combinations(range(4), 2):
        for c in range(4):
            if c not in (a, b):
                yield (((a, b), c), 6-a-b-c)


TREES = list(trees())


def grouping(nums, answer):
    """Ignore predicted operators. Match the first compatible tree, including ties."""
    if not answer or len(answer) > 256:
        return None

    def signature(node):
        if isinstance(node, ast.Constant) and type(node.value) is int:
            return str(node.value)
        if isinstance(node, ast.BinOp) and isinstance(node.op, (ast.Add, ast.Sub, ast.Mult, ast.Div)):
            return "(" + ",".join(sorted((signature(node.left), signature(node.right)))) + ")"
        raise ValueError

    def lookup(t):
        return str(nums[t]) if type(t) is int else "(" + ",".join(sorted(map(lookup, t))) + ")"

    try:
        key = signature(ast.parse(answer, mode="eval").body)
    except (ValueError, SyntaxError, RecursionError):
        return None
    return next((i for i, t in enumerate(TREES) if lookup(t) == key), None)


def values(tree, nums):
    """Exact arithmetic. Generate at most 6^3 root values for one grouping."""
    if type(tree) is int:
        n = nums[tree]
        yield Fraction(n), str(n)
        return
    left, right = tree
    rhs = list(values(right, nums))
    for a, x in values(left, nums):
        for b, y in rhs:
            yield a+b, f"({x}+{y})"
            yield a*b, f"({x}*{y})"
            yield a-b, f"({x}-{y})"
            yield b-a, f"({y}-{x})"
            if b:
                yield a/b, f"({x}/{y})"
            if a:
                yield b/a, f"({y}/{x})"


def witness(nums, i, target):
    count = 0
    for val, expression in values(TREES[i], nums):
        count += 1
        if val == target:
            return expression, count
    return "", count


def learn_order(problems):
    """At each round, cover as many remaining dev puzzles as possible."""
    start = time.perf_counter()
    cover = [set() for _ in TREES]
    nodes = 0
    for problem in problems:
        nums = sorted(problem.data["numbers"])
        for i in range(len(TREES)):
            expr, n = witness(nums, i, problem.data["target"])
            nodes += n
            if expr:
                cover[i].add(problem.id)
    remaining = set(range(len(TREES)))
    covered, history = set(), []
    while remaining:
        win = max(remaining, key=lambda i: (len(cover[i]-covered), -i))
        remaining.remove(win)
        history.append(dict(index=win, newly_covered=len(cover[win]-covered)))
        covered |= cover[win]
    return dict(order=[r["index"] for r in history], rounds=history, nodes=nodes,
                seconds=time.perf_counter()-start)


def search(p, order, cap, candidate=None, seed=None):
    start = time.perf_counter()
    nums = sorted(p.data["numbers"])
    if p.family != "countdown" or len(nums) != 4 or sorted(order) != list(range(15)) or cap not in range(1,16):
        raise ValueError("Expected four leaves and a bounded permutation of 15 groupings")
    order = list(order)
    if seed is not None:
        random.Random(f"{p.id}:{seed}").shuffle(order)
    predicted = None
    if candidate is not None:
        predicted = grouping(nums, candidate)
        if predicted is not None:
            order.remove(predicted)
            order.insert(0, predicted)
    tried, nodes = [], 0
    for i in order[:cap]:
        tried.append(i)
        expr, n = witness(nums, i, p.data["target"])
        nodes += n
        if expr:
            if not verify(p, expr).valid:
                raise RuntimeError("Invalid generated witness")
            break
    return dict(answer=expr, groupings=tried, predicted=predicted, nodes=nodes,
                cpu_wall_s=time.perf_counter()-start)
