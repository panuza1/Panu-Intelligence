"""Closed array operations. No general loops, code generation or dynamic evaluation."""
from math import isfinite

from scipy.optimize import Bounds, LinearConstraint, milp


def vector(a, size=None, low=0, limit=100):
    if (type(a) is not list or len(a) > limit or (size is not None and len(a) != size)
            or any(type(v) is not int or not low <= v <= 1_000_000 for v in a)):
        raise ValueError("Invalid integer vector")
    return a


def dot(a, x):
    return sum(v * bit for v, bit in zip(a, x, strict=True))


def _highs(values, rows, caps):
    res = milp([-v for v in values], integrality=1, bounds=Bounds(0, 1),
               constraints=LinearConstraint(rows, -float("inf"), caps),
               options={"time_limit": 15, "mip_rel_gap": 0.0})
    if res.status != 0 or not res.success or res.x is None:
        raise RuntimeError(f"Unresolved HiGHS solve (status {res.status})")
    if any(not isfinite(v) or min(abs(v), abs(v-1)) > 1e-6 for v in res.x):
        raise ValueError("Non-binary HiGHS witness")
    x = [round(float(v)) for v in res.x]
    value = dot(values, x)
    if (any(dot(row, x) > cap for row, cap in zip(rows, caps))
            or not all(isfinite(v) and abs(value + v) <= 1e-5 for v in (res.fun, res.mip_dual_bound))):
        raise ValueError("Inconsistent HiGHS certificate")
    return x


def _knapsack(values, weights, capacity):
    # Reverse capacity order ensures each item is used at most once, including free items.
    best = [0] * (capacity + 1)
    masks = [0] * (capacity + 1)
    for i, (value, weight) in enumerate(zip(values, weights)):
        for j in range(capacity, weight-1, -1):
            new = best[j-weight] + value
            if new > best[j]:
                best[j] = new
                masks[j] = masks[j-weight] | (1 << i)
    return [(masks[-1] >> i) & 1 for i in range(len(values))]


def execute(ir, *, force_highs=False):
    """One JSON object per call. All arrays and work budgets are bounded."""
    if type(ir) is not dict:
        raise ValueError("Expected an IR object")
    op = ir.get("op")
    if op == "pack" and set(ir) == {"op", "values", "rows", "caps"}:
        values = vector(ir["values"])
        rows = ir["rows"]
        if not values or type(rows) is not list or not 1 <= len(rows) <= 64:
            raise ValueError("Expected 1..100 items and 1..64 constraints")
        caps = vector(ir["caps"], len(rows))
        for row in rows:
            vector(row, len(values))
        dp = not force_highs and len(rows) == 1 and (caps[0]+1)*len(values) <= 5_000_000 and caps[0] <= 100_000
        x = _knapsack(values, rows[0], caps[0]) if dp else _highs(values, rows, caps)
        return dict(answer=dot(values, x), witness=x, backend="dp" if dp else "highs")
    if op == "subset_count" and set(ir) == {"op", "items", "target"}:
        items = vector(ir["items"])
        target = ir["target"]
        if type(target) is not int or not 0 <= target <= 20_000:
            raise ValueError("Invalid subset target")
        ways = [1] + [0]*target
        for item in items:
            for j in range(target, item-1, -1):
                ways[j] += ways[j-item]
        return dict(answer=ways[-1], backend="dp")
    if op == "lcs" and set(ir) == {"op", "a", "b"}:
        a, b = (vector(ir[k], low=-1_000_000, limit=512) for k in ("a", "b"))
        prev = [0]*(len(b)+1)
        for x in a:
            cur = [0]
            for j, y in enumerate(b):
                cur.append(prev[j]+1 if x == y else max(cur[-1], prev[j+1]))
            prev = cur
        return dict(answer=prev[-1], backend="dp")
    raise ValueError("Invalid operation or unexpected fields")


def separation(relaxed, row, cap):
    """Find a feasible point violating one omitted upper bound. An integer witness is definitive."""
    vector([cap])
    vector(row, len(relaxed["values"]))
    result = execute({**relaxed, "values": row})
    if result["answer"] > cap:
        return dict(excess=result["answer"]-cap, witness=result["witness"])
    return None
