"""Extract numeric bound directions from raw English. A partial contract, without variable binding."""
from collections import Counter
from decimal import Decimal
import re

NUMBER = r"(?<![\w.])(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?(?:\s*%)?(?!\w|-\w)"
BASIC = {"at least": ">=", "at most": "<="}
EXPANDED = {**BASIC,
    "no less than": ">=", "not less than": ">=", "a minimum of": ">=", "minimum of": ">=",
    "no fewer than": ">=", "must be at least": ">=", "no more than": "<=", "not more than": "<=",
    "at a maximum of": "<=", "a maximum of": "<=", "maximum of": "<=", "cannot exceed": "<=",
    "must not exceed": "<=", "up to": "<=", "limited to": "<=", "exactly": "=",
}


def number(raw):
    s = str(raw).replace(",", "").replace(" ", "")
    return format(Decimal(s.rstrip("%")).normalize(), "f") + ("%" if s.endswith("%") else "")


def extract(text, arm="context"):
    rules = BASIC if arm == "literal" else EXPANDED
    prefix = "|".join(sorted(rules, key=len, reverse=True))
    pairs = []
    for clause in re.split(r"[;!?]|\.(?!\d)", " ".join(text.lower().split())):
        for match in re.finditer(NUMBER, clause):
            left, right = clause[:match.start()], clause[match.end():]
            cue = re.search(rf"\b({prefix})\s*\$?\s*$", left)
            if cue:
                op = rules[cue[1]]
            elif arm == "context" and (
                re.search(r"\b(?:budget|capacity|limit|maximum)(?: of| is| to)?\s*\$?\s*$", left)
                or re.search(r"\b(?:has|have|there are|can spend|only has|has only)\s*\$?\s*$", left)
                or (re.search(r"\bavailable\b", right) and not re.search(r"\b(?:per|each)\b", right))
            ):
                op = "<="
            else:
                continue
            pairs.append((op, number(match[0])))
    return Counter(pairs)
