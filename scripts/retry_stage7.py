"""Exploratory longer solves of the eight unresolved rows. Never replace the primary ledger."""
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
from unittest.mock import patch

from scipy.optimize import milp
from stage7.experiment import probe
from stage7.external import instances
from stage7.verify import clean, git


def retry(case):
    def longer(*args, **kwargs):
        kwargs["options"]["time_limit"] = 120
        return milp(*args,**kwargs)
    try:
        with patch("stage7.ir.milp", longer):
            result = probe(*case)
    except RuntimeError as exc:
        result = dict(uid=case[0], unresolved=str(exc))
    print(case[0], result.get("answer","unresolved"),flush=True)
    return result


if __name__ == "__main__":
    clean()
    primary = json.loads(Path("evidence/stage7/primary.json").read_text(encoding="utf-8"))["or_library"]["rows"]
    missing = {d["uid"] for d in primary if "unresolved" in d}
    cases = [case for case in instances() if case[0] in missing]
    if len(cases) != len(missing) or len(cases) != 8:
        raise ValueError("Unexpected retry scope")
    with ProcessPoolExecutor(max_workers=6) as workers:
        rows = list(workers.map(retry,cases))
    results = dict(code=git("log","-1","--format=%H","--","scripts/retry_stage7.py"),
                   budget_seconds_per_solve=120, rows=rows)
    path = Path("runs/longer.json")
    path.parent.mkdir(exist_ok=True)
    with path.open("x",encoding="utf-8",newline="\n") as f:
        json.dump(results, f, indent=2)
        f.write("\n")
