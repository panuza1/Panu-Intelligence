# Evidence

The [RTX study](rtx) uses real local Qwen3-4B calls. See the [report](../docs/LOCAL_RESULTS.md) and [evidence layout and validation commands](../docs/REPLAY.md). All entries below describe the original 2026-12-28 archive.

- **Real execution, deterministic CPU only** — `classical_*` contains 180 witness-task outcomes on the generated CPU audit set (seed 8199, per-cell 20). 179 solved, 1 Countdown timeout. Subset sum and coloring each 60/60, Countdown 59/60. Word math is not applicable to these controls. This is not an LLM or frontier result.
- **Synthetic software smoke** — all `fixture_*` files and `smoke.log` use the artificial fixture backend. They contain synthetic responses and artificial token counts. No actual language model was evaluated.
- **Automated verification** — `test_log.txt` shows the unit and localhost HTTP mock API tests.

Reproduce with Python 3.11+ from the project root in fresh directories:

```sh
python -m unittest discover -s tests -v
python -m panu generate --out data/smoke --per-cell 3 --seed 903
python -m panu run --data data/smoke/dev.jsonl --out runs/smoke --backend fixture --budget 64 --calls 4
python -m panu run --data data/smoke/dev.jsonl --out runs/smoke --backend fixture --budget 64 --calls 4
python -m panu evolve --data-dir data/smoke --out runs/smoke-evolve --backend fixture --budget 64 --calls 4 --proposal model --rounds 2 --limit 12
python -m panu generate --out data/cpu-audit --per-cell 20 --seed 8199
python -m panu classical --data data/cpu-audit/test.jsonl --out runs/cpu-audit --timeout 2
```

The classical time limit is hardware dependent, so a machine can time out on a different instance. Dataset SHA256 values are in the manifest files. The real research dataset should use fresh held-out questions.
