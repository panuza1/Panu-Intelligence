# Reproduce the RTX 3050 study

Use Windows PowerShell in the project root. The recorded environment used Windows, Python 3.13.14 and PyArrow 26.0.1. Only importing the AIME parquet requires PyArrow. The other commands use the standard library. Keep Windows line endings for the generated JSONL and the exact archived source bytes. Digests are byte-sensitive and JSONL writers use platform newlines.

## Rebuild inputs, then audit with no inference

The importers download missing files from pinned public revisions, then check SHA-256. Existing files in `data/public` are reused. Recreating inputs rewrites the study-specific generated splits. `panu.results` also uses two public GPT-4 logs and rechecks their hashes. The derived dataset files and third-party inputs are excluded from the distribution archive.

```powershell
python -m unittest discover -s tests -v
python -m pip install pyarrow==26.0.1  # only if missing
python -m panu.game24
python -m panu.aime26 prepare
python -m panu.transfer prepare
python -m panu.audit --save evidence/rtx/replay.json
python -m panu.results
python -m panu.transfer replay
python -m panu.telemetry --save evidence/rtx/telemetry.json
python -m panu.diagnostics
```

The audit reconstructs prompts, seeded policies, actions and stopping decisions using the real saved responses, fails on missing calls, and compares regenerated reports and rows to the archive. The transfer replay scores both sides of each recorded equation. The archived reader compared Python integer keys against serialized JSON strings. The corrected offline reader is pinned in transfer/replay_lock.json, along with the original freeze digest. The saved transfer.py.txt is the inference-time version. The correction never applies to live runs on a frozen directory. The results command recomputes the CPU ablations, rescoring, summaries and intervals. It preserves the original CPU wall times on successful replay. The telemetry check independently compares the entire generated-token sequence with the server timing log for each completed session. These checks verify internal consistency. They cannot authenticate third-party model authorship or guarantee a new GPU sampling run will give identical answers.

## Run live in a fresh tree

Keep the existing Algorithm Lab files in their adjacent directory. The launcher looks for `../Panu-Algorithm-Lab/runs/llama/Qwen3-4B-Q4_K_M.gguf` and `b13758/llama-server.exe` under that same llama directory. For another location insert `--lab D:/path/to/llama` immediately after `panu.gpu`. The lab's docs/REPLAY.md describes obtaining the pinned files if needed. No downloads or changes to that project are made by the launcher.

Use a fresh output root and free loopback port 18086. First run the three input builders above. For calibration, generate the data once. Skip generation if that exact calibration split already exists. 

```powershell
python -m panu generate --out data/calibration --seed 6029 --per-cell 1
python -m panu.gpu runs/repeat/dev-gpu panu run --data data/calibration/dev.jsonl --out runs/repeat/pilot --methods long adaptive --budget 192 --calls 3 --limit 6
python -m panu.gpu runs/repeat/compact-gpu panu run --data data/calibration/dev.jsonl --out runs/repeat/compact --methods long adaptive --budget 192 --calls 3 --limit 6 --compact
python -m panu.gpu --thinking runs/repeat/think-gpu panu run --data data/calibration/dev.jsonl --out runs/repeat/think --methods long --budget 192 --calls 3 --limit 6
```

Use each step once in order. Check the exit code before advancing. The freeze commands bind the input digests, implementation and current policy values. A fresh run can use different sampled policies and responses.

```powershell
python -m panu.gpu runs/repeat/tune-gpu panu.study tune --out runs/repeat/game24
python -m panu.study freeze --out runs/repeat/game24
python -m panu.gpu runs/repeat/test-gpu panu.study test --out runs/repeat/game24
python -m panu classical --data data/game24/test.jsonl --out runs/repeat/game24/classical --timeout 2
python -m panu.results --root runs/repeat/game24
python -m panu.aime26 freeze --out runs/repeat/aime26
python -m panu.gpu runs/repeat/aime-gpu panu.aime26 test --out runs/repeat/aime26
python -m panu.transfer freeze --out runs/repeat/transfer
python -m panu.gpu runs/repeat/transfer-gpu panu.transfer test --out runs/repeat/transfer
python -m panu.audit --root runs/repeat
python -m panu.transfer replay --out runs/repeat/transfer
python -m panu.telemetry --root runs/repeat --save runs/repeat/telemetry.json
python -m panu.diagnostics --root runs/repeat --figure runs/repeat/effects.svg
```

For an interrupted inference step use the same study output and a fresh telemetry directory such as `runs/repeat/test-gpu-2`. Completed draws and rows resume. A failed in-flight request can cost unrecorded compute. Telemetry validation assumes one uninterrupted session per stage. For interrupted sessions keep all logs and account for the restart separately. Never run two writers in the same directory.

The observed MathArena row is archived in `evidence/rtx/aime26/board.json`. To capture the leaderboard again use `python -m panu.aime26 board --out runs/repeat/aime26` after freezing. It reuses a local `data/public/board.json` if present. The live table can change. The application records a digest, row and cell classes. It does not access other models' reasoning or request frontier completions.

## Evidence layout

- `evidence/rtx/*-gpu` contains startup settings, timestamps, total device samples and llama.cpp logs. The first `pilot-gpu` stopped before inference because layer counts were absent at log level 3. `dev-gpu` is the completed original pilot.
- `game24/tune` contains each proposal, acceptance decision, training and validation rows, coverage ranking, and a shared request ledger. Per-policy tuning cost includes common draws.
- `game24/test/<seed>` contains method-level rows and deterministic seeded order. Identical winning policies produce duplicate *logical* decisions. Count the shared `requests.jsonl` to measure actual work.
- `game24/analysis.json` contains three-seed means, per-seed counts, compute costs and paired intervals. The decompose diagnostic is in `test/42/diagnostic`. CPU search witnesses are in `controls.jsonl`. The original independent solver is in `classical`.
- `game24/gpt4.json` gives exact per-puzzle rescoring counts and URLs. No GPT-4 output enters Qwen prompts or search.
- `aime26/single` and `transfer` contain the additional tests. Reported `seconds` for methods include measured HTTP time on replayed draws. They are estimates of stand-alone online cost. Session `workload_s` is actual benchmark elapsed time including bookkeeping, excluding server load and the initial file hash.
