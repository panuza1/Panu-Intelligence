# Panu Intelligence — handoff

**Updated 2026-12-28 | v0.1 research framework READY | real LLM campaign PENDING**

## Goal and constraints

Investigate whether a frozen local Qwen3-4B Q4_K_M can match or beat an explicitly identified frontier model on selected verifiable tasks through adaptive compute, verification and bounded recursive controller improvement. RTX 3050 Laptop GPU with 4 GB VRAM, 32 GB RAM, Python 3.11+, Windows/Ubuntu target. No GB10, mandatory paid APIs or weight updates.

## Current state

| Phase | Status | Evidence |
|---|---|---|
| 0 Literature and hypotheses | Complete initial review | docs/RESEARCH.md |
| 1 Tasks, model client, baselines | Implemented, tested | panu/tasks.py, backend.py, engine.py |
| 2 Adaptive search and public verifier | Implemented, tested | adaptive and ablations |
| 3 Bounded controller evolution | Implemented, fixture-tested | panu/evolve.py, state and tuning cost |
| 4 Reproducible evaluation | Implemented, tested | checkpoint rows, paired reports, import/export |
| 5 Real local-model pilot | Pending hardware/model | no llama-server or CUDA in authoring environment |
| 6 Frontier benchmark and conclusions | Pending real responses | no performance claim |

Final test suite passed 13 tests, including actual local HTTP mock integration, strict token-cap checks and resume after a simulated backend interruption. Fixture smoke produced 288 unique task-method records across eight methods. Two model-proposal fixture evolution rounds completed. All fixture output is synthetic.

Classical CPU witness reference measured 179 correct out of 180 (99.4%), with one Countdown timeout at two seconds per task. This shows that the generated witness suite is mostly solvable through conventional search, so harder distributions/benchmarks are needed for a strong frontier claim. Classical output is not language-model performance.

## Resume immediately

Extract ZIP. Stay in the project root. Read README.md for platform-specific setup and docs/RESEARCH.md for the scientific protocol.

```sh
python -m unittest discover -s tests -v
python -m panu generate --out data/research --per-cell 5 --seed 2026
```

Start llama.cpp in a separate terminal after installing a CUDA-compatible build.

```sh
llama-server -hf Qwen/Qwen3-4B-GGUF:Q4_K_M --alias qwen3-4b --host 127.0.0.1 --port 8080 -c 4096 -ngl 16 -np 1 --jinja
```

In another terminal:

```sh
python -m panu run --data data/research/dev.jsonl --out runs/real-pilot --limit 6 --methods direct long majority verified adaptive --budget 512 --calls 4 --model qwen3-4b
```

Confirm real token usage, formatting, latency, GPU memory, and model identity. Then follow the full development/evolution/test commands in README.md. The exact run command can be repeated to resume completed task/method rows. Use a fresh output directory for changed settings. If a model inference fails, the incomplete request may be repeated and partial compute may be unlogged.

## Priority continuation tasks

1. Run local-model pilot on the actual RTX 3050. Diagnose model API compatibility, memory and reasoning-mode behavior. Windows and actual CUDA execution were not tested in the authoring environment.
2. Run dev baselines and compare native thinking at a matched budget. Test random and LLM-proposed policy mutations. Record all tuning cost.
3. Freeze controller and protocol. Add harder held-out or external tasks, including a numeric GSM8K reference (local official JSONL importer implemented). MATH-500, code, ARC-AGI and broader benchmark adapters remain future work.
4. Run the selected held-out test without tuning. Independently collect frontier responses with provenance, import and compare. Repeat chosen seeds and use paired intervals. Report tool parity, actual cost and test contamination risks.
5. If real evidence supports it, write the research paper and assess novelty against closely related work. If not, report the gap and failure analysis.

## Important boundary

Do not mistake the fixture backend or classical CPU scores for real Qwen/frontier results. Do not invent accuracy or hardware telemetry. The controller changes five bounded parameters/strategy hints, with no model training or open-ended self-modification. A standalone framework was created; no prior Panu Model archive was altered.

PROGRESS.md records completed work. The ZIP includes source, tests, docs and evidence; model weights, generated data and scratch runs are intentionally excluded and reproducible via the commands above.
