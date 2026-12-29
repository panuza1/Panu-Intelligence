# Panu Intelligence

Stage 3 adds calibrated routing, interactive mathematical tools and a 4,096-token configuration with quantized KV cache. The research report includes the benchmark results, hardware measurements and audited frontier reference. [Stage 3 report](docs/STAGE3_REPORT.md) · [Replay and live commands](docs/STAGE3_REPLAY.md)

**Research objective** — test whether an algorithmically augmented, frozen small language model can match or beat a specified frontier model on selected verifiable tasks.

Panu is a standalone experimental framework for inference-time compute allocation, verifier-guided search and bounded controller evolution. It runs on an RTX 3050 Laptop GPU with 4 GB VRAM and 32 GB RAM. It uses Python's standard library and a local llama.cpp chat endpoint. No weight updates, GB10, external GPU or paid API are required. The optional AIME importer reads parquet with PyArrow.

**Local results, 2026-12-29.** Real Qwen3-4B Q4_K_M runs on Windows reached 3.0% direct, 4.0% adaptive and 5.3% with three samples and verification on the published 100-puzzle Game of 24 set. Exact CPU search reached 100% independently. On 200 GSM8K questions, exact evaluation of the model's own equations lifted accuracy from 30.0% to 55.5% without additional inference. Qwen scored 0/30 on AIME 2026 with a 640-token cap. See the [research report](docs/LOCAL_RESULTS.md), [replay instructions](docs/REPLAY.md) and [evidence](evidence/rtx) for the paired study, held-out tasks and frontier comparisons.

See [HANDOFF.md](HANDOFF.md) for the current checkpoint and [docs/RESEARCH.md](docs/RESEARCH.md) for hypotheses, sources and the evaluation protocol.

## Architecture

```mermaid
flowchart TD
    P[Public problem] --> C[Adaptive controller]
    M[Frozen local LLM] --> A[Candidate answer]
    C --> M
    A --> V{Public verifier available?}
    V -->|Yes| F[Validity and feedback]
    V -->|No| G[Answer agreement]
    F --> S{Stop or continue?}
    G --> S
    S -->|Continue| C
    S -->|Stop| R[Selected answer]
    R --> H[Private evaluator]
    H --> E[Dev and validation metrics]
    E --> T[Bounded policy evolution]
    T --> C
```

The controller never receives numeric reference answers. Witness checking uses only public constraints. Policy evolution reads development and validation sets, while held-out evaluation uses frozen controller parameters.

## Quick start (Windows / Ubuntu)

Use Python 3.11 or newer. No pip dependencies are needed for the base framework. For the recorded experiments, use the [study replay instructions](docs/REPLAY.md). The examples below cover the general framework.

### 1. Verify the project before installing a model

```sh
python -m unittest discover -s tests -v
python -m panu generate --out data/smoke --per-cell 1 --seed 903
python -m panu run --data data/smoke/dev.jsonl --out runs/smoke --backend fixture --budget 64 --calls 4
```

The fixture backend is intentionally artificial and is only useful for software verification. On Ubuntu, use `python3` if `python` is unavailable.

### 2. Start the real local model

The adjacent Algorithm Lab runtime is already configured for `python -m panu.gpu`. That command starts a loopback server, checks 37/37 offload, records telemetry, runs the specified module and stops the server. See [replay](docs/REPLAY.md) for the complete commands. Standalone installations can also use a suitable CUDA build of [llama.cpp](https://github.com/ggml-org/llama.cpp/releases) and the official [Qwen3-4B-GGUF](https://huggingface.co/Qwen/Qwen3-4B-GGUF).

In terminal 1, using the adjacent lab directory:

```sh
../Panu-Algorithm-Lab/runs/llama/b13758/llama-server.exe -m ../Panu-Algorithm-Lab/runs/llama/Qwen3-4B-Q4_K_M.gguf --alias qwen3-4b --host 127.0.0.1 --port 8080 -c 1280 -ngl 99 -np 1 -b 256 -ub 128 -t 8 -tb 8 --fit off --jinja --reasoning off --offline --no-webui --no-context-shift -lv 4
```

The manual command uses the Windows paths for this laptop. Adjust them for a separate installation. The 1,280-token context fits the frozen protocols. Check prompt plus completion length before using longer generic examples such as the 1,024-token runs below. Use a larger context if needed and measure device memory again. The model is excluded from the ZIP.

In terminal 2:

```sh
python -m panu generate --out data/research --per-cell 5 --seed 2026
python -m panu run --data data/research/dev.jsonl --out runs/real-pilot --limit 6 --methods direct long majority verified adaptive --budget 512 --calls 4 --model qwen3-4b
```

Each source task is solved separately under each method. Real runs may be slow. Rerun the identical command after interruption. Do not change the configuration of an existing run directory. Results are appended and synchronized after each complete task/method pair.

Qwen defaults to `--thinking no_think` (the prompt uses Qwen's /no_think switch). For native reasoning, enable server reasoning and use `--thinking think`, or use the launcher's `--thinking` flag. `--thinking default` avoids Qwen-specific prompt switches. Add `--compact` to request just the FINAL line.

## Full research workflow

A dataset with `--per-cell 5` contains 60 problems per split (4 families × 3 difficulty levels × 5). Start on dev. Select the final protocol before opening test results. Increase sample size for the final campaign.

In the commands below, use the same model server and capture its exact GGUF SHA256, llama.cpp version, GPU offload, context and hardware in `--identity` for every run in the real campaign. Use identical settings and identity strings when resuming a particular directory.

```sh
python -m panu run --data data/research/dev.jsonl --out runs/dev-baselines --budget 1024 --calls 4
python -m panu evolve --data-dir data/research --out runs/controller --rounds 5 --proposal model --budget 1024 --calls 4
```

The evolution command explicitly requires only dev and validation files. It saves one candidate/proposal checkpoint before evaluating, records the evaluation history and retains the best promoted policy in `runs/controller/policy.json`. Use `--proposal random` in an independent run to compare with LLM-guided controller mutations. If the LLM proposes malformed or unchanged policy JSON, a seeded random mutation is used and labeled in the history.

After development, copy and freeze the selected policy. Pre-register the methods, seeds, budget, tasks and success criteria. Then run:

```sh
python -m panu run --data data/research/test.jsonl --out runs/test-default --budget 1024 --calls 4
python -m panu run --data data/research/test.jsonl --out runs/test-evolved --methods adaptive no_verify no_repair --policy runs/controller/policy.json --budget 1024 --calls 4
python -m panu compare --left runs/test-evolved --left-method adaptive --right runs/test-default --right-method adaptive --out runs/paired-evolution.json
python -m panu compare --left runs/test-evolved --left-method adaptive --right runs/test-default --right-method verified --out runs/paired-verifier.json
python -m panu classical --data data/research/test.jsonl --out runs/classical --timeout 2
```

The default policy and evolved policy test runs are independent outputs. The classical reference only covers witness tasks, so compare its per-family results with the corresponding model family results. Repeat the selected protocol with separately named runs and `--seed 43`, `--seed 44` etc. Record uncertainty across seeds. Never change settings because of the held-out results.

### Supported inference methods

| Method | Behavior |
|---|---|
| direct | One response with per-call budget |
| long | One response with full completion budget |
| majority | Independent responses, majority vote |
| refine | Sequential revisions without external checker feedback |
| verified | Independent responses reranked by public checker, or vote where unavailable |
| adaptive | UCB action selection, dynamic token caps, optional feedback and early stop |
| no_verify | Adaptive without inference-time verification |
| no_repair | Adaptive without sequential repair |

The methods share a maximum generated-token budget and common paired seeds. Prompt tokens, completion tokens, calls, latency and accuracy are logged. The direct short baseline deliberately has a smaller cap than long. Adaptive may stop before exhausting its cap. Equal maximum completion budget does not imply equal actual tokens, FLOPs, latency or energy. Report all measured costs.

### Frontier comparison

Export public prompts with stable task IDs.

```sh
python -m panu export-frontier --data data/research/test.jsonl --out runs/frontier-prompts.jsonl
```

Collect responses independently from the exact frontier model/version you choose. Use one fresh conversation per prompt, keep the original prompt, request no external tools for the direct comparison, and record the date/model label/temperature/effort/token cap/tool settings. The benchmark does not call or require a paid endpoint. A direct frontier comparison and a tool-assisted frontier comparison should be reported separately.

Create `runs/frontier-answers.jsonl` containing one JSON record per ID. Example of the required format (illustrative only):

```json
{"id":"test-00000","response":"FINAL: 42","prompt_tokens":180,"completion_tokens":70,"seconds":2.8}
```

Optional measured fields are omitted when unavailable. Never estimate or invent usage. The response must preserve the FINAL line. IDs must match the full dataset exactly. For API providers that do not expose a token cap, omit `--cap` and disclose the difference.

```sh
python -m panu import-frontier --data data/research/test.jsonl --answers runs/frontier-answers.jsonl --out runs/frontier --model "EXACT_MODEL_ID" --provenance "Exact version, date, sampling, effort and tool settings" --cap 1024
python -m panu compare --left runs/test-evolved --left-method adaptive --right runs/frontier --right-method frontier --out runs/paired-frontier.json
```

The imported results are operator supplied. The framework validates IDs, format and supplied token counts but cannot authenticate model authorship. The paired report includes accuracy differences and a stratified bootstrap interval. A meaningful frontier claim requires sufficiently hard tasks, independent test data, confirmed provenance, a suitable budget match and uncertainty reporting.

### External benchmark

GSM8K answers are numerical and can be evaluated without exposing the reference answer to the model. Obtain the official JSONL data from [openai/grade-school-math](https://github.com/openai/grade-school-math) yourself.

```sh
python -m panu import-gsm8k --source /path/to/test.jsonl --out data/gsm8k-test.jsonl
python -m panu run --data data/gsm8k-test.jsonl --out runs/gsm8k --methods direct long majority adaptive --budget 1024 --calls 4 --policy runs/controller/policy.json
```

This is an exact-numeric evaluator, not the entirety of the mathematical reasoning benchmarks. Public benchmarks may overlap with pretraining. Do not tune a controller on their test labels.

## Files and outputs

| Path | Purpose |
|---|---|
| panu/tasks.py | Public tasks, generation, verifiers, private scoring |
| panu/backend.py | Local chat endpoint and artificial fixture backend |
| panu/engine.py | Methods, token budgets and adaptive search |
| panu/evolve.py | Random/LLM-guided controller evolution |
| panu/benchmark.py | Checkpointing, metrics, frontier import and paired analysis |
| panu/classical.py | Deterministic CPU reference algorithms |
| tests/ | Unit and local HTTP integration tests |
| evidence/ | Reproducible software and classical-reference evidence |
| docs/RESEARCH.md | Research rationale, limitations and experiment design |
| HANDOFF.md | Current status and continuation |
| PROGRESS.md | Implementation history |

A run stores `meta.json`, `rows.jsonl`, `summary.json` and `report.md`. The JSONL records each answer attempt, its action, cap, verifier signal, tokens and latency. They store final candidates and checker feedback without storing raw reasoning traces. The evolution run also stores `state.json`, `policy.json` and `tuning_cost.json`.

Do not run two processes writing to the same run directory. A crash can require repeating an incomplete in-flight request. Published completed records resume without repeating. See the limitations in [docs/RESEARCH.md](docs/RESEARCH.md).
