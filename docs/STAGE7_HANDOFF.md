# Stage 7 handoff

**Status on 1 January 2027.** CPU experiments and archived Qwen replays are complete. The prospective RTX 3050 pilot has zero calls. The next decision is whether a text-derived bound improves a single frozen Qwen prediction on the same documents. See the [report](STAGE7_REPORT.md), [pre-run protocol](../stage7/FREEZE.md) and [commit history](STAGE7_RELEASE.md).

## Reproduce the CPU evidence

Use Git with full history. Run from the project root. These commands work in a new checkout alongside your current one. Use Python 3.12 and install into a fresh virtual environment. Preserve LF source bytes, including on Windows. The input builder independently recreates the CRLF data used by the archived Windows runs.

```sh
git -c core.autocrlf=false clone --branch research/stage7-compiler https://github.com/panuza1/Panu-Intelligence.git Panu-Stage7
cd Panu-Stage7
git config core.autocrlf false
python -m venv .venv
```

Activate the environment with `.venv\Scripts\Activate.ps1` in PowerShell or `source .venv/bin/activate` on Linux. Then run the following.

```sh
python -m pip install -r stage7/requirements.txt
python -m stage7.verify --prepare --traces
python -m stage7.external
python -m unittest discover -s tests -v
python -m unittest stage7b.test_counting -v
python -m scripts.check_stage7_evidence
python -m scripts.check_stage7_separation
```

The first two data commands use public downloads. The trace option fetches nine MathArena pages when absent and checks the archived content and parsed answers. If an upstream page changes, preserve the discrepancy. Omit only `--traces` to use the committed reference answers. `python -m stage7.verify` is entirely offline after preparation. It requires all freeze inputs.

The certificate checks use integer arithmetic and stored item-level witnesses. No live GPU or solver timeout determines their result. The verifier checks original feasibility and reported values against source references. It does not construct independent mathematical proofs of global optimality for all 76 cases.

## Repeat the experiments

```sh
python -m stage7.experiment dev
python -m stage7.experiment run
python -m stage7b.diagnose
python -m scripts.stage7_separation
python -m scripts.retry_stage7
```

- The first command evaluates the development text split. The second takes several minutes and writes `runs/stage7/results.json`. It replays existing Qwen ledgers, scores all eligible NL4Opt test documents and solves the eligible OR-Library instances. No neural requests are made.
- The third command replays archived Stage 5D scripts using the original filtered subprocess runner. Use an isolated environment for historical model-generated code. The new bounded counter itself parses a restricted AST without executing the emitted program. The fourth command checks feasibility independent of the main objective. The last command is the optional 120-second follow-up of the **original eight** unresolved cases and can use six worker processes.
- Use a new checkout for a new recorded run. Existing output files are protected. Keep all third-party corpora and raw historical traces in ignored `data/`. Do not commit downloaded inputs or local model weights.
- For a strict full comparison, `python -m stage7.experiment check` reruns the whole CPU experiment against [the public replication](../evidence/stage7/results.json). A different timeout or alternate optimal witness fails exact equality. Inspect the affected rows before interpreting a mismatch. No threshold or golden result is updated at runtime.

## Local Qwen experiment still pending

The existing Windows [launcher](../stage4b/gpu.py) expects the following sibling layout relative to this checkout.

- `../Panu-Algorithm-Lab/runs/llama/Qwen3-4B-Q4_K_M.gguf`
- `../Panu-Algorithm-Lab/runs/llama/b13758/llama-server.exe`

It checks the pinned model SHA-256 `7485fe6f11af29433bc51cab58009521f205840f5b4ae3a32fa7f92e8534fdf5` and server revision `df263f8d2`. The pilot requires the single RTX 3050 Laptop 4096 MiB device, 37/37 layers on CUDA, an offline loopback server, 8192 context and q8_0 KV. It uses the existing no-thinking mode. The generation path and grammar have not been exercised on that hardware in Stage 7.

```sh
python -m stage7.pilot dev
python -m stage7.pilot test
```

The second command verifies the 12-record dev session before starting test requests. One 128-token draw per document supplies the raw arm and the projected arm. The rules-only control consumes zero tokens. The comparison is exploratory because numeric limits have already been evaluated separately on the CPU. Do not tune on test results. Record invalid responses, exact document wins and losses, F1, token counts, peak VRAM and evidence paths from `runs/stage7/{dev,test}/report.json`. Keep failed attempts. A fresh protocol and disjoint data are needed for a confirmatory neural improvement claim.

## Research decision

Keep the signed-limit extractor as a diagnostic, use feasibility counterexamples when an independent constraint is available, and keep the timeout compiler experimental. The next useful extension is to bind each limit to the correct variable and coefficient vector. Compare with a rules-only control and the unmodified per-item Qwen prediction before promoting any change to the hybrid routing policy.
