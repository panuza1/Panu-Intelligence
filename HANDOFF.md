# Panu Intelligence handoff

**Semantic translation study underway, 2026-12-29.** The direct audit and dataset digests are locked in `evidence/semantic/base-freeze.json`. The new solver and adaptive translator live in `semantics/`. See [protocol](docs/SEMANTIC_PROTOCOL.md) and [translation plan](docs/TRANSLATION.md). The earlier archived files and measurements below remain frozen. See PROGRESS.md for milestones.

**2026-12-29 Bangkok.** Live inference, bounded evolution, both external tests and the supplementary GSM8K study are complete. All 21 tests passed. All 2,699 physical calls matched the server token logs. The sampled device peak was 2,956 MiB. The server and sampler have stopped. The [initial checkpoint](docs/INITIAL_HANDOFF.md) is historical. Start with the [research report](docs/LOCAL_RESULTS.md), [replay guide](docs/REPLAY.md) and [progress log](PROGRESS.md).

## Keep the evidence intact

- The tested Windows setup uses Python 3.13.14, llama.cpp b13758 (df263f8d2), Qwen3-4B Q4_K_M from `../Panu-Algorithm-Lab/runs/llama`, 37/37 layers, context 1280, one slot, batch 256, microbatch 128 and eight threads. The launcher checks the GGUF digest and GPU placement. No change to the adjacent project, training, GB10 or paid API was needed.
- The active records are in `evidence/rtx`. The previous fixture files remain synthetic tests. Read [PROTOCOL.md](docs/PROTOCOL.md) and [TRANSFER.md](docs/TRANSFER.md). No data split used for reported tests should now be used for a new confirmatory result.
- `python -m panu.audit` reconstructs the two controller histories, Game of 24 and AIME decisions from recorded responses, with a hard error for missing draws. `python -m panu.transfer replay` checks GSM8K. `python -m panu.telemetry` compares physical usage against the exact server token sequence. The [replay guide](docs/REPLAY.md) includes public data preparation, clean-room reruns and resume behavior.
- Three freeze files bind data, settings and source. Preserve a snapshot before changing those modules. Use new output directories for new protocols. Completed evaluations require no further model calls.

## Findings to carry forward

On Game of 24, full-cap direct reached 3.0%, adaptive 4.0% and fixed verified search 5.3%. Adaptive did not clear its predeclared success criterion. Both tuning paths retained the incumbent. Three-group arithmetic search reached 72% with Qwen and 74% with only the dev ranking. Both exhaustive and original classical methods solved 100/100. The historical GPT-4 log rescore matched all 10,500 individual verdicts. The released breadth-five run scored 69%, versus 74% reported in the paper.

AIME 2026 exact numeric accuracy was 0/30 with a 640-token cap and thinking off. All final lines were parseable and none were truncated. The MathArena comparison has a different budget and repetition protocol. No frontier-parity claim is supported.

The 200-item GSM8K study scored 13.5% direct, 30.0% using the model's stated equation result and 55.5% evaluating the same expression exactly. The paired calculator gain was 25.5 percentage points (95% interval 19.5 to 31.5). This is the clearest avenue for improvement. One replay-only change normalized integer seed keys to JSON strings. The archived source and replay lock preserve both versions.

## Next experiments

1. Route small exact arithmetic witness tasks directly to a deterministic solver. Use fresh, larger instances and equal node limits if studying search order. Test any model prior against the same search without it.
2. Restrict policy mutation to actions that can affect actual behavior. Three calls cannot distinguish the UCB exploration coefficient after the two mandatory first visits. Reject repeated proposals before requesting more evaluations. Use new development and validation data.
3. Test longer reasoning on fresh contest problems after separately validating memory headroom. Prioritize solution quality at a measured time or total-token budget. Keep public answers out of the controller and preserve a no-tools condition.
