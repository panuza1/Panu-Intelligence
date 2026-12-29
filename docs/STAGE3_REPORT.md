# Stage 3 reasoning on a 4 GB GPU

Stage 3 studies whether small-model reasoning benefits from exact intermediate calculations, and whether confidence estimates can select the cheapest reliable path. All experiments reused Qwen3-4B Q4_K_M and the pinned llama.cpp CUDA build. The code, protocols, recorded outputs and telemetry are in this repository. [Reproduction guide](STAGE3_REPLAY.md)

## Reproduction of Stages 1 and 2

All 38 inherited tests passed. Stage 1 reconstructed 2,244 decisions and verified 1,268 physical calls. Stage 2A reproduced 68/71 correct first-pass agreements on GSM8K and 28/28 on new constraint instances. Stage 2B reproduced 21/21 first-pass agreements, a 63/80 oracle union, and 2/20 native-thinking answers at 1,536 tokens on its audit split. These are replay results from archived model generations. The inference kernels were exercised separately in Stage 3. [Stage 1 evidence](../evidence/semantic) · [Stage 2 report](STAGE2_REPORT.md)

The earlier handoff's count of unused GSM8K questions was incorrect. Removing 440 IDs from 1,319 leaves 879 before normalized-text deduplication. Stage 3 excludes earlier IDs and questions, including the Stage 2 MATH development split. Stage 2's cross-modal precision is conditional on agreement, and its prior compute comparisons were based on realized means across different requested budget ceilings. Stage 3 pairs methods on the same items and discloses both ceilings and measured costs. [Stage 3 protocol](STAGE3_PROTOCOL.md)

The Stage 2 Python process shares host permissions. Its import and AST checks reduce the accepted language, and its timeout limits waiting. They do not provide operating-system isolation or a memory limit. Stage 3 uses the existing bounded rational interpreter and a closed quadratic-roots operation. Each tool invocation accepts one mathematical command and returns a scalar, exact root description, or short error. [Security review](STAGE3_SECURITY.md)

## KV-cache experiment

The 3,829-token prompt was identical across all three cache configurations. All returned 893 for the smoke calculation. The device readings include the desktop. Each row is a single session and speed cannot be generalized from one draw.

| K and V cache | CUDA KV allocation | Peak device memory | Decode tokens/s | Full offload |
|---|---:|---:|---:|---:|
| f16 | 576 MiB | 3,471 MiB | 45.5 | 37/37 |
| q8_0 | 306 MiB | 3,223 MiB | 43.0 | 37/37 |
| q4_0 | 162 MiB | 3,079 MiB | 41.3 | 37/37 |

Used q8_0 for subsequent 4,096-context experiments. It reduced the measured peak by 248 MiB relative to f16 in this preflight. It also left room for a 3,072-token completion on each selected native audit item. The study measures single-device latency and usage under the benchmark workload. [Cache and hardware records](../evidence/stage3/cache-analysis.json)

## Native thinking at different output budgets

On the preselected six harder items, native mode at 1,024 tokens produced six length stops and zero parseable answers. At 3,072 tokens, it produced two parseable and correct answers and four length stops. Mean latency rose from 19.9 to 51.7 seconds, and mean output rose from 1,024 to 2,538 tokens. The paired result had two wins and no losses, with exact McNemar p = .50. This small sample motivates a matched-budget experiment that forces the end of thinking after 768 tokens, leaving space under a 1,024-token cap for the visible solution. [Native audit](../evidence/stage3/native-analysis.json) · [Pinned server implementation](https://github.com/ggml-org/llama.cpp/blob/df263f8d2/tools/server/server-common.cpp)

## Interactive pilot and calculator extensions

All three methods solved 3/4 previously seen development problems. The direct pass averaged 463.8 generated tokens. The interactive arm averaged 384.0 and the unavailable-tool arm averaged 417.8. This pilot checks the pause, calculation, injection and replay path. Five tool requests included two unsupported commands. They asked for Fibonacci modulo an integer and arithmetic on a quadratic irrational. A separate bounded extension recovered both while preserving the other responses. Independent recurrence and algebra checks covered 1,432 cases. The extension is a capability experiment on recorded requests, with no new estimate of model accuracy. [Pilot](../evidence/stage3/contest-pilot-analysis.json) · [Extension audit](../evidence/stage3/extension-audit.json)
