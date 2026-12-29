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

## Calibrated routing and disagreement correction

The held-out router study paired eleven policy outputs on 48 unused GSM8K and 24 fresh constraints. The static policy took direct reasoning for all 48 GSM8K items and DP symbolic reasoning for all 24 fresh items. This perfect separation reflects this particular mixture and the six shared templates. The gates use public text and output features, with prior probabilities fitted to Stage 2A only.

| Method | GSM8K correct / 48 | Fresh correct / 24 | Pooled correct / 72 | Mean generated tokens | Mean generation latency |
|---|---:|---:|---:|---:|---:|
| Direct, cap 256 | 38 | 17 | 55 | 128.7 | 2.46 s |
| Direct, cap 768 | 39 | 18 | 57 | 135.8 | 2.59 s |
| Vote over three direct draws | 38 | 18 | 56 | 386.1 | 7.24 s |
| DP symbolic | 36 | 22 | 58 | 136.1 | 2.84 s |
| Static routing | 38 | 22 | 60 | 123.4 | 2.44 s |
| Gate at 0.85 | 38 | 22 | 60 | 131.9 | 2.60 s |
| Gate at 0.88 | 38 | 22 | 60 | 182.7 | 3.67 s |
| Always both, also gate at 0.94 | 38 | 22 | 60 | 264.8 | 5.30 s |
| Focused correction | 38 | 22 | 60 | 188.3 | 3.79 s |
| Third blind draw on disagreement | 39 | 22 | 61 | 204.2 | 4.07 s |

The primary 0.88 gate gained 6.94 percentage points over direct256 (6 wins, 1 loss, 95% item bootstrap 0.0 to 13.89 points, exact p = .125). All gains came from fresh constraints. Against 768-token direct and three-sample voting, the gains were 4.17 and 5.56 points, with exact p = .453 and .219. The static policy was cheaper in realized output and generation latency than all other policies with 60 correct. The third blind draw was the only other pooled Pareto point. These are measured costs on shared draws. Live ordering and prefix reuse may change latency. [Paired and per-suite results](../evidence/stage3/router-analysis.json)

Focused correction ran on eleven disagreements, accepted a supported candidate six times, and changed three wrong answers to right and three right answers to wrong. It had no net benefit over the gate. Against an independent draw at the same requested additional cap, it lost one net item (p = 1.0). The pooled Brier score of the adaptive gate was .095 and its binned absolute calibration error was .103. The 0.50–0.75 confidence group was overconfident. It averaged .711 expected accuracy and achieved 4/11. The 0.95–1.0 group achieved 12/12. These estimates are sample-specific. Agreement was a stronger signal than disagreement confidence.

The initial scoring discarded the symbolic source whenever both branches agreed and the policy selected the prose answer. Retaining an already-computed, answer-consistent representation without adding a draw raised robust representations from 15/24 to 17/24 for the adaptive gate and from 4/24 to 17/24 for always-both. Answer accuracy remained identical. This checks the original case and three private parameter substitutions per item. The 17/24 static result uses the same representation criterion. [Representation ablation](../evidence/stage3/provenance-analysis.json)

There were 411 physical requests, 39,801 generated tokens, and 32,610 newly evaluated input tokens. The ledger charged all prompt tokens and separately recorded prefix reuse. The server elapsed time was 781.9 seconds, with 3,218 MiB peak sampled device memory. The offline audit reproduced 792 decisions. The online-only implementation reproduced 288 route variants and their calls. [Router hardware evidence](../evidence/stage3/router-gpu)

The matched-budget follow-up forced the native-thinking close after 768 internal tokens. At the same 1,024 total cap, it produced two parseable answers and solved 1/6. Four still truncated. Mean generated tokens were 974.8 and mean latency was 18.8 seconds. The difference from unrestricted native thinking at the same cap was one win, zero losses and exact p = 1.0. The pinned server logged activation and forced reasoning close. This test supports the possibility of reducing missing answers, with little evidence about accuracy at this sample size. [Thinking-reserve comparison](../evidence/stage3/reserve-analysis.json)

## Held-out interactive reasoning on contest math

The primary test paired three methods on 20 unused level-4/5 integer or rational MATH-500 questions and 12 text-only AIME 2025 questions. Each method had a total cap of 1,024 generated tokens. The tool and unavailable-tool arms shared their first responses. The calculator processed an intermediate command as it was produced and returned a result in a follow-up message. A second invocation was allowed inside the same cap.

| Method | MATH level 4 | MATH level 5 | AIME | Total | Mean input / output tokens | Mean latency | Invalid / truncated finals |
|---|---:|---:|---:|---:|---:|---:|---:|
| Direct | 7/10 | 5/10 | 1/12 | 13/32 | 135 / 737 | 14.12 s | 13 / 14 |
| Interactive execution | 5/10 | 4/10 | 2/12 | 11/32 | 820 / 649 | 12.74 s | 11 / 8 |
| Tool result withheld | 6/10 | 4/10 | 2/12 | 12/32 | 810 / 709 | 13.89 s | 11 / 11 |

The primary contrast was −6.25 percentage points (1 win, 3 losses, 95% paired interval −18.75 to +6.25 points, exact p = .625). Interactive execution saved 87.6 generated tokens and 1.37 seconds per item while adding 685.6 logical input tokens relative to direct. The tool withheld comparison showed one loss and zero gains from receiving calculator outputs, with exact p = 1.0. The extra AIME solve was present in both variants of the tool prompt. Interactive execution was used on 21/32 problems. Ten of 25 commands failed, and 14 items received at least one successful computation. In this setting, tool access reduced truncation and average decode cost without improving exact accuracy. [Complete results](../evidence/stage3/analysis.json) · [Tool-use diagnostics](../evidence/stage3/contest-diagnostics.json)

![Accuracy by generated token cost on GSM8K, fresh constraints, and contest math](stage3-pareto.png)

On the six matched audit problems, direct and interactive solved 3/6 under 1,024 tokens. Native solved 0/6 at the same ceiling and 2/6 at 3,072. Most of the extra reasoning time came from generation. Direct at 1,024 averaged 14.2 seconds, native at 1,024 averaged 19.9 seconds, and native at 3,072 averaged 51.7 seconds. Sampling settings differ by mode in these configuration comparisons.

The larger calculator language was tested end to end on the two development items that exposed unsupported operations. It reused three existing requests and spent only two new requests and 135 output tokens. Correctness improved from 1/2 to 2/2. This supports the implementation fix and warrants a future unseen test of tool syntax coverage. It cannot establish a gain over the original held-out tool arm. [Extension follow-up](../evidence/stage3/extension-followup-analysis.json)

## Aligned frontier reference

We independently extracted the final boxed answers from all four released GPT-5.2 (high) responses per selected AIME item. All 48 answers were correct against the pinned MathArena key and matched the publisher's extraction. Local Qwen reached 2/12 at most in the 1,024-token contest study. MathArena published 7,758 tokens for this model on the full exam and used four responses per item. The comparison shares the 12 questions and exact numeric scoring. Inference effort and repetition differ. [MathArena AIME 2025](https://matharena.ai/?comp=aime--aime_2025) · [Trace-by-trace verification](../evidence/stage3/aime25-rescore.json)

## Final follow-ups and accounting

At a matched 3,072-token ceiling, direct reasoning solved 3/6 and native thinking solved 2/6 (one paired win, zero losses, exact p = 1.0). Four direct responses ended naturally under 1,024 tokens and were reused. The two new direct AIME draws both produced parseable but incorrect answers. The combined direct arm averaged 969 generated tokens and 18.9 seconds compared with 2,538 tokens and 51.7 seconds for native thinking. This audit ran on six questions with mode-specific sampling settings. [Matched longer-budget result](../evidence/stage3/long-direct-analysis.json)

A final synthetic preflight used 8,192 context tokens and a 7,609-token input. Both cache formats completed at 37/37 layers and gave the expected arithmetic answer. At q8_0 the CUDA KV buffer was 612 MiB and peak sampled device use was 3,540 MiB. At q4_0 the buffer was 324 MiB and peak device use was 3,252 MiB. The two decodes ran at about 36 tokens/s. Neither long input serves as a benchmark of real task accuracy at that context. [8,192-token preflight](../evidence/stage3/long-cache-analysis.json)

Stage 3 made 568 local generation requests across 12 completed GPU sessions. The server logs match 122,567 generated tokens and 87,260 newly evaluated input tokens for 209,329 logical input tokens. Measured workload time was 2,433.5 seconds, excluding most setup and evaluation time. The peak sampled GPU temperature was 87 °C. The previously frozen campaigns remain separately auditable. A fresh checkout regenerated the locked data, reproduced 900 primary decisions and verified 288 online policy decisions plus the compressed server records. [Combined accounting](../evidence/stage3/hardware.json)

The most transferable improvement in this stage was in compute allocation. Static routing preserved the joint accuracy of the adaptive gate at lower cost on this mixture. The calculator extension fixed specific unsupported operations in development. The held-out interleaving and targeted retranslation hypotheses produced no net accuracy improvement over their respective controls. New parameter vectors were disjoint from earlier probes, while the templates are shared. The AIME result leaves a large gap to the verified frontier reference under the tested budgets.
