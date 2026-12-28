# How much can verification add to Qwen3-4B on a 4 GB GPU?

**Local inference study • 29 December 2026 • Panu Intelligence**

**The strongest improvement came from evaluating Qwen's own arithmetic expressions.** On 200 GSM8K questions, this raised accuracy from 30.0% to 55.5% using the same model responses. On Game of 24, choosing among the same three answers with a verifier doubled accuracy from 2.7% to 5.3%. Exact arithmetic search solved all 100 puzzles without a model. On AIME 2026, Qwen gave a numeric answer to every problem and solved none. These results do not establish frontier parity.

[Game of 24 and AIME protocol](PROTOCOL.md) · [GSM8K supplement](TRANSFER.md) · [Replay guide](REPLAY.md) · [Evidence](../evidence/rtx)

## 1. Fixed search did more than adaptive repair

We evaluated all 100 puzzles at ranks 901–1000 from [Yao et al., Tree of Thoughts](https://arxiv.org/abs/2305.10601). The model must use the four given numbers exactly once to make 24. A whitelist parser checks binary arithmetic using exact fractions. Development and validation used ranks 701–720 and 801–820. We checked for repeated multisets across splits. The numbers and target are public. No reference expressions or GPT-4 solutions enter the prompts.

All primary arms share a ceiling of 72 generated tokens and at most three calls. Direct gets all 72 in one call. Voting and fixed verification use three 24-token calls. Adaptive chooses between sampling and repair, adjusts the per-call cap and can stop early. All use temperature 0.7, non-thinking mode, a one-line answer request and the same task-specific sampling seeds. The short direct diagnostic has a 24-token ceiling. Its results coincided with full-cap direct because every first draw ended early.

| Method | Solves per 100, seeds 42 / 43 / 44 | Mean accuracy | Calls | Input / output tokens | Mean / p95 seconds | Solves per 1k output tokens |
|---|---:|---:|---:|---:|---:|---:|
| Direct, full cap | 3 / 3 / 3 | 3.0% | 1.00 | 87 / 12.0 | 0.256 / 0.352 | 2.50 |
| Majority vote | 2 / 3 / 3 | 2.7% | 3.00 | 261 / 36.0 | 0.718 / 0.978 | 0.74 |
| Fixed verification | 6 / 4 / 6 | **5.3%** | 3.00 | 261 / 36.0 | 0.718 / 0.978 | 1.48 |
| Adaptive | 5 / 3 / 4 | 4.0% | 2.93 | 307 / 35.0 | 0.736 / 1.015 | 1.14 |
| Adaptive without verification | 3 / 3 / 3 | 3.0% | 2.27 | 215 / 27.0 | 0.574 / 0.901 | 1.11 |
| Adaptive without repair | 6 / 4 / 6 | **5.3%** | 2.93 | 255 / 34.9 | 0.698 / 0.950 | 1.53 |
| Either selected controller | 5 / 3 / 4 | 4.0% | 2.93 | 307 / 35.0 | 0.736 / 1.015 | 1.14 |

Means are per puzzle-seed. The last row reuses the unchanged adaptive policy. Every arm is charged its logical draws, including their measured HTTP times. The table excludes orchestration, verifier CPU time and server startup. The [analysis file](../evidence/rtx/game24/analysis.json) contains the unrounded metrics.

![Game of 24 paired differences, with 95% puzzle bootstrap intervals](effects.svg)

**Primary result.** Adaptive gained 1.00 percentage point over full-cap direct, with a 95% paired interval of 0.00 to 2.33 points. It recovered two, zero and one additional solves by seed, with no losses. Only three distinct puzzles improved. The lower bound touched zero and one seed tied, so the predeclared success criterion failed. Direct had the best language-only token efficiency.

**What verification changed.** Voting and fixed verification used exactly the same answers, inputs and outputs. Verification gained 2.67 points (0.67 to 5.00) with eight additional correct puzzle-seed outcomes across six distinct puzzles. This exploratory contrast isolates selection at equal model compute. Removing verification inside the adaptive controller changes ranking, feedback and stopping together. Disabling repair actually improved the point estimate by 1.33 points (−0.67 to 3.67).

**Why search stalled.** Among 300 direct answers, 257 used the right inputs but evaluated to the wrong value, 34 were invalid, and nine solved the puzzle. Of 300 sets of three fixed answers, 152 contained only one distinct answer string. Only 42 contained three. More samples often repeated the same error. The adaptive controller spent 475 calls on revisions and recovered just three additional solves over direct.

We averaged paired differences over seeds within each puzzle, then resampled 100 puzzles with replacement 10,000 times. The intervals describe sensitivity to the puzzle mix under these seeds. They do not quantify between-day or model-version variation. Sparse discordances make percentile intervals fragile. Other contrasts are exploratory and unadjusted for multiple testing.

## 2. What the recursive controller learned

The controller starts with the original five policy fields. It proposes changes to the incumbent, scores them on 20 development puzzles and only promotes them after a validation improvement without lost accuracy. The objective subtracts 0.05 times the fraction of the completion budget used. Each path had three rounds and used seed 8. No weights changed.

| Path | Development solves by round | Validation | Logical calls | Output tokens |
|---|---|---|---:|---:|
| Random mutation | 0, 0, 3 | Last proposal fell from 3/20 to 1/20 | 351 | 4,739 |
| Qwen proposals | 0, 0, 0 | No candidate qualified | 295 + 3 proposals | 3,500 + 132 |

Both kept the original policy. Qwen repeatedly proposed exploration 1.5 and agreement 3. On this public-witness suite agreement does not govern stopping. With three calls the first two UCB choices are forced and the exploration bonus is equal for both actions on the third. These changes have no leverage here. Changing allocation also often had no effect because outputs ended early. The rejected decomposition hint solved 6/100 on the separately labeled seed-42 diagnostic at 47.5 generated tokens per puzzle. It remained rejected.

The two paths shared draws. Tuning consumed 248 physical calls, 29,604 input tokens, 3,615 output tokens and 79.2 seconds of workload time. See the [random history](../evidence/rtx/game24/tune/random/state.json) and [Qwen history](../evidence/rtx/game24/tune/model/state.json).

## 3. Does Qwen help the stronger arithmetic solver?

A four-leaf expression has 15 possible binary groupings after ignoring left-right order. For each grouping the solver enumerates the operators and both orders for subtraction and division. It checks up to 216 root expressions, skips division by zero and stops on a verified solution. A greedy ranking repeatedly chooses the grouping that covers the most remaining development puzzles. It inspected 43,388 root expressions in 54 ms. The hybrid moves Qwen's proposed grouping to the front when its leaves match. It could do this for 267/300 draws. Otherwise it retains the learned ranking.

| Search order | 1 grouping | 3 groupings | 15 groupings | Mean root expressions at 3 | Mean latency at 3 |
|---|---:|---:|---:|---:|---:|
| Balanced groupings first | 41.0% | **78.0%** | 100% | 283 | 0.39 ms |
| Seeded random | 46.0% | 70.3% | 100% | 310 | 0.48 ms |
| Greedy development ranking | **53.0%** | 74.0% | 100% | 285 | 0.44 ms |
| Qwen first, then greedy | 41.3% | 72.0% | 100% | 299 | 256.9 ms |

At three groupings the Qwen hint changed accuracy by −2.00 points versus the same ranking alone (−8.00 to 3.67). The search cap matches, while the hybrid adds one model call. The original independent [classical reference](../evidence/rtx/game24/classical/report.md) also solved 100/100 at a mean of 1.17 ms. The full solver's perfect score demonstrates the strength of exact enumeration on four leaves. It supplies no evidence of model improvement. Deterministic repeats measure timing only. [CPU witnesses and counts](../evidence/rtx/game24/controls.jsonl)

## 4. Frontier comparisons

**Game of 24.** We downloaded two logs from the [authors' pinned release](https://github.com/princeton-nlp/tree-of-thought-llm/tree/8050e67d0e3a0fddc424d7fa5801538722a4c4cc/logs/game24), aligned all 100 puzzle indices, extracted the final expression and independently rechecked all 10,500 candidates. Every validity label matched. The authors [explain the rerun](https://github.com/princeton-nlp/tree-of-thought-llm/blob/8050e67d0e3a0fddc424d7fa5801538722a4c4cc/README.md) behind the difference from the [paper's 74%](https://arxiv.org/pdf/2305.10601). [Per-puzzle comparison data](../evidence/rtx/game24/gpt4.json)

| Archived GPT-4 method | Rechecked result | Reported output tokens across 100 puzzles |
|---|---:|---:|
| Standard input-output, 100 draws per puzzle | 734/10,000 = 7.34% per draw, 33 puzzles solved at least once | 180,008 |
| Tree of Thoughts, breadth 5 | 69/100 with any valid final candidate, 62/100 with first candidate | 547,859 |

Direct Qwen trailed archived GPT-4 per-draw success by 4.34 points (paired interval −8.17 to −0.95). The three-group hybrid scored 3 points above the archived tree search (−8.67 to 14.33) and below its own CPU control. The GPT-4 runs are historical, with different prompts, generation effort, candidate selection and tool access. No API snapshot or identical cost comparison is available. These differences cannot establish a frontier win or equivalence.

**AIME 2026.** The [full MathArena release](https://huggingface.co/datasets/MathArena/aime_2026/tree/d61f486805306e6e6b5913504c07763a99e1b112) produced **0/30** with one no-tools pass, seed 42, native thinking off and a 640-token cap. Every response included a numeric final answer. Two were outside the exam's 0–999 range. No request reached the cap. Mean input and output were 204.3 and 222.2 tokens. Mean latency was 4.19 seconds and p95 was 6.82 seconds. The longest prompt plus its full cap required 1,071 tokens.

[MathArena](https://matharena.ai/?comp=aime--aime_2026) reported **98.33% for GPT-5.2 (high)** across four runs per problem. Its [observed leaderboard row](../evidence/rtx/aime26/board.json) lists 8,403 tokens. We checked the published score and 30 observed problem cells. We did not rescore individual GPT-5.2 outputs. Token definitions, effort, repetition and answer extraction differ. This is a wide gap under the local setting. It says little about longer native-thinking runs. [Qwen records](../evidence/rtx/aime26/single/rows.jsonl)

## 5. When the same language model benefits from a calculator

After seeing the CPU ceiling on Game of 24, we locked a [separate experiment](TRANSFER.md) before evaluating any GSM8K questions. We chose 200 of the 1,319 [official test items](https://github.com/openai/grade-school-math/tree/3101c7d5072418e28b9008a6636bde82a006892c/grade_school_math/data) uniformly without replacement. The experiment used seed 42 and a 96-token ceiling per request. One prompt requested a number. Another requested a single equation with the proposed result. We scored the latter twice. The calculator only handles whitelisted arithmetic and uses exact fractions. It has no information about which result is correct. This is a restricted form of [program-aided reasoning](https://arxiv.org/abs/2211.10435).

| Output selected | Correct | Invalid | Mean input / output tokens | Mean / p95 seconds | Solves per 1k output tokens |
|---|---:|---:|---:|---:|---:|
| Direct number | 27/200 (13.5%) | 21 | 105 / 12.9 | 0.289 / 1.773 | 10.48 |
| Qwen's equation result | 60/200 (30.0%) | 12 | 138 / 26.1 | 0.541 / 0.821 | 11.51 |
| Exact value of Qwen's expression | **111/200 (55.5%)** | 16 | 138 / 26.1 | 0.541 / 0.821 | **21.29** |

**Calculator effect at identical model compute.** It recovered 52 answers and lost one, a gain of **25.5 points** (95% paired bootstrap 19.5 to 31.5, exact two-sided sign test p = 1.20 × 10⁻¹⁴). All 53 changes occurred when both sides parsed, so the gap is independent of formatting failures. The calculator added about 0.09 ms of selection time per equation relative to reading the model's own result. For the one loss, the written expression applied the expected no-show rate twice while the model stated the correct gift-bag cost. Arithmetic execution cannot check the story interpretation.

The total improvement over the number-only prompt was 42.0 points (35.0 to 49.0). That comparison also changes the response format, permits intermediate working and approximately doubles actual generated tokens. Twelve direct generations and two equations hit the limit. Accuracy counts all 200 questions in each arm. The [paired summary](../evidence/rtx/transfer/summary.json) and [rows](../evidence/rtx/transfer/rows.jsonl) preserve these distinctions.

The [GPT-4 Technical Report, Table 2 and Appendix E](https://arxiv.org/pdf/2303.08774) lists 92.0% on GSM8K and discloses inclusion of some training examples during pretraining. This is full-benchmark context only. Our sample, prompts and tool use differ, and we have no aligned GPT-4 responses for this subset. This one seed does not resolve sampling variability or possible public-data overlap.

## 6. Hardware, throughput and accounting

All local generations used the existing [Qwen3-4B Q4_K_M](https://huggingface.co/Qwen/Qwen3-4B-GGUF) with SHA-256 `7485fe6f11af29433bc51cab58009521f205840f5b4ae3a32fa7f92e8534fdf5`. The host ran Windows 11 Education, Python 3.13.14, a Core i5-12450H, 32 GB RAM, RTX 3050 Laptop 4 GB and NVIDIA driver 617.42. Algorithm Lab's llama.cpp CUDA build 13758 (df263f8d2) offloaded 37/37 layers in each completed session. Settings were 1,280 context, one slot, batch 256, microbatch 128, eight threads, fit off and no context shifts. No weight updates or paid inference.

| Workload | Physical calls | Input / generated tokens | Workload seconds | Median decode tokens/s | Peak device MiB |
|---|---:|---:|---:|---:|---:|
| Calibration, three sessions | 53 | 7,691 / 3,437 | 64.0 | 56.7–56.9 | 2,956 |
| Policy search | 248 | 29,604 / 3,615 | 79.2 | 55.7 | 2,956 |
| Game of 24, including diagnostic | 1,968 | 203,000 / 24,818 | 517.9 | 55.7 | 2,948 |
| AIME 2026 | 30 | 6,129 / 6,666 | 126.0 | 54.5 | 2,956 |
| GSM8K sample | 400 | 48,668 / 7,789 | 168.0 | 54.8 | 2,956 |
| **All physical requests** | **2,699** | **295,092 / 46,325** | **955.1** | | **2,956** |

[Telemetry and log digests](../evidence/rtx/telemetry.json) · [Offline cost replay](../evidence/rtx/replay.json) · [Diagnostics](../evidence/rtx/diagnostics.json)

The first startup attempt stopped before inference when default log verbosity omitted layer counts. Level 4 exposed the offload record. Sampling at 500 ms captured whole-device memory, including the desktop, and may miss brief peaks. The previous lab's 3,084 MiB was a reference. This campaign peaked at 2,956 MiB and 88 °C. Workload times include bookkeeping and exclude model load, input preparation, CPU controls and analysis. Decode speeds are medians of per-request llama.cpp timings. Thermal state and prefix caching can affect comparisons.

Calibration used the first six development items from generator seed 6029. With the original prompt and 192 completion tokens, 19/24 attempts hit the limit and none returned a parseable answer. The compact prompt gave 19/23 parseable attempts. Both scored zero across these six problems. With native thinking enabled, all six single passes hit 192 tokens. This small pilot motivated compact outputs on Game of 24. It cannot rank thinking modes at longer budgets.

Identical model, prompt, seed and temperature requests shared a draw within each stage at identical caps, or after a natural stop strictly inside both caps. No truncated draw was extended. This couples methods for comparison. Some draws might differ if rerun independently. The Game of 24 test charged 6,890 logical requests and 83,664 generated tokens across the arms, while avoiding 4,922 duplicate requests and 58,846 generated tokens through reuse. Much of this comes from intentionally identical controls. This is accounting for a multi-arm experiment. It is not a measured stand-alone speedup.

The server logs matched the ordered decoded-token counts of all 2,699 requests. Offline replay reconstructed controller selection, method outputs and numeric scoring. The first GSM8K replay found a JSON dictionary-key type difference (numeric seed versus text). We retained the [original source](../evidence/rtx/transfer/transfer.py.txt), bound the [reader correction](../evidence/rtx/transfer/replay_lock.json) to the original freeze and compared the serialized summaries. No model draws, predictions, labels or reported values changed.

## 7. Decisions and limits

- **Use the exact CPU solver for four-number puzzles.** Calling Qwen for a search order increased latency and offered no demonstrated lift. On larger public instances, compare against the same node-limited search without a model.
- **Use the equation and calculator path for further word-problem experiments.** It provided the largest isolated gain at identical model compute. Of 89 remaining failures, 16 had unusable expressions and 73 had valid expressions with incorrect values. The next test should target problem translation on new questions, with multiple seeds, a normal free-reasoning direct arm and matched measured costs.
- **Change the controller search space before spending more proposal calls.** Separate policy choices that can affect the current horizon from inactive ones. Compare longer native reasoning on unseen problems after a separate context and VRAM preflight.

The protocol and hashes were recorded locally, without an independent timestamp. All public evaluation sets are now seen. Disjoint development ranks and prompt filtering reduce leakage within this study. They cannot exclude prior exposure during pretraining. The experiment matches upper bounds and uses two same-draw ablations. It does not match FLOPs, power, latency or frontier-model budgets. The findings apply to these tasks and settings.
