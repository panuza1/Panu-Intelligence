# Research plan

This is the initial plan from 2026-12-28. See the [frozen protocol](PROTOCOL.md), [supplementary arithmetic experiment](TRANSFER.md), [results](LOCAL_RESULTS.md) and [replay guide](REPLAY.md) for actual Windows runs and changes to the plan.

## Beyond parameter scaling

**Research question** — How far can frozen small-model reasoning improve through budget-aware search, public verification and cross-task controller optimization?

The target is a local Qwen3-4B Q4_K_M. The research aims to measure the gap against a specified frontier system for particular tasks. It cannot establish general intelligence from a narrow benchmark. If the gap remains, quantify it and analyze where the controller fails.

### Related work

| Work | Relevance |
|---|---|
| [Snell et al., Scaling LLM Test-Time Compute Optimally (2024/ICLR 2025)](https://arxiv.org/abs/2408.03314) | Adaptive per-problem allocation can improve efficiency and, under particular compute-matched conditions, outperform substantially larger models. |
| [Wang et al., Self-Consistency (2022)](https://arxiv.org/abs/2203.11171) | Independent reasoning samples and answer aggregation give an important baseline. |
| [Shinn et al., Reflexion (2023)](https://arxiv.org/abs/2303.11366) | Language agents can use feedback and episodic experience without weight updates. |
| [Huang et al., Large Language Models Cannot Self-Correct Reasoning Yet (2023)](https://arxiv.org/abs/2310.01798) | Intrinsic self-correction alone may fail or reduce accuracy, motivating a distinct feedback ablation. |
| [Romera-Paredes et al., FunSearch (2023)](https://doi.org/10.1038/s41586-023-06924-6) | Iteratively combining generated programs with automated evaluation has produced mathematical discoveries. |
| [Novikov et al., AlphaEvolve (2025)](https://arxiv.org/abs/2506.13131) | Evolutionary code modification guided by evaluators extends algorithm discovery. |
| [What If We Allocate Test-Time Compute Adaptively? (2026)](https://arxiv.org/abs/2602.01070) | Verifier-directed allocation and iteration are active research topics. Similarity limits novelty claims. |

This is a targeted initial literature review, checked 2026-12-28. The proposal combines established directions. A defensible contribution would require reproducible evidence of the accuracy/cost behavior of this specific constrained controller, plus wider literature search and comparison with close prior methods. UCB, verification, prompt search and evolutionary selection are established ideas. No claim of a new scientific algorithm is made.

## Proposed controller

A candidate step chooses either an independent sample or a repair of the selected candidate. All calls use the same frozen model. Let the initial per-call scale be b = B / K, where B is the completion-token cap and K is the maximum call count.

For witness tasks, the observable progress g is the nonnegative improvement of the best public verifier score. A satisfying witness receives score 1; partial scores reflect constraint violations. For answer-only tasks, g is the rise in the largest answer vote count divided by K. Agreement is a weak heuristic and can confidently select an incorrect answer.

For action a, record n(a), the number of calls of that type, and the cumulative cost-normalized observed reward, g*b/max(1, generated tokens). The controller chooses an unexplored action first, otherwise maximizes the mean observed reward plus:

- exploration * sqrt(log(t+1)/n(a))
- repair_bias for repair only

The above is a pragmatic UCB-inspired heuristic for nonstationary search. UCB's usual stationary-bandit guarantees do not follow here.

The token cap for the next call depends on the per-call scale and base_share. When the most recent action gives no progress, the cap is increased by 25%. A small reservation is maintained for future calls. Public verifier acceptance or sufficient agreement stops the search early. Both caps are enforced at the client. Backend-reported completion tokens are used, including reasoning tokens to the extent the server counts them.

The policy genome has five fields:

| Gene | Search space |
|---|---|
| exploration | continuous [0, 2] |
| repair_bias | continuous [-1, 1] |
| agreement | integer 2–4 |
| base_share | continuous [0.5, 1.5] |
| strategy | default, decompose, backward, constraints, concise |

The strategy gene chooses a predefined reasoning hint. The concise hint tests whether prompting for shorter reasoning helps. It does not compress hidden activations or chain-of-thought traces.

A seeded random mutation or bounded LLM JSON proposal modifies the genes. A proposed policy is measured on dev with objective:

    accuracy - penalty * mean_completion_tokens / completion_budget

A candidate with a higher dev objective is evaluated on validation. Promotion requires a strictly higher validation objective and no validation accuracy decrease. The winning controller is saved and becomes the parent of the next round. Only controller fields are changed; generated code is never executed. This is limited, system-level recursive improvement. No neural weights are trained and no open-ended rewriting or guarantee of recursive growth is implied.

## Task families and evaluation boundary

| Family | Public information | Online verifier | Private metric |
|---|---|---|---|
| Countdown | numbers and target | exact rational arithmetic and number usage | valid witness |
| Subset sum | list and target | unique zero-based indices and sum | valid witness |
| Graph coloring | graph and allowed colors | proper coloring | valid witness |
| Word math | question only | unavailable | exact numerical equality |

Countdown uses an AST whitelist and rational arithmetic, never eval. The subset and coloring validators parse bounded JSON arrays. The word-math prompts contain no evaluator gold. GSM8K imports use the word-math evaluation boundary. All real evaluation occurs over chosen outputs, including invalid formatting and incomplete generations as failures.

Synthetic tasks are guaranteed to have solutions because generation constructs attainable targets and colorable graphs. Difficulty tiers are structural (number of inputs or vertices, edge density, template complexity). They are not empirically calibrated difficulty scores. Exact-question deduplication prevents literal duplicates across the splits, but templates are shared and distributional leakage is still possible. The test is a reproducible held-out file, not a secret challenge or cryptographically isolated execution service.

A deterministic classical control uses recursive arithmetic search, exhaustive subset selection and constraint-guided graph backtracking (two-second timeout by default). None of the controls needs the private numeric gold. The initial CPU audit shows these synthetic witness tasks are mostly solvable by conventional search, which limits their value for claiming frontier superiority. This is useful calibration. It motivates a second-stage benchmark with larger instance distributions, harder out-of-distribution tasks, and public math/code benchmarks with independently administered evaluation.

## Hypotheses and experiment design

1. H1 — adaptive search improves accuracy relative to the short direct baseline at an acceptable computation increase.
2. H2 — at comparable completion caps, adaptive search offers better accuracy/cost tradeoffs than long single-pass generation or fixed sampling with a verifier.
3. H3 — evolved controller policies generalize to held-out tasks better than a default controller. Compare random mutations with LLM-driven policy mutation.
4. H4 — removing public verification reduces witness success; removing repair helps or hurts depending on whether independent samples are better than revisions.
5. H5 — the selected local system may match or outperform a specified frontier snapshot on selected held-out tasks. This is a hypothesis; a match on simple problems is weak evidence.

For an initial real campaign, set the hardware, exact model identity, sampling settings, completion budget, seed list, development size, final test size, and frontier system before opening test. Start with a pilot on dev. Suggested progression is 60 tasks per split, then 240 or larger for a final run. Use at least three sampling seeds. Freeze one policy before evaluating test and record its SHA256. Where possible, pre-register a larger external or out-of-distribution set. Use the same task prompt and answer format for each baseline. Do not use the private answer during inference.

Report local accuracy and the frontier gap by family, difficulty and overall. Track prompt and generated tokens, number of calls, wall time, p95 latency, and tuning cost. Compare `direct` (per-call token cap) and `long` (full cap). Verify that differences are not driven simply by unequal actual compute. Use fixed-cap families and paired comparisons among the candidate methods. A proper cost-matched campaign additionally sweeps several caps (e.g., 256, 512, 1024, 2048) and plots accuracy against actual total tokens and latency. Token counts from different tokenizers are approximate cost comparisons; FLOPs and energy must be measured separately for a stricter claim.

For frontier comparison, explicitly label direct frontier (same original prompt, no tools) and augmented frontier (comparable public verifier/allowed tools if feasible). The direct comparison studies whole-system capability and is not a same-scaffold model-size experiment. A stronger claim requires testing both models with comparable scaffolds and transparent cost accounting. External responses must be collected independently, with complete provenance and model identifiers.

For each comparison, the tool calculates paired accuracy difference and a 95% stratified bootstrap interval from 2,000 deterministic resamples. This preserves family/difficulty composition and pairs by problem ID. It is per run and does not account for across-seed variance or multiple hypothesis testing. Report the seeds separately, and use a pre-registered primary comparison to reduce false discovery. On simple scores near 100%, an apparently narrow gap may reflect a ceiling effect.

A defensible initial *beat* criterion is a strictly positive lower bound of the pre-registered paired interval on a sufficiently hard held-out benchmark, alongside consistent seeds and documented budgets. A point-estimate tie does not establish equivalence. A formal equivalence experiment would need a predeclared margin, sufficient sample size and appropriate equivalence testing.

## Status and limitations at initial handoff, 2026-12-28

- Real LLM inference requires the local model weights and a compatible running server. The authoring environment had neither a CUDA device nor a llama.cpp server or model. HTTP transport is tested against a local mock server only. RTX 3050 memory and speed have not been measured.
- No frontier model outputs were obtained. The importer accepts externally collected responses with stated provenance and cannot authenticate authorship.
- Classical CPU reference accuracy is real, while all fixture outputs and costs are artificial. The fixture mutation history demonstrates software behavior, not the success of recursive improvement.
- Only the synthetic task suite and local GSM8K importer are implemented initially. MATH-500, HumanEval/MBPP, ARC-AGI, BBH and GPQA adapters are future research work; broader benchmarks are needed for breadth. No generated source code can be executed by the framework.
- The policy search is bounded and operates on a small predefined grammar. Claims of genuinely novel algorithm discovery, learned reasoning compression, or weight-level RSI require additional work.
- Evolution repeatedly consults validation. This makes validation a selection set. Keep a final untouched test, and pre-register future unseen distributions.
- The objective penalizes completion tokens only. Prompt tokens, tuning cost and latency are measured separately. The local client checks reported caps; unsupported or omitted token usage fails the run rather than estimating values.
- Runs are single process. Completed row-level checkpoints persist through interruptions. In-flight or failed requests may have spent unlogged compute. Resume repeats only incomplete rows. Full hardware resource telemetry, exact inference FLOPs, and cross-seed aggregation remain external measurements.
- Core code requires no third-party Python packages. The model and inference runtime have their own licenses and versioning. The official Qwen GGUF card identifies Qwen3-4B-GGUF as Apache-2.0.

## Initial research decisions

First gather the real pilot, diagnose formatting/truncation and check VRAM. If results plateau, examine failures by family rather than expanding controller complexity immediately. Compare native thinking against non-thinking with matched budgets. Only after these results, consider richer strategy grammars, trajectory compression, out-of-distribution benchmark generation, or model-weight experiments with explicit approval.
