# Stage 3 protocol

Before Stage 3 scoring, lock dataset generation, selected IDs and source. The three cache configurations share one long synthetic prompt, 4096 context, fixed weight hash, GPU layers and batch sizes. Compare sampled total-device VRAM and reported prefill/decode on this workload. Select q8_0 for the research runs after checking full offload and headroom.

## Native thinking

The six audit tasks are two from each hard stratum (MATH L4, L5 and AIME 2025). Test native thinking at 1024 and 3072 output tokens with identical prompts and seeds, and compare with a no-thinking pass at 1024 from the contest study. Report length stops, parser failures and actual cost. Analysis is descriptive given six items.

## Interactive contest solver

Use the same shuffled 32 items for both arms (10 unused MATH-500 per level, 12 text-only AIME 2025 from MathArena). Direct and interactive share a 1024 total output cap. Step tools interrupt visible generation after a completed mathematical command and supply a result. Up to two results can be inserted, with all generated tokens charged. The ablation uses the same initial instructions and draw, then returns an unavailable message at each tool call. It measures the effect of providing the calculation once the model asks, within the same cap. Score exact rational answers and include incomplete answers. Alternate order by item. Primary contrast is interactive against direct, using exact McNemar and item bootstrap. Report prompt cost including both logical and freshly evaluated input tokens. Full AIME leaderboards provide descriptive context for the subset, with different prompts, counts and budgets.

## Router

Train probabilities only on archived Stage 2A decisions, with beta-binomial smoothing and a broad prior estimated on the same archive. The public rule examines constraint language. A confidence estimate controls escalation to the complementary modality. For disagreements compare a focused constraint check to voting, and ablate that check with otherwise identical draws. Report reliability bins on held-out decisions and calibration loss, actual accuracy and compute tradeoffs. Freeze the exact policy in the router protocol before using new answers. Evaluation uses new GSM8K questions and fresh parameter instances in six existing templates. Prior training contamination for public benchmarks is unknown.
