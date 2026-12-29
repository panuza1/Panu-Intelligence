# Stage 4 reasoning experiments

Stage 4 tests three distinct ways to improve problem solving with an unchanged Qwen3-4B Q4_K_M. The contest graph decomposes numerical targets before generating full solutions. A finite-model language delegates exhaustive combinatorial work to a bounded exact interpreter. A classical scheduling study measures the effect of admissible bounds, strategy reuse and adaptive work allocation with independent optimality checks. [Contest protocol](STAGE4_PROTOCOL.md) · [Decomposition design](STAGE4_SEARCH.md) · [Finite-model follow-up](STAGE4_FINITE.md)

## Real workloads at 8,192 context

The previous campaign's 8,192-token test used filler. Stage 4 used two new scheduling problems with more than 190 public transition rows each. The first candidate workload tokenized to 8,265 tokens and was rejected before generation. The resized and separately frozen tasks consumed 6,972 and 6,957 prompt tokens with room for a 512-token response. Both completed on the RTX 3050 with 37/37 layers, q8_0 K/V and **3,543 MiB** peak sampled device memory. They generated 206 and 230 tokens with normal stops and both returned incorrect fees.

A deterministic parser and bounded search found feasible optimal paths of 321 and 273, matching independent dense dynamic programming and the generator's backward cost recurrence. Both instances certified optimality after 81 popped states, including pruned states. Qwen's lower guesses were infeasible as minima. This establishes context and memory feasibility on data that matters to solving the task. It also shows that long input alone left the planning problem unresolved. [Real input measurements](../evidence/stage4/stress-analysis.json) · [Scheduling records](../evidence/stage4/resource-study.json)

## Strategy evolution and search with exact bounds

We hold resource-constrained scheduling graphs in a common state representation. For each layer and station, the search keeps a set of nondominated cost and resource pairs. Feasibility depends on a capacity and remaining resource. A suffix lower bound prunes states that cannot reach the limit or cannot improve the incumbent. An evolved ordering uses cost plus a resource price selected on 24 development graphs. The selected price was 4. A stronger branch-and-bound version also uses four precomputed weighted suffix costs and subtracts each weight times the remaining capacity. This yields an admissible lower bound and preserves verifiable optima.

| Search | Exact at 64 visits | Exact at 128 visits | Exact at 512 visits | Certified at 128 visits |
|---|---:|---:|---:|---:|
| Fee order | 15/72 | 30/72 | 59/72 | 15 |
| Learned order | 45/72 | 56/72 | 70/72 | 17 |
| Learned without dominance | 44/72 | 54/72 | 68/72 | 11 |
| Learned without bounds | 31/72 | 33/72 | 48/72 | 0 |
| Unpruned | 0/72 | 0/72 | 4/72 | 0 |
| Learned order with dual bounds | **50/72** | **65/72** | **72/72** | **56** |

At 128 visits, learned order gained 36.1 percentage points over fee order (29 wins, 3 losses, 95% paired bootstrap interval 23.6 to 48.6 points, exact p = 2.56 × 10⁻⁶). The extra bounds gained 12.5 points over the same learned order (9 wins, zero losses, 5.6 to 20.8 points, p = .00391). At 512 visits the dual version certified all 72. Every reported certificate matched the independent reference and every incumbent path passed transition and resource checks. These are classical algorithm results on structured public inputs. [Parameters, witnesses and paired tests](../evidence/stage4/resource-study.json)

At the 128-visit setting, median runtime including suffix preprocessing was 223 microseconds for fee order, 228 for learned order and 380 for the dual variant. The exact dense reference took 509 microseconds. Precomputed bounds shift some work outside the expansion loop. Equal visit counts therefore match a search quota, not literal CPU time. [Five shuffled timing replicates](../evidence/stage4/resource-timing.json)

In a follow-up on 72 new graphs, the reference fixed policy used 6,761 visits. A resumable round-robin policy reached the same 58 correct and 49 certified with that total. Prioritizing tasks with the fewest frontier states that might improve the incumbent reached 61 correct and 61 certified using the same 6,761 visits. The accuracy change was 4.17 points (7 wins, 4 losses, exact p = .549). The allocation favored completing proofs on a subset, and the 95th percentile workload rose from 128 to 181 visits per item. [Adaptive allocation evidence](../evidence/stage4/allocation.json)

## Native thinking in the larger context

The six-item audit solved 1/6 at a 2,048-generated-token ceiling. Five runs exhausted their budget and lacked a parseable answer. At 6,144 on the four preselected questions, Qwen solved 1/4 and three exhausted their budget without a final. On these four, the longer configuration gained one paired answer with zero losses (exact p = 1.0). It averaged 5,875 generated tokens and 129.0 seconds compared with 40.1 seconds at 2,048 on the same four. The device peak was 3,533 MiB, and every request fit its reserved context. Longer generation recovered one answer in this sample and left substantial truncation. [Native audit](../evidence/stage4/native-analysis.json)
