# Tiered memory (VRAM + RAM + SSD): measurements and first results

Measured numbers come from one host (`alma`: Ryzen 9 3900X, dual-channel DDR4, NVMe SSD,
RTX 3090 on PCIe 4.0 x16, RTX 3070 Ti on PCIe 4.0 x4), with llama.cpp (CUDA, 12 threads).
The machine was shared with other jobs (load average 4 to 13), so single numbers carry about
±20% noise. Raw data: `tools/tiered/*_measurements.json`. Model outputs: `experiments/tiered/*/*.csv`,
produced by `tools/tiered/sweep.py`. Everything marked "model" is a simulator prediction, not a measurement.

## Measured decode speed (tokens/s, batch 1)

| Model | Experts in | RTX 3090 | RTX 3070 Ti |
| --- | --- | ---: | ---: |
| Qwen3-30B-A3B Q4_K_M (18.6 GB) | all in VRAM | 196.9 | does not fit |
| | 25% in RAM | 63.4 | |
| | 50% in RAM | 37.1 | |
| | 62% in RAM | | 24.5 |
| | 75% in RAM | 25.9 | 20.8 |
| | 88% in RAM | | 19.1 |
| | 100% in RAM | 17.6 | 17.8 |
| | 100% in RAM, page cache limited to 4 / 8 / 12 GB (rest read from SSD) | 2.5 / 4.3 / 6.1 | |
| gpt-oss-120b MXFP4 (63 GB) | 72% in RAM | 17.0 | |
| | 83% in RAM | 15.3 | |
| | 94% in RAM | | 12.7 |
| | 100% in RAM | 10.6 | 11.8 |
| | 100% in RAM, page cache limited to 24 / 40 / 56 GB | 3.6 / 5.3 / 1.7 | |

A 117B-parameter model runs on a single 3090 or even a 3070 Ti with RAM for the experts. With all experts in
RAM the two cards are equally fast within noise (10.6 vs 11.8 and 17.6 vs 17.8 tokens/s), because host memory
bandwidth, not the GPU, sets the speed. The SSD-limited runs are rough: they depend on how warm the page cache is
(the 56 GB run is slower than the 40 GB run, and batch 2 runs faster than batch 1).

## How well the model reproduces the measurements

`llm_tiered calibrate` fits bandwidths and routing skew on the runs without a memory limit.

| Fit | Points | RMS error of ln(tokens/s) |
| --- | ---: | ---: |
| Qwen3-30B-A3B, VRAM + RAM, batch 1 to 16, both GPUs | 40 | 0.055 (5.6%) |
| gpt-oss-120b, VRAM + RAM, batch 1 to 16, both GPUs | 17 | 0.113 (12%) |
| Qwen3-30B-A3B, SSD (page cache limited) | 7 | 0.28 (32%) |
| gpt-oss-120b, SSD (page cache limited) | 9 | 0.96, not usable |

Fitted effective bandwidths (Qwen3): GPU 410 GB/s (3090), host RAM 25 GB/s, SSD 3.35 GB/s. The 3070 Ti figure
(101 GB/s) was only measured with most experts in host memory and also absorbs the per-layer CPU-GPU hand-over
over its x4 link. gpt-oss-120b needs a GPU-side efficiency factor of 2.17 and a CPU-side factor of 1.07 relative to
Qwen3 (different quantisation and kernels). The routing-skew exponent (Zipf s = 1.06 for Qwen3) is not measured
from routing logs, only inferred from how step time grows with batch size.

## Results from the simulator (model, calibrated as above)

1. **Batching helps offloaded nodes less than dense ones.** A batch of B tokens touches different experts, so the
   bytes read from RAM grow with B. For gpt-oss-120b on a 3090 with RAM, throughput rises from 19 tokens/s at
   batch 1 to 54 at batch 32. A dense model whose weights stream from RAM would gain nearly B-fold.
2. **RAM size sets the speed once experts spill to SSD** (gpt-oss-120b, batch 1, popularity-blind placement):
   3090 node 2.6 tokens/s with no RAM for experts, 8.0 with 32 GB, 19.2 with 48 GB or more. 3070 Ti node 1.8,
   3.5, 6.5 and 12.3 tokens/s with 0, 32, 48 and 64 GB. Beyond the point where the experts fit in RAM, more RAM adds nothing.
3. **Energy per token rises about tenfold with offload.** Node-level energy at batch 1: Qwen3 on the 3090 in VRAM
   0.93 J/token; on the 3070 Ti with RAM 7.1 J/token; gpt-oss-120b on the 3090 with RAM 11.7 J/token. Batch 32
   brings gpt-oss-120b down to 4.2 J/token.
4. **At low load the cheap hybrid node uses less energy per request.** Qwen3, one node, requests of about
   100 tokens: below roughly 0.7 requests/s the 3070 Ti node with 32 GB RAM needs fewer joules per request than
   the 3090 node (719 vs 912 J at 0.2 requests/s), because it idles at 114 W instead of 168 W. It misses the
   10 s response target for 4 to 28% of requests at 0.02 to 0.2 requests/s, the 3090 node for none.
5. **Popularity-aware expert placement could be worth a lot (model prediction only).** llama.cpp places whole
   layers per tier. If the most-used experts sat in VRAM instead, the model predicts gpt-oss-120b on a 3090 with
   RAM at 55.6 instead of 19.2 tokens/s (2.9x), and Qwen3 on a 3070 Ti with RAM at 34.3 instead of 22.0
   (1.6x). The gain depends strongly on the routing skew: for gpt-oss-120b on the 3090 it ranges from 1.4x at
   s = 0.5 to 5.5x at s = 1.6 (`zipf_sweep.csv`). It needs routing statistics of real prompts to confirm.
6. **Serving gpt-oss-120b at a 10 s target** (3090 node with 64 GB RAM, about $1540 at the assumed prices):
   with layer placement 56% of requests miss the target even at 0.02 requests/s, because one request takes
   about 5 s to decode and a wake-up adds 4.7 s. With popularity-aware placement 0.6% miss at 0.02 requests/s and 6%
   at 0.2 requests/s. A 3070 Ti node ($1040) misses 23% to 83% in the same range. Both saturate near
   0.4 to 0.8 requests/s.

## Limits of these results

- Prefill is not modelled (the simulator never did). From SSD or RAM it is slow, because a long prompt touches
  nearly every expert in every layer.
- Experts of consecutive tokens of one sequence are assumed to be drawn independently; real routing is correlated,
  which would make batched offload cheaper than predicted.
- Prices ($800 / $300 for used 3090 / 3070 Ti, $500 host, $3 per GB RAM, $0.08 per GB SSD) and the host power
  figures (40 W idle, +60 W CPU while serving from RAM) are assumptions, not measurements. No wall-power meter was available;
  GPU power comes from `nvidia-smi`.
- Answer quality uses the simulator's stylised `capability` values (0.80 for Qwen3-30B-A3B, 0.95 for
  gpt-oss-120b), not benchmark results.
- The SSD tier is the weakest part of the model, see the fit table above.

## Scheduler re-run on the measured model

`llm_benchmark` now takes `--tiered-model` (and `--tiered-hosts`, `--tiered-ram-gb`, `--tiered-placement`):
every node of the fleet serves one MoE model from the calibrated physics, with 64 GB of host RAM. The fleet is the
usual 2 SMALL + 2 MEDIUM + 1 LARGE (a 3070 Ti-like card, an interpolated 16 GB card, a 3090-like card).
Runs: `tools/tiered/run_scheduler.sh`. Learners and flags as in `tools/slurm/load_sweep.sbatch` and `submit_unified.sh` (`--mask-free-slot --beta-d 0.641`): DQN (40 episodes, masked
routing, hybrid actions, per-GPU features), meta-controller (400 episodes, checkpoint selection on 8 validation
streams), the scheduled switch (`switch_oracle` in the JSON) and the heuristics. Three training seeds, five held-out evaluation streams,
the 10 s (Qwen3) or 20 s (gpt-oss-120b) response target. SLO cost = energy per request plus the miss penalty
(500 / 1500 mWh per missed request). Numbers are means over seeds; the heuristics are deterministic, so their spread is zero.
The meta-controller's rate bins were set for a fleet serving hundreds of requests/s, so observed rates are divided by
`--rate-reference-scale 0.02`. Tables: `experiments/tiered/scheduler/*_summary.csv`, raw JSON next to them.

| Scenario | Scheduler | SLO cost, mWh/request | Energy, mWh/request | Missed | p95 latency, s |
| --- | --- | ---: | ---: | ---: | ---: |
| Qwen3-30B-A3B, 1 to 12 requests/s | DQN | 25.16 ± 0.07 | 22.71 | 0.49% | 5.0 |
| | earliest completion | 20.08 | 19.99 | 0.02% | 5.6 |
| | meta-controller (10 s forecast) | 20.23 ± 0.21 | 20.14 | 0.02% | 5.6 |
| | active GPU first | 32.33 | 22.24 | 2.0% | 6.3 |
| | least loaded | 416.27 | 63.16 | 70.6% | 246 |
| gpt-oss-120b, 0.1 to 1 requests/s, popularity-blind placement | switch oracle | 695.1 | 423.4 | 18.1% | 27.8 |
| | DQN | 730.9 ± 47.1 | 450.2 | 18.7% | 27.9 |
| | meta-controller | 708.2 ± 7.8 | 422.6 | 19.0% | 28.1 |
| | active GPU first | 1009.6 | 348.0 | 44.1% | 33.4 |
| | least loaded | 1645.0 | 224.0 | 94.7% | 257 |
| same, popularity-aware placement (model prediction) | switch oracle | 246.4 | 246.4 | 0.0% | 11.4 |
| | meta-controller | 252.6 ± 0.8 | 251.8 | 0.05% | 12.3 |
| | DQN | 255.5 | 255.5 | 0.0% | 10.9 |
| | least loaded, speed-aware | 385.7 | 385.7 | 0.0% | 9.0 |
| | active GPU first | 558.8 | 217.0 | 22.8% | 30.3 |

What the runs show:

1. **The learned schedulers do not beat earliest completion (EC).** The meta-controller is within 1.5% of EC in either
   direction (0.7% above on Qwen3, 1.5% above on gpt-oss-120b, 1.2% below with popularity-aware placement). The DQN is
   25% above EC on Qwen3, 4.8% above on gpt-oss-120b with whole-layer placement (the seeds differ by 47 mWh/request),
   and level with it with popularity-aware placement. On this fleet the nodes differ a lot in speed (22 to 187 tokens/s
   on Qwen3, 12 to 19 on gpt-oss-120b), and choosing the node that finishes first already captures most of the benefit.
2. **Active GPU first and plain least loaded are poor on a fleet of hybrid nodes** (44% and 95% missed on gpt-oss-120b).
   Both ignore that the nodes are slow and unequal. A likely cause is that they fill the slow nodes, which was not checked per node.
3. **Offload decides whether the fleet meets the target.** With whole-layer placement (what llama.cpp does) the best
   scheduler still misses 18% of the 20 s targets on gpt-oss-120b; the scheduled switch gains little (695 vs 698).
   With popularity-aware placement, a model prediction that depends on the routing skew, no request is missed and the
   SLO cost falls by 63%. Placement matters more than scheduling here.
4. **Overload hides scheduling.** At 0.2 to 2 requests/s on gpt-oss-120b (`gptoss120b`, peak above the fleet's capacity)
   every scheduler misses 56 to 96% of requests and the best four are within 3% of each other in SLO cost
   (1133 to 1165 mWh/request).
5. **A fast node that holds the whole model carries most of the load.** Alone, the 3090-like node meets the 10 s target
   at 8 requests/s (p95 4.5 s, 35.8 J/request) and saturates near 10.6 requests/s (6.7% missed at 12). The hybrid nodes
   matter only in the 12 requests/s phase of the schedule, which is why EC, the scheduled switch and the meta-controller differ by under 1% on Qwen3
   (20.1 to 20.2 mWh/request), the DQN loses 25%, and the weak heuristics lose 1.6 to 21 times.

Not run: a Qwen3 scenario at 3 to 30 requests/s (`qwen3heavy`), because one training run would have taken over an hour
on the shared host. Whether a learned policy can beat earliest completion needs a fleet where the choice is less
clear-cut than here.
