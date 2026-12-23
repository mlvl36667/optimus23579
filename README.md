# optimus23579

A C++20 simulator for routing LLM requests across GPUs with different VRAM
capacities. It compares fixed scheduling rules, an ε-greedy contextual bandit,
tabular Q-learning, and a Deep Q-Network (DQN) on latency, fleet energy, and
simulated answer quality.

The static engine serves one request at a time per GPU. The batched engine
models continuous decoding, per-GPU KV-cache limits, and idle, sleep, and
wake transitions. Requests arrive as a Poisson process. The batched learners
update between request arrivals and charge full-fleet energy plus latency and
quality costs for requests that finish in that interval. The final update
includes draining the queues.

## Build and test

You need a C++20 compiler, CMake 3.18+, CPU LibTorch, and nlohmann/json. Install
the system tools for your platform.

```bash
# Debian or Ubuntu
sudo apt install build-essential cmake python3-venv nlohmann-json3-dev

# macOS with MacPorts and Xcode Command Line Tools
sudo port install cmake nlohmann-json
```

From the repository root, create a virtual environment and install PyTorch.
On Intel macOS, the commands below use the verified PyTorch 2.2.2 wheel for
Python 3.9.

```bash
python3 -m venv .venv

# Linux
.venv/bin/python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
# macOS on Apple silicon
.venv/bin/python -m pip install torch
# macOS on Intel (Python 3.9)
.venv/bin/python -m pip install --only-binary=:all: 'torch==2.2.2'
```

CMake locates LibTorch through the Python interpreter you supply. Add
`-DCMAKE_PREFIX_PATH=/opt/local` on macOS if CMake needs the MacPorts prefix
to locate nlohmann/json.

```bash
cmake -S . -B build-cpu -DCMAKE_BUILD_TYPE=Release \
  -DPython3_EXECUTABLE="$PWD/.venv/bin/python"
cmake --build build-cpu -j2
ctest --test-dir build-cpu --output-on-failure
```

If you have a standalone LibTorch installation, pass
`-DTorch_DIR=/path/to/libtorch/share/cmake/Torch` to CMake.

## Run

```bash
./build-cpu/llm_run --engine batched --objective energy --episodes 150 --json run.json
./build-cpu/llm_benchmark --list
./build-cpu/llm_sweep --sweep arrival_energy --outdir sweeps
```

`llm_run --help` lists options for fleet size, workload, training, and diagnostics.
`--mean-interarrival` sets the mean gap in seconds for training and evaluation.
`--objective` accepts `energy`, `balanced`, `quality`, `latency`, and
`energy_q93`. The last objective minimizes system energy subject to a
fleet-average quality target of 0.93.

### Fixed-model routing benchmark

The experiment fixes the model to `SmallLM` on a 2+2+1 GPU fleet. Its
single-stream rate on the large tier is calibrated to the measured
389.9 tokens/s. The three presets offer 1, 5, or 12.5 requests/s. At each
rate, the DQN trains for 150 episodes of 150 requests.

- `least_loaded` chooses the lowest batch fill among compatible GPUs that
  are awake or waking, with a fallback to sleeping GPUs.
- `active_gpu_first` prioritizes busy GPUs with space when the predicted
  completion meets the 3 s target. It falls back to earliest completion.
- `earliest_completion` always selects the quickest forecast, using the
  same queue and wake model as the live DQN's global action.
- The DQN variants are `legacy`, `live` (live queue and wake forecasts),
  `masked` (adds a 3 s deadline mask), and `penalized` (also charges
  100 reward units per actual miss during training). Evaluation is greedy.

```bash
for load in light moderate heavy; do
  for variant in legacy live masked penalized; do
    for seed in 42 43 44; do
      OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 \
        ./build-cpu/llm_benchmark --config "fixed_small_routing_${load}" \
        --dqn-routing "$variant" --training-seed "$seed" --eval-streams 5 \
        --record-trace --outdir benchmarks/calibrated-routing || exit 1
    done
  done
done
```

Each report uses the same held-out seeds (10041–10045) independently of
the training seed. `evaluation_streams` lists each stream's energy per
request, p95 latency, deadline misses, dropped requests, and wake energy.
With `--record-trace`, it also records wake events and request-level
placements and latencies. `final_metrics` reports the first stream.

### Energy budget and shadow price

`llm_shadow` uses tabular Q-learning to minimize latency and quality cost
subject to a fleet energy budget in joules per arrival. In adaptive mode,
the multiplier increases when mean energy exceeds the budget and decreases
otherwise. Training finishes with a frozen-price phase. The report compares
the adaptive policy, a fixed-price control, and heuristics on shared held-out
streams.

```bash
./build-cpu/llm_shadow --budget-j 120 --episodes 600 --dual-period 20 \
  --polish-episodes 200 --initial-price 0.1 --dual-lr 0.0005 \
  --eval-streams 5 --seed 42 --output experiments/shadow/budget_120_seed_42.json
```

Use `--mode fixed` to train fresh Q tables at `--initial-price`.
`--horizon-state 1` (default) includes the remaining arrival count. Use
`--horizon-state 0` to reproduce the diagnostics without it. The initial
seed-42 adaptive runs used 317–381 J/arrival against budgets of 120–180
J/arrival. The consolidation control used 106.4 J/arrival on those streams.

### Policy diagnostics

| Option | Output |
| --- | --- |
| `--debug` | Reward components, placements, and energy accounting |
| `--q-visits PATH` | Training visits, update counts, and Q-values |
| `--q-td-trace PATH`, `--q-reward-stats PATH` | Per-update TD trace and grouped reward and TD statistics |
| `--q-transition-model PATH` | Empirical transition counts, energy, and quality in the batched engine |
| `--dqn-trace PATH`, `--epsilon-trace PATH`, `--q-action-trace PATH` | Evaluation decisions and action values |
| `--dqn-save PATH`, `--dqn-load PATH` | Weights and a checked `.meta` manifest |

Solve an exported Q-learning transition model with
`python3 tools/value_iteration.py transitions.csv --gamma 0.95 --output policy.csv`.
Pass `--q-policy policy.csv` to `llm_run` to evaluate it with matching
workload settings. Value iteration considers actions with observed samples.
At evaluation, uncovered states use `SMALL/least_loaded`. The runner reports
the number of fallbacks. Use `--q-alpha` and `--q-epsilon*` to change the
tabular learner's step size and per-update exploration decay.

## Tiered memory: VRAM, host RAM and SSD

A node can serve a mixture-of-experts (MoE) model whose weights do not fit in
VRAM. The shared weights (attention, embeddings, router) and a KV-cache reserve
stay in VRAM. The hottest experts fill the rest of VRAM, the next-hottest fill
host RAM, and the remainder is read from SSD. Each node has one fixed placement,
set by its VRAM tier and its `HostSpec` (RAM, SSD, bandwidths, host power).

A decode step reads, per tier, the experts the batch touches. With routing
probabilities `p_r` (Zipf-skewed by rank, exponent `--zipf`), a batch of `B`
tokens touches `sum_r 1 - (1 - p_r)^B` distinct experts, so offloaded bytes grow
with the batch, more slowly than `B`. The step time is the sum of the VRAM,
RAM and SSD read times (`--overlap 1` takes the slowest tier instead). Nodes
without a `HostSpec` and models without a `MoESpec` behave exactly as before.

```bash
# Decode speed, energy per token and placement of one model on several node types
./build-cpu/llm_tiered curves --model qwen3-30b-a3b --nodes LARGE:none,SMALL:ram,SMALL:ssd
# A fleet serving a request stream; node = TIER:HOST[:COUNT], HOST = none|ram|ssd|ram_ssd
./build-cpu/llm_tiered fleet --pool qwen3-30b-a3b --nodes LARGE:ram:1,SMALL:ram:2 \
  --rate 2 --target 10 --json fleet.json
```

Model presets: `qwen3-30b-a3b`, `gpt-oss-20b`, `gpt-oss-120b`. The bandwidths
and routing skew are calibrated on measured llama.cpp runs
([`tools/tiered/measure_moe.py`](tools/tiered/measure_moe.py),
`llm_tiered calibrate`); measurements, fit errors and first simulator results
are in [`experiments/tiered/RESULTS.md`](experiments/tiered/RESULTS.md). Prices
in `llm_tiered fleet` are assumptions. `gpt-oss-20b` is not measured.

The optimised scheduler runs on this model with
`llm_benchmark --config tiered_qwen3_routing` (or `tiered_gptoss120b_routing`) and
`--tiered-model`, `--tiered-hosts`, `--tiered-ram-gb`, `--tiered-placement`; see
`tools/tiered/run_scheduler.sh` and `tools/tiered/summarize_scheduler.py`.

Not modelled: prompt prefill (all experts are touched once per layer, which
is slow from SSD), correlated routing between tokens of one sequence, and
per-layer differences in expert popularity.

## Calibration and limitations

GPU idle and peak active power are based on measurements from an RTX 3070 Ti
and RTX 3090, with an interpolated middle tier. Model decode speed and
energy per token come from single-stream Ollama runs on the RTX 3090.
The measurement scripts and raw data are in
[`tools/`](tools). Calibrated constants live in
[`src/domain.cpp`](src/domain.cpp).

Sleep power, wake-up cost, KV-cache capacity, batching curves, and answer
quality remain estimates. The reported results depend on the simulator's
decode model and workload.
