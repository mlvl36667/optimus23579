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

The experiment fixes the model to `SmallLM` and uses a 2+2+1 GPU fleet. At
each arrival rate, the DQN trains for 150 episodes of 150 requests, then all
three policies evaluate the same held-out stream of 150 requests. Training
uses seed 42 and evaluation uses seed 10041.

- `least_loaded` picks the lowest batch fill among compatible GPUs that are
  awake or waking, with a fallback to sleeping GPUs.
- `active_gpu_first` prefers a busy GPU with space to admit the request and a
  predicted completion within 3 seconds of arrival. It uses current queue
  contents and accounts for wake delay. If no GPU can admit the request
  without queueing and meet the target, it chooses the earliest predicted
  completion.
- `dqn` learns GPU placement under the energy objective with a fixed model.
  Evaluation is greedy.

```bash
for load in light moderate heavy; do
  OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 \
    ./build-cpu/llm_benchmark --config "fixed_small_routing_${load}" \
    --outdir benchmarks/fixed-small-routing || exit 1
done
```

| Mean requests/s | `least_loaded` (J/request) | `active_gpu_first` (J/request) | Legacy DQN (J/request) |
| ---: | ---: | ---: | ---: |
| 1 | 115.70 | 154.92 | **112.73** |
| 5 | 62.05 | 40.60 | **39.63** |
| 12.5 | 43.64 | **23.51** | 32.21 |

At 12.5 requests/s, `active_gpu_first` had a p95 latency of 0.33 s. The DQN
used 37% more energy, had a p95 latency of 4.88 s, and missed the 3 s target
on 26.7% of requests. The other runs met the target for every request. All
runs completed all requests with the same simulated quality. These results
come from one simulated evaluation stream per rate. Each JSON report includes
energy per request, p95 latency, deadline miss rate, and dropped requests.

The fixed-model presets also support incremental DQN routing changes. `live`
uses predicted completion times from the current queue and power state. `masked`
adds the 3 s action mask during training and evaluation, with the fastest route
as a fallback. `penalized` also charges 100 reward units per actual miss during
training. Each policy is evaluated with the same metrics and energy objective.

```bash
for variant in legacy live masked penalized; do
  OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 \
    ./build-cpu/llm_benchmark --config fixed_small_routing_heavy \
    --dqn-routing "$variant" --eval-streams 5 --outdir benchmarks/dqn-routing || exit 1
done
```

`evaluation_streams` lists all held-out seeds and per-stream metrics. The
original `final_metrics` field reports the first stream. The updated routing
modes apply to the fixed-model batched presets.

Across five streams at 12.5 requests/s, `live` reduced DQN energy from 31.94
to 22.93 J/request and deadline misses from 178/750 to 0/750. The
`active_gpu_first` baseline matched both results. The masked and penalized
variants also met every deadline and averaged 28.15 J/request.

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
