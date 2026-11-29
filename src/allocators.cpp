#include "llm_alloc/allocators.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <tuple>

#include "llm_alloc/batched_simulator.hpp"

namespace llm_alloc {

namespace {
// Seed a mt19937_64 either from a given seed or random_device.
std::mt19937_64 make_rng(std::optional<uint64_t> seed) {
    if (seed.has_value()) return std::mt19937_64(*seed);
    std::random_device rd;
    return std::mt19937_64((static_cast<uint64_t>(rd()) << 32) ^ rd());
}

// Pick a uniformly-random element index in [0, n).
size_t rand_index(std::mt19937_64& rng, size_t n) {
    std::uniform_int_distribution<size_t> dist(0, n - 1);
    return dist(rng);
}

// Project the fixed-model queue through decode completions, using the same
// batch-dependent decode rate as the simulator and assuming no future arrivals.
double predict_service_time(const GPU& gpu, const LLM& model,
                            const GPUObservation& state, int tokens, int capacity) {
    auto batch = state.active_remaining_tokens;
    size_t queued = 0;
    double elapsed = 0.0;
    double request_remaining = tokens;
    bool admitted = false;
    while (true) {
        while (batch.size() < static_cast<size_t>(capacity) && queued < state.waiting_tokens.size())
            batch.push_back(state.waiting_tokens[queued++]);
        if (batch.size() < static_cast<size_t>(capacity)) admitted = true;

        const int batch_size = static_cast<int>(batch.size()) + (admitted ? 1 : 0);
        double step = decode_step_duration(model, gpu, batch_size);
        double next_finish = batch.empty() ? request_remaining :
            *std::min_element(batch.begin(), batch.end());
        if (admitted && request_remaining <= next_finish)
            return elapsed + request_remaining * step;

        elapsed += next_finish * step;
        if (admitted) request_remaining -= next_finish;
        for (double& remaining : batch) remaining -= next_finish;
        std::erase_if(batch, [](double remaining) { return remaining <= 0.0; });
    }
}

// State-aware GPU choice among a set of candidate GPUs (all already known to
// fit the chosen model).  A real scheduler never places work on a random GPU:
// it avoids waking sleepers when a live GPU is available, and otherwise sends
// the job to the least-loaded one.  Preference order:
//   1. Prefer GPUs that are NOT asleep (avoid paying wake-up latency/energy),
//      unless every candidate is asleep.
//   2. Among the preferred set, pick the least-loaded: on the batched engine
//      that is the lowest batch-fill (most free KV-cache), tie-broken by the
//      earliest busy_until; on the static engine it is simply the earliest
//      busy_until.
// Returns nullptr only if candidates is empty.
GPU* pick_gpu(const std::vector<GPU*>& candidates, const EnvObservation* env) {
    if (candidates.empty()) return nullptr;

    // Is a GPU asleep? Only knowable from the env observation (batched engine).
    auto is_asleep = [&](const GPU* g) -> bool {
        if (!env) return false;
        const GPUObservation* o = env->get(g->id);
        return o && o->power_state == "sleep";
    };

    bool any_awake = false;
    for (const GPU* g : candidates) if (!is_asleep(g)) { any_awake = true; break; }

    GPU* best = nullptr;
    double best_fill = 0.0;
    double best_busy = 0.0;
    for (GPU* g : candidates) {
        if (any_awake && is_asleep(g)) continue;  // skip sleepers while awake exist

        double fill = 0.0;
        if (env) {
            const GPUObservation* o = env->get(g->id);
            if (o) fill = o->batch_fill();
        }
        double busy = g->busy_until;

        if (!best ||
            fill < best_fill - 1e-9 ||
            (std::abs(fill - best_fill) <= 1e-9 && busy < best_busy)) {
            best = g;
            best_fill = fill;
            best_busy = busy;
        }
    }
    return best;
}
}  // namespace

double predict_fixed_model_latency(const Prompt& prompt, const GPU& gpu, const LLM& model,
                                   double current_time, const GPUObservation& state) {
    double ready_delay = 0.0;
    if (state.power_state == "sleep") ready_delay = gpu.wake_up_latency();
    if (state.power_state == "waking")
        ready_delay = std::max(0.0, state.wake_ready_at - current_time);
    return current_time - prompt.arrival_time + ready_delay + predict_service_time(
        gpu, model, state, compute_output_tokens(prompt, model), gpu.kv_cache_slots(model));
}

std::vector<AllocationDecision> valid_pairs(std::vector<GPU>& gpus,
                                            const std::vector<LLM>& llm_pool) {
    std::vector<AllocationDecision> pairs;
    for (GPU& g : gpus) {
        for (const LLM& m : llm_pool) {
            if (m.fits_on(g)) pairs.emplace_back(&g, m);
        }
    }
    return pairs;
}

// --- RandomAllocator ---
RandomAllocator::RandomAllocator(std::optional<uint64_t> seed) : rng_(make_rng(seed)) {}

std::optional<AllocationDecision> RandomAllocator::allocate(
    const Prompt&, std::vector<GPU>& gpus, const std::vector<LLM>& llm_pool,
    double, const EnvObservation*) {
    auto pairs = valid_pairs(gpus, llm_pool);
    if (pairs.empty()) return std::nullopt;
    return pairs[rand_index(rng_, pairs.size())];
}

// --- AlwaysSmall ---
AlwaysSmallAllocator::AlwaysSmallAllocator(std::optional<uint64_t> seed) : rng_(make_rng(seed)) {}

std::optional<AllocationDecision> AlwaysSmallAllocator::allocate(
    const Prompt&, std::vector<GPU>& gpus, const std::vector<LLM>& llm_pool,
    double, const EnvObservation* env) {
    const LLM* small = nullptr;
    for (const LLM& m : llm_pool) {
        if (m.size == Size::SMALL) { small = &m; break; }
    }
    if (!small) return std::nullopt;
    std::vector<GPU*> ok;
    for (GPU& g : gpus) if (small->fits_on(g)) ok.push_back(&g);
    GPU* gpu = pick_gpu(ok, env);
    if (!gpu) return std::nullopt;
    return AllocationDecision(gpu, *small);
}

// --- AlwaysLarge ---
AlwaysLargeAllocator::AlwaysLargeAllocator(std::optional<uint64_t> seed) : rng_(make_rng(seed)) {}

std::optional<AllocationDecision> AlwaysLargeAllocator::allocate(
    const Prompt&, std::vector<GPU>& gpus, const std::vector<LLM>& llm_pool,
    double, const EnvObservation* env) {
    const LLM* large = nullptr;
    for (const LLM& m : llm_pool) {
        if (m.size == Size::LARGE) { large = &m; break; }
    }
    if (!large) return std::nullopt;
    std::vector<GPU*> ok;
    for (GPU& g : gpus) if (large->fits_on(g)) ok.push_back(&g);
    GPU* gpu = pick_gpu(ok, env);
    if (!gpu) return std::nullopt;
    return AllocationDecision(gpu, *large);
}

// --- DifficultyAllocator ---
DifficultyAllocator::DifficultyAllocator(std::optional<uint64_t> seed) : rng_(make_rng(seed)) {}

std::optional<AllocationDecision> DifficultyAllocator::allocate(
    const Prompt& prompt, std::vector<GPU>& gpus, const std::vector<LLM>& llm_pool,
    double, const EnvObservation* env) {
    constexpr double t0 = 0.35, t1 = 0.70;
    Size target;
    if (prompt.difficulty < t0) target = Size::SMALL;
    else if (prompt.difficulty < t1) target = Size::MEDIUM;
    else target = Size::LARGE;

    const LLM* chosen = nullptr;
    for (const LLM& m : llm_pool) {
        if (m.size == target) { chosen = &m; break; }
    }
    if (!chosen) return std::nullopt;
    std::vector<GPU*> ok;
    for (GPU& g : gpus) if (chosen->fits_on(g)) ok.push_back(&g);
    GPU* gpu = pick_gpu(ok, env);
    if (!gpu) return std::nullopt;
    return AllocationDecision(gpu, *chosen);
}

// --- LeastLoadedAllocator ---
std::optional<AllocationDecision> LeastLoadedAllocator::allocate(
    const Prompt& prompt, std::vector<GPU>& gpus, const std::vector<LLM>& llm_pool,
    double, const EnvObservation* env) {
    if (use_batch_fill_ && env && llm_pool.size() == 1) {
        const LLM& model = llm_pool.front();
        std::vector<GPU*> compatible;
        for (GPU& gpu : gpus) if (model.fits_on(gpu)) compatible.push_back(&gpu);
        if (GPU* gpu = pick_gpu(compatible, env)) return AllocationDecision(gpu, model);
        return std::nullopt;
    }
    // Sort GPU pointers by earliest availability.
    std::vector<GPU*> sorted_gpus;
    for (GPU& g : gpus) sorted_gpus.push_back(&g);
    std::stable_sort(sorted_gpus.begin(), sorted_gpus.end(),
                     [](const GPU* a, const GPU* b) { return a->busy_until < b->busy_until; });

    for (GPU* gpu : sorted_gpus) {
        // Smallest capable LLM that fits with capability >= difficulty*0.8.
        std::vector<const LLM*> fitting;
        for (const LLM& m : llm_pool) {
            if (m.fits_on(*gpu) && m.capability >= prompt.difficulty * 0.8) {
                fitting.push_back(&m);
            }
        }
        std::stable_sort(fitting.begin(), fitting.end(),
                         [](const LLM* a, const LLM* b) {
                             return size_value(a->size) < size_value(b->size);
                         });
        if (!fitting.empty()) return AllocationDecision(gpu, *fitting[0]);
    }
    // Fallback: any valid pair on least-loaded GPU.
    for (GPU* gpu : sorted_gpus) {
        for (const LLM& m : llm_pool) {
            if (m.fits_on(*gpu)) return AllocationDecision(gpu, m);
        }
    }
    return std::nullopt;
}

// --- EnergyAwareAllocator ---
EnergyAwareAllocator::EnergyAwareAllocator(double quality_threshold)
    : quality_threshold_(quality_threshold) {}

std::optional<AllocationDecision> EnergyAwareAllocator::allocate(
    const Prompt& prompt, std::vector<GPU>& gpus, const std::vector<LLM>& llm_pool,
    double, const EnvObservation*) {
    std::optional<AllocationDecision> best;
    double best_energy = std::numeric_limits<double>::infinity();

    for (GPU& gpu : gpus) {
        for (const LLM& llm : llm_pool) {
            if (!llm.fits_on(gpu)) continue;
            double gap = prompt.difficulty - llm.capability;
            double quality_est = std::max(0.0, 1.0 - 1.5 * std::pow(std::max(0.0, gap), 0.8));
            if (quality_est < quality_threshold_) continue;

            int est_output = std::max(16, static_cast<int>(
                prompt.input_tokens * 0.6 * (0.5 + 0.5 * llm.capability) *
                (0.5 + 0.5 * prompt.difficulty)));
            double vram_bonus = decode_vram_factor(gpu.vram, llm.size);
            double proc_time = est_output / (llm.base_speed * vram_bonus);
            double power = llm.energy_per_token * llm.base_speed * gpu.power_multiplier();
            double energy = power * proc_time;
            if (energy < best_energy) {
                best_energy = energy;
                best = AllocationDecision(&gpu, llm);
            }
        }
    }
    return best;
}

// --- all_heuristic_allocators ---
std::vector<std::unique_ptr<Allocator>> all_heuristic_allocators(uint64_t seed) {
    std::vector<std::unique_ptr<Allocator>> v;
    v.push_back(std::make_unique<RandomAllocator>(seed));
    v.push_back(std::make_unique<AlwaysSmallAllocator>(seed));
    v.push_back(std::make_unique<ConsolidateSmallAllocator>());
    v.push_back(std::make_unique<AlwaysLargeAllocator>(seed));
    v.push_back(std::make_unique<DifficultyAllocator>(seed));
    v.push_back(std::make_unique<LeastLoadedAllocator>());
    v.push_back(std::make_unique<EnergyAwareAllocator>());
    return v;
}

std::optional<AllocationDecision> ConsolidateSmallAllocator::allocate(
    const Prompt&, std::vector<GPU>& gpus, const std::vector<LLM>& pool,
    double, const EnvObservation*) {
    if (pool.empty()) return std::nullopt;
    const auto model = std::min_element(pool.begin(), pool.end(), [](const LLM& left, const LLM& right) {
        return size_value(left.size) < size_value(right.size);
    });
    GPU* target = nullptr;
    for (auto& gpu : gpus) {
        if (!model->fits_on(gpu)) continue;
        if (!target || size_value(gpu.vram) < size_value(target->vram) ||
            (gpu.vram == target->vram && gpu.id < target->id)) target = &gpu;
    }
    if (!target) return std::nullopt;
    return AllocationDecision(target, *model);
}

ActiveGpuFirstAllocator::ActiveGpuFirstAllocator(double latency_target_s)
    : latency_target_s_(latency_target_s) {
    if (!std::isfinite(latency_target_s) || latency_target_s <= 0.0)
        throw std::invalid_argument("active_gpu_first needs a positive finite latency target");
}

std::optional<AllocationDecision> EarliestCompletionAllocator::allocate(
    const Prompt& prompt, std::vector<GPU>& gpus, const std::vector<LLM>& pool,
    double current_time, const EnvObservation* env) {
    if (!env || pool.size() != 1)
        throw std::invalid_argument("earliest_completion requires the batched engine and one fixed model");

    const LLM& model = pool.front();
    GPU* best = nullptr;
    double best_latency = std::numeric_limits<double>::infinity();
    for (GPU& gpu : gpus) {
        const GPUObservation* state = env->get(gpu.id);
        if (!state || !model.fits_on(gpu)) continue;
        const double latency = predict_fixed_model_latency(prompt, gpu, model, current_time, *state);
        if (!best || std::tie(latency, gpu.id) < std::tie(best_latency, best->id)) {
            best = &gpu;
            best_latency = latency;
        }
    }
    if (!best) return std::nullopt;
    return AllocationDecision(best, model);
}

std::optional<AllocationDecision> ActiveGpuFirstAllocator::allocate(
    const Prompt& prompt, std::vector<GPU>& gpus, const std::vector<LLM>& pool,
    double current_time, const EnvObservation* env) {
    if (!env || pool.size() != 1)
        throw std::invalid_argument("active_gpu_first requires the batched engine and one fixed model");

    const LLM& model = pool.front();
    GPU* best = nullptr;
    std::tuple<int, double, int> best_rank;
    for (GPU& gpu : gpus) {
        if (!model.fits_on(gpu)) continue;
        const GPUObservation* state = env->get(gpu.id);
        if (!state) continue;

        const int capacity = gpu.kv_cache_slots(model);
        if (capacity <= 0) continue;
        const double latency = predict_fixed_model_latency(prompt, gpu, model, current_time, *state);

        // Free slots on busy GPUs first, then idle, already waking, and asleep.
        // If no immediate admission meets the target, prefer earlier completion.
        int priority = 4;
        if (latency <= latency_target_s_ && state->active_count + state->waiting_count < capacity) {
            if (state->power_state == "sleep") priority = 3;
            else if (state->power_state == "waking") priority = 2;
            else if (state->active_count + state->waiting_count == 0) priority = 1;
            else priority = 0;
        }
        const auto rank = std::make_tuple(priority, latency, gpu.id);
        if (!best || rank < best_rank) {
            best = &gpu;
            best_rank = rank;
        }
    }
    if (!best) return std::nullopt;
    return AllocationDecision(best, model);
}

}  // namespace llm_alloc
