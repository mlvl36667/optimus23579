// Heuristic allocators for the LLM-allocation problem.
#pragma once

#include <deque>

#include <cstdint>
#include <memory>
#include <optional>
#include <random>
#include <vector>

#include "llm_alloc/simulator.hpp"

namespace llm_alloc {

// Return all (GPU*, LLM) pairs where the model fits on the GPU.
std::vector<AllocationDecision> valid_pairs(std::vector<GPU>& gpus,
                                            const std::vector<LLM>& llm_pool);

// End-to-end latency on a GPU serving a single fixed model, assuming no future arrivals.
// Index of the GPU the Active-GPU-first rule picks for this prompt, and its
// predicted latency: free KV slots on busy GPUs first, then idle, already
// waking and asleep GPUs among those meeting the target; otherwise the
// earliest predicted completion. std::nullopt if no GPU can serve the model.
struct ActiveGpuFirstChoice { size_t index; double latency; };
std::optional<ActiveGpuFirstChoice> active_gpu_first_choice(
    const Prompt& prompt, const std::vector<GPU>& gpus, const LLM& model,
    double current_time, const EnvObservation& env, double latency_target_s);

// Earliest predicted completion for this model (same return convention).
std::optional<ActiveGpuFirstChoice> earliest_completion_choice(
    const Prompt& prompt, const std::vector<GPU>& gpus, const LLM& model,
    double current_time, const EnvObservation& env);

// Also accounts for draining a different model's batch before a switch.
double predict_fixed_model_latency(const Prompt& prompt, const GPU& gpu, const LLM& model,
                                   double current_time, const GPUObservation& state);

// --- RandomAllocator ---
class RandomAllocator : public Allocator {
public:
    explicit RandomAllocator(std::optional<uint64_t> seed = std::nullopt);
    std::optional<AllocationDecision> allocate(
        const Prompt&, std::vector<GPU>&, const std::vector<LLM>&, double,
        const EnvObservation*) override;
    std::string name() const override { return "random"; }
private:
    std::mt19937_64 rng_;
};

// --- AlwaysSmall ---
class AlwaysSmallAllocator : public Allocator {
public:
    explicit AlwaysSmallAllocator(std::optional<uint64_t> seed = std::nullopt);
    std::optional<AllocationDecision> allocate(
        const Prompt&, std::vector<GPU>&, const std::vector<LLM>&, double,
        const EnvObservation*) override;
    std::string name() const override { return "always_small"; }
private:
    std::mt19937_64 rng_;
};

// --- AlwaysLarge ---
class AlwaysLargeAllocator : public Allocator {
public:
    explicit AlwaysLargeAllocator(std::optional<uint64_t> seed = std::nullopt);
    std::optional<AllocationDecision> allocate(
        const Prompt&, std::vector<GPU>&, const std::vector<LLM>&, double,
        const EnvObservation*) override;
    std::string name() const override { return "always_large"; }
private:
    std::mt19937_64 rng_;
};

class ConsolidateSmallAllocator : public Allocator {
public:
    std::optional<AllocationDecision> allocate(
        const Prompt&, std::vector<GPU>&, const std::vector<LLM>&, double,
        const EnvObservation*) override;
    std::string name() const override { return "consolidate_small"; }
};

// Deadline-aware consolidation for a batched simulator with a single model.
class ActiveGpuFirstAllocator : public Allocator {
public:
    explicit ActiveGpuFirstAllocator(double latency_target_s);
    std::optional<AllocationDecision> allocate(
        const Prompt&, std::vector<GPU>&, const std::vector<LLM>&, double,
        const EnvObservation*) override;
    std::string name() const override { return "active_gpu_first"; }
    bool needs_queue_details() const override { return true; }
private:
    double latency_target_s_;
};

// Splits the fleet into `groups` equal parts (the j-th GPU of every memory
// tier joins part j mod groups) and sends every prompt to a part drawn by a
// hash of its id; the inner rule then sees only the GPUs of that part. With
// groups = K on a fleet scaled by K, every part receives the load of the
// unscaled fleet (a random thinning of the arrivals).
class SplitAllocator : public Allocator {
public:
    SplitAllocator(std::unique_ptr<Allocator> inner, int groups);
    std::optional<AllocationDecision> allocate(
        const Prompt&, std::vector<GPU>&, const std::vector<LLM>&, double,
        const EnvObservation*) override;
    std::string name() const override { return inner_->name() + "_split"; }
    bool needs_queue_details() const override { return inner_->needs_queue_details(); }
    void reset_for_episode() override { inner_->reset_for_episode(); }
private:
    std::unique_ptr<Allocator> inner_;
    int groups_;
};

class EarliestCompletionAllocator : public Allocator {
public:
    std::optional<AllocationDecision> allocate(
        const Prompt&, std::vector<GPU>&, const std::vector<LLM>&, double,
        const EnvObservation*) override;
    std::string name() const override { return "earliest_completion"; }
    bool needs_queue_details() const override { return true; }
};

// Joint model + GPU heuristic: a model rule (always the smallest, the middle
// or the largest model, or the smallest model meeting the quality floor) with a
// GPU rule (Active-GPU-first or earliest completion).
enum class ModelRule { smallest, middle, largest, adequate };
// Speed-aware least loaded for one model over the awake GPUs with a free
// KV slot: (load + 1) / full-batch throughput. Sleeping and waking GPUs are
// skipped (a wake takes longer than a burst); nullopt when none qualifies.
std::optional<ActiveGpuFirstChoice> spread_choice(
    const Prompt& prompt, const std::vector<GPU>& gpus, const LLM& model,
    double current_time, const EnvObservation& env);

// adaptive: a burst detector on the arrival stream. Waking a GPU takes
// seconds, so reacting to a long queue is too late; instead, when the arrival
// rate of the last 2 s exceeds twice that of the last 30 s (and 10/s), the
// rule spreads load over the whole fleet (spread_choice) for hold_s seconds,
// keeping GPUs awake through the next bursts; otherwise it consolidates with
// Active-GPU-first.
enum class GpuRule { active_first, earliest, adaptive };
struct BurstDetector {
    double short_s = 2.0, long_s = 30.0, ratio = 2.0, min_rate = 10.0, hold_s = 30.0;
    // Records an arrival at time t and returns true while load is spread.
    bool spreading(double t);
private:
    std::deque<double> arrivals_;
    double spread_until_ = -1.0, last_ = -1.0;
};

class ModelRuleAllocator : public Allocator {
public:
    ModelRuleAllocator(ModelRule model_rule, GpuRule gpu_rule,
                       double latency_target_s, double min_quality);
    std::optional<AllocationDecision> allocate(
        const Prompt&, std::vector<GPU>&, const std::vector<LLM>&, double,
        const EnvObservation*) override;
    std::string name() const override;
    bool needs_queue_details() const override { return true; }
private:
    ModelRule model_rule_;
    GpuRule gpu_rule_;
    double latency_target_s_;
    double min_quality_;
    BurstDetector burst_;
};

// --- DifficultyAllocator ---
class DifficultyAllocator : public Allocator {
public:
    explicit DifficultyAllocator(std::optional<uint64_t> seed = std::nullopt);
    std::optional<AllocationDecision> allocate(
        const Prompt&, std::vector<GPU>&, const std::vector<LLM>&, double,
        const EnvObservation*) override;
    std::string name() const override { return "difficulty"; }
private:
    std::mt19937_64 rng_;
};

// --- LeastLoadedAllocator ---
class LeastLoadedAllocator : public Allocator {
public:
    explicit LeastLoadedAllocator(bool use_batch_fill = false) : use_batch_fill_(use_batch_fill) {}
    std::optional<AllocationDecision> allocate(
        const Prompt&, std::vector<GPU>&, const std::vector<LLM>&, double,
        const EnvObservation*) override;
    std::string name() const override { return "least_loaded"; }
private:
    bool use_batch_fill_;
};

// --- SpeedAwareLeastLoadedAllocator ---
// Weighted least-connections: sends the request to the GPU with the fewest
// queued + running requests per unit of full-batch decode throughput. A
// sleeping GPU counts as empty, so it is woken when it is the least loaded.
class SpeedAwareLeastLoadedAllocator : public Allocator {
public:
    std::optional<AllocationDecision> allocate(
        const Prompt&, std::vector<GPU>&, const std::vector<LLM>&, double,
        const EnvObservation*) override;
    std::string name() const override { return "least_loaded_speed"; }
};

// --- EnergyAwareAllocator ---
class EnergyAwareAllocator : public Allocator {
public:
    explicit EnergyAwareAllocator(double quality_threshold = 0.7);
    std::optional<AllocationDecision> allocate(
        const Prompt&, std::vector<GPU>&, const std::vector<LLM>&, double,
        const EnvObservation*) override;
    std::string name() const override { return "energy_aware"; }
private:
    double quality_threshold_;
};

// Convenience: all heuristic allocators.
std::vector<std::unique_ptr<Allocator>> all_heuristic_allocators(uint64_t seed = 42);

}  // namespace llm_alloc
