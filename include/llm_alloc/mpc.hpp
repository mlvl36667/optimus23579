// Model predictive control over the meta-controller's heuristic arms.
#pragma once

#include <cstdint>
#include <deque>
#include <functional>
#include <memory>
#include <random>
#include <string>
#include <vector>

#include "llm_alloc/simulator.hpp"

namespace llm_alloc {

// Every period_s (at the next arrival) the controller copies the simulator
// state (EnvObservation::fork) and, for every arm, simulates the next
// horizon_s seconds of arrivals routed by that arm, plus tail_s seconds for
// the fleet to work off its queues. It then routes with the arm of the lowest
// mean cost until the next decision. The arrivals of a rollout are sampled
// from a forecast of the rate: the nominal rate schedule read at the
// requests' cycle time ("schedule", the forecast the meta-controller and the
// clairvoyant switch use) or the arrival rate of the last 10 s
// ("persistence"). Difficulty and input length follow the workload's
// distributions. All arms see the same sampled arrivals (common random
// numbers). Nothing is learned; it is a planning reference.
struct MpcOptions {
    double period_s = 2.0;
    double horizon_s = 20.0;
    double tail_s = 3.0;
    int samples = 2;
    std::string forecast = "schedule";  // schedule | persistence
    // Workload distributions of the sampled arrivals (PromptGenerator).
    double mean_difficulty = 0.5, std_difficulty = 0.2;
    double mean_input_tokens = 256.0;
};

class MpcAllocator : public Allocator {
public:
    using ArmFactory = std::function<std::vector<std::unique_ptr<Allocator>>()>;
    MpcAllocator(ArmFactory arms, MpcOptions options, uint64_t seed);

    std::optional<AllocationDecision> allocate(
        const Prompt&, std::vector<GPU>&, const std::vector<LLM>&, double,
        const EnvObservation*) override;
    std::string name() const override { return "mpc"; }
    bool needs_queue_details() const override { return true; }
    bool needs_fork() const override { return true; }
    void reset_for_episode() override;

    const MpcOptions& options() const { return opt_; }
    std::vector<std::string> arm_names() const;
    // Decisions per arm and arm changes since construction (all episodes).
    const std::vector<long>& arm_decisions() const { return decisions_; }
    long switches() const { return switches_; }
    double planning_seconds() const { return planning_s_; }

private:
    std::vector<Prompt> sample_arrivals(const Prompt& now, double t);
    double forecast_rate(const Prompt& now, double t, double at) const;

    ArmFactory make_arms_;
    std::vector<std::unique_ptr<Allocator>> arms_;
    MpcOptions opt_;
    uint64_t seed_;
    std::mt19937_64 rng_;
    std::deque<double> arrivals_;
    int current_ = -1;
    double next_decision_ = 0.0;
    std::vector<long> decisions_;
    long switches_ = 0;
    double planning_s_ = 0.0;
};

}  // namespace llm_alloc
