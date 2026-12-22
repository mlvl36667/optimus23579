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
// ("persistence"), or the larger of the two ("max"). Difficulty and input
// length follow the workload's distributions. All arms see the same sampled
// arrivals (common random numbers). Nothing is learned; it is a planning
// reference.
//
// Robustness to a wrong forecast level: with level_spread = s > 0 the samples
// scale the forecast rate by an even grid over [1 - s, 1 + s] (three samples:
// 1 - s, 1, 1 + s), and risk = "max" scores each arm by its worst sample
// instead of the mean, so an arm that collapses when more traffic comes than
// forecast is avoided.
//
// Robustness to a wrong forecast timing: every entry s of shifts_s adds one
// sample at level 1 whose schedule forecast is shifted by s seconds (s > 0:
// the load comes later, rate(t) = nominal(t - s)). The shifted samples count
// like the others in the mean or the worst case.
//
// Warm reserve: with warm_levels = {0, 2, 5} every arm is also tried with the
// engine keeping at least 2 or 5 GPUs out of sleep (Allocator::warm_floor),
// and the controller picks the cheapest (arm, level) pair. Without it the
// planner cannot wake GPUs ahead of a peak: from a consolidated fleet every
// arm wakes GPUs only once queues are long, too late for the wake latency.
struct MpcOptions {
    double period_s = 2.0;
    double horizon_s = 20.0;
    double tail_s = 3.0;
    // After the tail, keep simulating (no arrivals) until the queues are
    // empty, at most drain_s seconds, so a backlog's lateness is charged.
    double drain_s = 0.0;
    int samples = 2;
    std::string forecast = "schedule";  // schedule | persistence | max
    double level_spread = 0.0;           // in [0, 1)
    std::string risk = "mean";           // mean | max over the samples
    std::vector<int> warm_levels{0};     // warm-reserve levels tried with every arm
    std::vector<double> shifts_s;        // extra samples with a time-shifted schedule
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
    int warm_floor() const override;
    void reset_for_episode() override;

    const MpcOptions& options() const { return opt_; }
    std::vector<std::string> arm_names() const;
    // Decisions per arm and arm changes since construction (all episodes).
    const std::vector<long>& arm_decisions() const { return decisions_; }
    long switches() const { return switches_; }
    // Decisions per warm level (same order as options().warm_levels).
    const std::vector<long>& warm_decisions() const { return warm_decisions_; }
    double planning_seconds() const { return planning_s_; }

private:
    std::vector<Prompt> sample_arrivals(const Prompt& now, double t, double level, double shift);
    double forecast_rate(const Prompt& now, double t, double at, double shift = 0.0) const;
    double level_of_sample(int s) const;

    ArmFactory make_arms_;
    std::vector<std::unique_ptr<Allocator>> arms_;
    MpcOptions opt_;
    uint64_t seed_;
    std::mt19937_64 rng_;
    std::deque<double> arrivals_;
    int current_ = -1;
    double next_decision_ = 0.0;
    std::vector<long> decisions_;
    std::vector<long> warm_decisions_;
    long switches_ = 0;
    double planning_s_ = 0.0;
};

}  // namespace llm_alloc
