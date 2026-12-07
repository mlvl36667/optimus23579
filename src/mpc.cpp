#include "llm_alloc/mpc.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <limits>
#include <stdexcept>

namespace llm_alloc {

MpcAllocator::MpcAllocator(ArmFactory arms, MpcOptions options, uint64_t seed)
    : make_arms_(std::move(arms)), arms_(make_arms_()), opt_(std::move(options)), seed_(seed), rng_(seed) {
    if (arms_.empty()) throw std::invalid_argument("MpcAllocator needs at least one arm");
    if (!(opt_.period_s > 0.0) || !(opt_.horizon_s > 0.0) || opt_.tail_s < 0.0 || opt_.samples < 1)
        throw std::invalid_argument("MpcAllocator needs period_s > 0, horizon_s > 0, tail_s >= 0, samples >= 1");
    if (opt_.forecast != "schedule" && opt_.forecast != "persistence")
        throw std::invalid_argument("MpcAllocator forecast must be schedule or persistence");
    decisions_.assign(arms_.size(), 0);
}

std::vector<std::string> MpcAllocator::arm_names() const {
    std::vector<std::string> names;
    for (const auto& arm : arms_) names.push_back(arm->name());
    return names;
}

void MpcAllocator::reset_for_episode() {
    // Fresh arms (some keep state, e.g. a burst detector) and the same
    // sampling stream in every episode, so evaluations are reproducible.
    arms_ = make_arms_();
    rng_.seed(seed_);
    arrivals_.clear();
    current_ = -1;
    next_decision_ = 0.0;
}

double MpcAllocator::forecast_rate(const Prompt& now, double t, double at) const {
    if (opt_.forecast == "schedule") {
        const auto& schedule = workload().schedule;
        if (!schedule || now.cycle_time < 0.0)
            throw std::logic_error("MpcAllocator schedule forecast needs prompts from a rate schedule");
        return schedule->at(now.cycle_time + (at - t) + schedule->period()).rate;  // at() wraps; keep t >= 0
    }
    const double window = std::clamp(t, 1.0, 10.0);
    const auto recent = std::count_if(arrivals_.begin(), arrivals_.end(),
                                      [&](double a) { return a >= t - window; });
    return std::max(0.1, recent / window);
}

std::vector<Prompt> MpcAllocator::sample_arrivals(const Prompt& now, double t) {
    std::vector<Prompt> future{now};
    std::normal_distribution<double> difficulty(opt_.mean_difficulty, opt_.std_difficulty);
    std::normal_distribution<double> tokens(opt_.mean_input_tokens, opt_.mean_input_tokens * 0.3);
    std::uniform_real_distribution<double> unit(0.0, 1.0);
    // Non-homogeneous Poisson arrivals by thinning against a 1 s grid of rates.
    double clock = t;
    int id = -1;
    const double end = t + opt_.horizon_s;
    while (clock < end) {
        const double step_end = std::min(end, std::floor(clock) + 1.0);
        const double rate = forecast_rate(now, t, clock);
        double gap = std::exponential_distribution<double>(rate)(rng_);
        if (clock + gap >= step_end) {
            clock = step_end;  // memoryless: redraw in the next second
            continue;
        }
        clock += gap;
        Prompt p;
        p.id = id--;
        p.arrival_time = clock;
        p.difficulty = std::round(std::clamp(difficulty(rng_), 0.1, 1.0) * 10000.0) / 10000.0;
        p.input_tokens = std::max(16, static_cast<int>(tokens(rng_)));
        if (now.cycle_time >= 0.0) {
            if (const auto& schedule = workload().schedule) {
                p.cycle_time = std::fmod(now.cycle_time + (clock - t), schedule->period());
                p.phase = static_cast<int>(schedule->at(p.cycle_time).phase);
            }
        }
        future.push_back(p);
    }
    return future;
}

std::optional<AllocationDecision> MpcAllocator::allocate(
    const Prompt& prompt, std::vector<GPU>& gpus, const std::vector<LLM>& llm_pool,
    double current_time, const EnvObservation* env_state) {
    arrivals_.push_back(current_time);
    while (!arrivals_.empty() && arrivals_.front() < current_time - 10.0) arrivals_.pop_front();
    if (current_ < 0 || current_time >= next_decision_) {
        if (!env_state || !env_state->fork)
            throw std::logic_error("MpcAllocator needs the batched engine's simulation fork");
        const auto start = std::chrono::steady_clock::now();
        std::vector<double> cost(arms_.size(), 0.0);
        for (int s = 0; s < opt_.samples; ++s) {
            const auto future = sample_arrivals(prompt, current_time);
            for (size_t a = 0; a < arms_.size(); ++a) {
                // Each rollout gets fresh arms, so stateful rules start alike.
                auto fresh = make_arms_();
                cost[a] += env_state->fork->rollout(*fresh[a], future, opt_.horizon_s, opt_.tail_s);
            }
        }
        // Lowest cost; on a tie keep the current arm.
        int best = current_ >= 0 ? current_ : 0;
        for (size_t a = 0; a < arms_.size(); ++a)
            if (cost[a] < cost[static_cast<size_t>(best)] - 1e-9) best = static_cast<int>(a);
        if (current_ >= 0 && best != current_) ++switches_;
        current_ = best;
        ++decisions_[static_cast<size_t>(best)];
        next_decision_ = current_time + opt_.period_s;
        planning_s_ += std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
    }
    return arms_[static_cast<size_t>(current_)]->allocate(prompt, gpus, llm_pool, current_time, env_state);
}

}  // namespace llm_alloc
