#include "llm_alloc/mpc.hpp"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <limits>
#include <stdexcept>

namespace llm_alloc {

MpcAllocator::MpcAllocator(ArmFactory arms, MpcOptions options, uint64_t seed)
    : make_arms_(std::move(arms)), arms_(make_arms_()), opt_(std::move(options)), seed_(seed), rng_(seed) {
    if (arms_.empty()) throw std::invalid_argument("MpcAllocator needs at least one arm");
    if (!(opt_.period_s > 0.0) || !(opt_.horizon_s > 0.0) || opt_.tail_s < 0.0 || opt_.drain_s < 0.0 || opt_.samples < 1)
        throw std::invalid_argument("MpcAllocator needs period_s > 0, horizon_s > 0, tail_s >= 0, samples >= 1");
    if (opt_.forecast != "schedule" && opt_.forecast != "persistence" && opt_.forecast != "max")
        throw std::invalid_argument("MpcAllocator forecast must be schedule, persistence or max");
    if (!(opt_.level_spread >= 0.0 && opt_.level_spread < 1.0))
        throw std::invalid_argument("MpcAllocator level_spread must be in [0, 1)");
    if (opt_.risk != "mean" && opt_.risk != "max")
        throw std::invalid_argument("MpcAllocator risk must be mean or max");
    if (opt_.warm_levels.empty() ||
        std::any_of(opt_.warm_levels.begin(), opt_.warm_levels.end(), [](int k) { return k < 0; }))
        throw std::invalid_argument("MpcAllocator warm_levels must be a non-empty list of levels >= 0");
    decisions_.assign(arms_.size(), 0);
    warm_decisions_.assign(opt_.warm_levels.size(), 0);
}

namespace {
// An arm routed under a warm-reserve level, for a rollout.
struct WarmArm final : Allocator {
    Allocator& inner;
    int floor;
    WarmArm(Allocator& a, int k) : inner(a), floor(k) {}
    std::optional<AllocationDecision> allocate(const Prompt& p, std::vector<GPU>& g, const std::vector<LLM>& l,
                                               double t, const EnvObservation* e) override {
        return inner.allocate(p, g, l, t, e);
    }
    std::string name() const override { return inner.name(); }
    bool needs_queue_details() const override { return inner.needs_queue_details(); }
    int warm_floor() const override { return floor; }
};
}  // namespace

int MpcAllocator::warm_floor() const {
    if (current_ < 0) return 0;
    return opt_.warm_levels[static_cast<size_t>(current_) % opt_.warm_levels.size()];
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

double MpcAllocator::forecast_rate(const Prompt& now, double t, double at, double shift) const {
    auto scheduled = [&] {
        const auto& schedule = workload().schedule;
        if (!schedule || now.cycle_time < 0.0)
            throw std::logic_error("MpcAllocator schedule forecast needs prompts from a rate schedule");
        // at() wraps; keep the argument >= 0 (shifts are far below a period)
        return schedule->at(now.cycle_time + (at - t) - shift + 2.0 * schedule->period()).rate;
    };
    auto persistence = [&] {
        const double window = std::clamp(t, 1.0, 10.0);
        const auto recent = std::count_if(arrivals_.begin(), arrivals_.end(),
                                          [&](double a) { return a >= t - window; });
        return std::max(0.1, recent / window);
    };
    if (opt_.forecast == "schedule") return scheduled();
    if (opt_.forecast == "persistence") return persistence();
    return std::max(scheduled(), persistence());
}

double MpcAllocator::level_of_sample(int s) const {
    if (opt_.level_spread <= 0.0 || opt_.samples < 2) return 1.0;
    return 1.0 - opt_.level_spread + 2.0 * opt_.level_spread * s / (opt_.samples - 1);
}

std::vector<Prompt> MpcAllocator::sample_arrivals(const Prompt& now, double t, double level, double shift) {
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
        const double rate = level * forecast_rate(now, t, clock, shift);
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
        // Candidates: arm a under warm level l is a * L + l.
        const bool worst = opt_.risk == "max";
        const size_t L = opt_.warm_levels.size();
        std::vector<double> cost(arms_.size() * L, worst ? -std::numeric_limits<double>::infinity() : 0.0);
        const int total = opt_.samples + static_cast<int>(opt_.shifts_s.size());
        for (int s = 0; s < total; ++s) {
            const bool shifted = s >= opt_.samples;
            const auto future = sample_arrivals(prompt, current_time, shifted ? 1.0 : level_of_sample(s),
                                                shifted ? opt_.shifts_s[static_cast<size_t>(s - opt_.samples)] : 0.0);
            for (size_t a = 0; a < arms_.size(); ++a) {
                for (size_t l = 0; l < L; ++l) {
                    // Each rollout gets fresh arms, so stateful rules start alike.
                    auto fresh = make_arms_();
                    WarmArm arm(*fresh[a], opt_.warm_levels[l]);
                    const double c = env_state->fork->rollout(arm, future, opt_.horizon_s, opt_.tail_s, opt_.drain_s);
                    double& k = cost[a * L + l];
                    k = worst ? std::max(k, c) : k + c;
                }
            }
        }
        if (std::getenv("LLM_MPC_DEBUG")) {
            std::fprintf(stderr, "MPCDBG t=%.1f cycle=%.1f", current_time, prompt.cycle_time);
            for (size_t c = 0; c < cost.size(); ++c)
                std::fprintf(stderr, " %s/w%d=%.1f", arms_[c / L]->name().c_str(), opt_.warm_levels[c % L], cost[c]);
            std::fprintf(stderr, "\n");
        }
        // Lowest mean (or worst-case) cost; on a tie keep the current arm.
        int best = current_ >= 0 ? current_ : 0;
        for (size_t c = 0; c < cost.size(); ++c)
            if (cost[c] < cost[static_cast<size_t>(best)] - 1e-9) best = static_cast<int>(c);
        if (current_ >= 0 && best != current_) ++switches_;
        current_ = best;
        ++decisions_[static_cast<size_t>(best) / L];
        ++warm_decisions_[static_cast<size_t>(best) % L];
        next_decision_ = current_time + opt_.period_s;
        planning_s_ += std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
    }
    const size_t arm = static_cast<size_t>(current_) / opt_.warm_levels.size();
    return arms_[arm]->allocate(prompt, gpus, llm_pool, current_time, env_state);
}

}  // namespace llm_alloc
