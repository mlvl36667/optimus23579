#include "llm_alloc/learning.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <iterator>
#include <limits>
#include <set>
#include <sstream>
#include <stdexcept>

#include "llm_alloc/allocators.hpp"
#include "llm_alloc/domain.hpp"
#include "llm_alloc/metrics.hpp"

namespace llm_alloc {

// ======================================================================
// Shared helpers
// ======================================================================
int discretise(double value, double lo, double hi, int n_bins) {
    double ratio = (value - lo) / std::max(hi - lo, 1e-9);
    int idx = static_cast<int>(ratio * n_bins);
    return std::max(0, std::min(n_bins - 1, idx));
}

double system_load(const std::vector<GPU>& gpus, double current_time) {
    if (gpus.empty()) return 0.0;
    int busy = 0;
    for (const GPU& g : gpus) if (g.busy_until > current_time) busy++;
    return static_cast<double>(busy) / gpus.size();
}

double max_queue_wait(const std::vector<GPU>& gpus, double current_time) {
    double m = 0.0;
    for (const GPU& g : gpus) {
        m = std::max(m, g.busy_until - current_time);
    }
    return m;
}

int queue_depth(const std::vector<GPU>& gpus, double current_time) {
    int d = 0;
    for (const GPU& g : gpus) if (g.busy_until > current_time) d++;
    return d;
}

std::vector<double> per_tier_state(const std::vector<GPU>& gpus, double current_time) {
    std::vector<double> feats;
    for (Size tier : {Size::SMALL, Size::MEDIUM, Size::LARGE}) {
        std::vector<const GPU*> tier_gpus;
        for (const GPU& g : gpus) if (g.vram == tier) tier_gpus.push_back(&g);
        if (tier_gpus.empty()) {
            feats.push_back(0.0);
            feats.push_back(0.0);
            continue;
        }
        int busy = 0;
        double soonest = 1e18;
        for (const GPU* g : tier_gpus) {
            if (g->busy_until > current_time) busy++;
            soonest = std::min(soonest, std::max(0.0, g->busy_until - current_time));
        }
        double busy_frac = static_cast<double>(busy) / tier_gpus.size();
        feats.push_back(busy_frac);
        feats.push_back(std::min(soonest / 30.0, 1.0));
    }
    return feats;
}

// Dynamic load/queue features for the event-driven batched engine. Its GPU
// objects do not use busy_until; the live queue state is in EnvObservation.
// Layout: fleet occupied fraction, largest normalized per-GPU queue, fraction
// of GPUs with a queue, then (per tier) occupied fraction and mean queue.
std::vector<double> env_load_features(const EnvObservation* env_state) {
    if (env_state == nullptr || env_state->gpus.empty()) {
        return std::vector<double>(9, 0.0);
    }

    const double n_gpus = static_cast<double>(env_state->gpus.size());
    int occupied = 0;
    int queued_gpus = 0;
    int max_waiting = 0;
    std::vector<double> features;
    features.reserve(9);

    for (const auto& entry : env_state->gpus) {
        const GPUObservation& obs = entry.second;
        if (obs.active_count > 0 || obs.waiting_count > 0) ++occupied;
        if (obs.waiting_count > 0) ++queued_gpus;
        max_waiting = std::max(max_waiting, obs.waiting_count);
    }
    features.push_back(occupied / n_gpus);
    features.push_back(std::min(max_waiting / 8.0, 1.0));
    features.push_back(queued_gpus / n_gpus);

    for (Size tier : {Size::SMALL, Size::MEDIUM, Size::LARGE}) {
        int tier_count = 0;
        int tier_occupied = 0;
        double tier_queue = 0.0;
        for (const auto& entry : env_state->gpus) {
            const GPUObservation& obs = entry.second;
            if (obs.vram != tier) continue;
            ++tier_count;
            if (obs.active_count > 0 || obs.waiting_count > 0) ++tier_occupied;
            tier_queue += std::min(obs.waiting_count / 8.0, 1.0);
        }
        features.push_back(tier_count == 0 ? 0.0 :
            static_cast<double>(tier_occupied) / tier_count);
        features.push_back(tier_count == 0 ? 0.0 : tier_queue / tier_count);
    }
    return features;
}

std::vector<double> env_power_features(const EnvObservation* env_state) {
    if (env_state == nullptr || env_state->gpus.empty()) {
        return {0.0, 0.0, 0.0, 0.0};
    }
    size_t n = env_state->gpus.size();
    double sleep_c = 0, active_c = 0, fill = 0, wait = 0;
    for (const auto& kv : env_state->gpus) {
        const GPUObservation& o = kv.second;
        if (o.power_state == "sleep") sleep_c += 1;
        if (o.power_state == "active") active_c += 1;
        fill += o.batch_fill();
        wait += std::min(o.waiting_count / 8.0, 1.0);
    }
    return {sleep_c / n, active_c / n, fill / n, wait / n};
}

std::vector<double> env_tier_batch_features(const EnvObservation* env_state) {
    if (env_state == nullptr || env_state->gpus.empty()) {
        return {0.0, 0.0, 0.0};
    }
    std::vector<double> feats;
    for (Size tier : {Size::SMALL, Size::MEDIUM, Size::LARGE}) {
        std::vector<const GPUObservation*> tier_obs;
        for (const auto& kv : env_state->gpus) {
            if (kv.second.vram == tier) tier_obs.push_back(&kv.second);
        }
        if (tier_obs.empty()) {
            feats.push_back(0.0);
        } else {
            double sum = 0.0;
            for (const GPUObservation* o : tier_obs) sum += o->batch_fill();
            feats.push_back(sum / tier_obs.size());
        }
    }
    return feats;
}

// ======================================================================
// Action space
// ======================================================================
const std::vector<std::string> kGpuStrategies = {
    "least_loaded", "match_vram", "wake_sleeping",
    "gpu_small", "gpu_medium", "gpu_large",
};

namespace {
std::optional<Size> tier_strategy_to_size(const std::string& s) {
    if (s == "gpu_small") return Size::SMALL;
    if (s == "gpu_medium") return Size::MEDIUM;
    if (s == "gpu_large") return Size::LARGE;
    return std::nullopt;
}

std::mt19937_64 make_rng(std::optional<uint64_t> seed) {
    if (seed.has_value()) return std::mt19937_64(*seed);
    std::random_device rd;
    return std::mt19937_64((static_cast<uint64_t>(rd()) << 32) ^ rd());
}
}  // namespace

GPU* pick_gpu(std::vector<GPU>& gpus, const LLM& llm, const std::string& strategy,
              const EnvObservation* env_state) {
    std::vector<GPU*> ok;
    for (GPU& g : gpus) if (llm.fits_on(g)) ok.push_back(&g);
    if (ok.empty()) return nullptr;

    auto least_loaded = [&]() -> GPU* {
        if (env_state != nullptr && !env_state->gpus.empty()) {
            auto is_sleeping = [&](const GPU* gpu) {
                const GPUObservation* obs = env_state->get(gpu->id);
                return obs != nullptr && obs->power_state == "sleep";
            };
            const bool any_awake = std::any_of(ok.begin(), ok.end(),
                [&](const GPU* gpu) { return !is_sleeping(gpu); });
            GPU* best = nullptr;
            double best_fill = 0.0;
            for (GPU* gpu : ok) {
                if (any_awake && is_sleeping(gpu)) continue;
                const GPUObservation* obs = env_state->get(gpu->id);
                const double fill = obs == nullptr ? 0.0 : obs->batch_fill();
                if (best == nullptr || fill < best_fill - 1e-9 ||
                    (std::abs(fill - best_fill) <= 1e-9 &&
                     (gpu->busy_until < best->busy_until ||
                      (gpu->busy_until == best->busy_until && gpu->id < best->id)))) {
                    best = gpu;
                    best_fill = fill;
                }
            }
            if (best != nullptr) return best;
        }
        return *std::min_element(ok.begin(), ok.end(),
            [](const GPU* a, const GPU* b) { return a->busy_until < b->busy_until; });
    };

    if (strategy == "least_loaded") {
        return least_loaded();
    } else if (strategy == "match_vram") {
        std::vector<GPU*> exact;
        for (GPU* g : ok) if (g->vram == llm.size) exact.push_back(g);
        std::vector<GPU*>& pool = exact.empty() ? ok : exact;
        return *std::min_element(pool.begin(), pool.end(),
            [](const GPU* a, const GPU* b) { return a->busy_until < b->busy_until; });
    } else if (strategy == "wake_sleeping") {
        if (env_state != nullptr && !env_state->gpus.empty()) {
            std::vector<GPU*> sleeping;
            for (GPU* g : ok) {
                const GPUObservation* obs = env_state->get(g->id);
                if (obs != nullptr && obs->power_state == "sleep") sleeping.push_back(g);
            }
            if (!sleeping.empty()) {
                return *std::max_element(sleeping.begin(), sleeping.end(),
                    [](const GPU* a, const GPU* b) {
                        return size_value(a->vram) < size_value(b->vram);
                    });
            }
        }
        return least_loaded();
    } else if (auto target = tier_strategy_to_size(strategy)) {
        std::vector<GPU*> tier_gpus;
        for (GPU* g : ok) if (g->vram == *target) tier_gpus.push_back(g);
        if (!tier_gpus.empty()) {
            return *std::min_element(tier_gpus.begin(), tier_gpus.end(),
                [](const GPU* a, const GPU* b) { return a->busy_until < b->busy_until; });
        }
        return least_loaded();
    } else {  // "largest"
        return *std::max_element(ok.begin(), ok.end(),
            [](const GPU* a, const GPU* b) {
                if (size_value(a->vram) != size_value(b->vram))
                    return size_value(a->vram) < size_value(b->vram);
                return a->busy_until > b->busy_until;  // -busy_until
            });
    }
}

std::vector<Action> build_actions(const std::vector<LLM>& llm_pool) {
    std::set<int> size_set;
    for (const LLM& m : llm_pool) size_set.insert(size_value(m.size));
    std::vector<Action> actions;
    for (int sv : size_set) {
        Size s = static_cast<Size>(sv);
        for (const std::string& strat : kGpuStrategies) {
            actions.emplace_back(s, strat);
        }
    }
    return actions;
}

std::optional<AllocationDecision> action_to_decision(
    const Action& action, std::vector<GPU>& gpus, const std::vector<LLM>& llm_pool,
    const EnvObservation* env_state) {
    Size llm_size = action.first;
    const std::string& gpu_strat = action.second;
    const LLM* chosen = nullptr;
    for (const LLM& m : llm_pool) if (m.size == llm_size) { chosen = &m; break; }
    if (!chosen) return std::nullopt;
    GPU* gpu = pick_gpu(gpus, *chosen, gpu_strat, env_state);
    if (gpu == nullptr) return std::nullopt;
    return AllocationDecision(gpu, *chosen);
}

// ======================================================================
// 1. Epsilon-Greedy Contextual Bandit
// ======================================================================
EpsilonGreedyAllocator::EpsilonGreedyAllocator(double epsilon, double decay,
                                               int n_difficulty_bins,
                                               std::optional<uint64_t> seed)
    : epsilon_(epsilon), initial_epsilon_(epsilon), decay_(decay),
      n_bins_(n_difficulty_bins), rng_(make_rng(seed)) {}

void EpsilonGreedyAllocator::reset_for_episode() { epsilon_ = initial_epsilon_; }

void EpsilonGreedyAllocator::set_action_trace(std::ostream* output) {
    action_trace_ = output;
    action_trace_rows_ = 0;
    if (action_trace_)
        *action_trace_ << "row,prompt_id,arrival_time,difficulty,difficulty_bin,model_size,gpu_id,q_SMALL,q_MEDIUM,q_LARGE\n";
}

std::optional<AllocationDecision> EpsilonGreedyAllocator::allocate(
    const Prompt& prompt, std::vector<GPU>& gpus, const std::vector<LLM>& llm_pool,
    double, const EnvObservation*) {
    int d_bin = discretise(prompt.difficulty, 0.1, 1.0, n_bins_);
    std::set<int> size_set;
    for (const LLM& m : llm_pool) size_set.insert(size_value(m.size));
    std::vector<int> available_sizes(size_set.begin(), size_set.end());
    auto value = [&](int size) {
        auto found = q_.find({d_bin, size});
        return found == q_.end() ? 0.0 : found->second;
    };

    int chosen_size;
    std::uniform_real_distribution<double> uni(0.0, 1.0);
    if (!evaluation_mode && uni(rng_) < epsilon_) {
        std::uniform_int_distribution<size_t> pick(0, available_sizes.size() - 1);
        chosen_size = available_sizes[pick(rng_)];
    } else {
        chosen_size = available_sizes[0];
        double best = value(chosen_size);
        for (int sv : available_sizes) {
            double v = value(sv);
            if (v > best) { best = v; chosen_size = sv; }
        }
    }
    last_key_ = std::make_pair(d_bin, chosen_size);

    const LLM* chosen = nullptr;
    for (const LLM& m : llm_pool) if (size_value(m.size) == chosen_size) { chosen = &m; break; }
    if (!chosen) return std::nullopt;

    std::vector<GPU*> ok;
    for (GPU& g : gpus) if (chosen->fits_on(g)) ok.push_back(&g);
    if (ok.empty()) return std::nullopt;
    std::stable_sort(ok.begin(), ok.end(),
        [](const GPU* a, const GPU* b) { return a->busy_until < b->busy_until; });
    if (action_trace_ && evaluation_mode) {
        action_trace_->precision(17);
        *action_trace_ << action_trace_rows_++ << ',' << prompt.id << ',' << prompt.arrival_time << ','
                       << prompt.difficulty << ',' << d_bin << ',' << size_name(chosen->size) << ','
                       << ok[0]->id << ',' << value(size_value(Size::SMALL)) << ','
                       << value(size_value(Size::MEDIUM)) << ',' << value(size_value(Size::LARGE)) << '\n';
    }
    return AllocationDecision(ok[0], *chosen);
}

void EpsilonGreedyAllocator::update(double reward) {
    if (evaluation_mode) return;
    if (!last_key_.has_value()) return;
    auto key = *last_key_;
    counts_[key] += 1;
    int n = counts_[key];
    q_[key] += (reward - q_[key]) / n;
    epsilon_ *= decay_;
}

// ======================================================================
// 2. Tabular Q-Learning
// ======================================================================
QLearningAllocator::QLearningAllocator(double alpha, double gamma, double epsilon,
                                       double epsilon_decay, double epsilon_min,
                                       int n_difficulty_bins, int n_load_bins,
                                       int n_batch_bins, double beta_d,
                                       std::optional<uint64_t> seed)
    : alpha_(alpha), gamma_(gamma), beta_d_(beta_d),
      epsilon_(epsilon), initial_epsilon_(epsilon),
      epsilon_decay_(epsilon_decay), epsilon_min_(epsilon_min),
      n_diff_bins_(n_difficulty_bins), n_load_bins_(n_load_bins),
      n_batch_bins_(n_batch_bins), rng_(make_rng(seed)) {}

void QLearningAllocator::reset_for_episode() {
    prev_state_.reset();
    prev_action_.reset();
    prev_reward_.reset();
    pending_decision_.reset();
}

namespace {
std::pair<int, int> tabular_batch_bins(const EnvObservation& observation,
                                     int load_bins, int batch_bins) {
    int occupied = 0;
    bool waiting = false;
    double peak_fill = 0.0;
    for (const auto& entry : observation.gpus) {
        const auto& gpu = entry.second;
        if (gpu.active_count > 0 || gpu.waiting_count > 0) ++occupied;
        waiting = waiting || gpu.waiting_count > 0;
        double fill = static_cast<double>(std::max(0, gpu.active_count)) / std::max(1, gpu.capacity);
        peak_fill = std::max(peak_fill, std::min(1.0, fill));
    }
    double load = static_cast<double>(occupied) / std::max<size_t>(1, observation.gpus.size());
    int load_bin = waiting ? std::max(0, load_bins - 1) :
        static_cast<int>(std::ceil(load * std::max(0, load_bins - 1)));
    int batch_bin = static_cast<int>(std::ceil(peak_fill * std::max(0, batch_bins - 1)));
    return {load_bin, batch_bin};
}
}

QLearningAllocator::State QLearningAllocator::get_state(
    const Prompt& prompt, const std::vector<GPU>& gpus, double current_time,
    const EnvObservation* env_state) const {
    int d_bin = discretise(prompt.difficulty, 0.1, 1.0, n_diff_bins_);
    int horizon_offset = 0;
    if (horizon_steps_ > 0) {
        if (!env_state || !env_state->remaining_arrivals || *env_state->remaining_arrivals == 0 ||
            *env_state->remaining_arrivals > static_cast<size_t>(horizon_steps_))
            throw std::invalid_argument("Finite-horizon state requires a valid remaining-arrival count");
        horizon_offset = static_cast<int>(*env_state->remaining_arrivals - 1) * n_load_bins_;
    }
    if (env_state != nullptr) {
        auto bins = tabular_batch_bins(*env_state, n_load_bins_, n_batch_bins_);
        return State{d_bin, bins.first + horizon_offset, bins.second};
    }
    double load = system_load(gpus, current_time);
    int l_bin = discretise(load, 0.0, 1.0, n_load_bins_);
    auto pf = env_power_features(env_state);
    int b_bin = discretise(pf[2], 0.0, 1.0, n_batch_bins_);
    return State{d_bin, l_bin, b_bin};
}

double QLearningAllocator::max_q(const State& state) const {
    if (!actions_) return 0.0;
    auto it = q_.find(state);
    if (it == q_.end() || it->second.empty()) return 0.0;
    double best = -1e300;
    bool found_estimate = false;
    for (const Action& a : *actions_) {
        auto ait = it->second.find(a);
        if (ait == it->second.end()) continue;
        best = std::max(best, ait->second);
        found_estimate = true;
    }
    // Rewards are negative, so treating every unseen action as Q=0 would
    // make unknown actions look better than measured ones and inflate the
    // bootstrap target. Epsilon-greedy exploration handles trying them.
    return found_estimate ? best : 0.0;
}

std::optional<AllocationDecision> QLearningAllocator::allocate(
    const Prompt& prompt, std::vector<GPU>& gpus, const std::vector<LLM>& llm_pool,
    double current_time, const EnvObservation* env_state) {
    if (!actions_) {
        auto actions = build_actions(llm_pool);
        if (model_only_actions_) {
            actions.erase(std::remove_if(actions.begin(), actions.end(),
                [](const Action& action) { return action.second != "least_loaded"; }),
                actions.end());
        }
        actions_ = std::move(actions);
    }
    if (action_trace_ && !action_trace_header_written_) {
        *action_trace_ << "row,prompt_id,arrival_time,difficulty,state_difficulty_bin,load_bin,batch_bin,"
                          "action_index,model_size,gpu_rule,gpu_id,selected_q,q_SMALL,q_MEDIUM,q_LARGE\n";
        action_trace_header_written_ = true;
    }

    State state = get_state(prompt, gpus, current_time, env_state);

    // Legacy static-engine TD bootstrap on observing s'.
    if (!evaluation_mode && prev_state_.has_value() && prev_reward_.has_value()) {
        const State& s = *prev_state_;
        const Action& a = *prev_action_;
        double r = *prev_reward_;
        apply_td(s, a, r, max_q(state), gamma_, false);
    }

    Action action;
    // Fixed policy imported from value_iteration.py, used only for evaluation.
    if (fixed_policy_mode_) {
        auto found = fixed_policy_.find(state);
        if (found != fixed_policy_.end()) {
            action = found->second;
        } else {
            ++fixed_policy_misses_;
            auto fallback = std::find_if(actions_->begin(), actions_->end(),
                [](const Action& candidate) {
                    return candidate.first == Size::SMALL && candidate.second == "least_loaded";
                });
            action = fallback == actions_->end() ? actions_->front() : *fallback;
        }
    } else {
        // epsilon-greedy selection
        std::uniform_real_distribution<double> uni(0.0, 1.0);
        if (!evaluation_mode && uni(rng_) < epsilon_) {
            std::uniform_int_distribution<size_t> pick(0, actions_->size() - 1);
            action = (*actions_)[pick(rng_)];
        } else {
            auto found = q_.find(state);
            action = (*actions_)[0];
            double best = -1e300;
            bool found_estimate = false;
            for (const Action& a : *actions_) {
                if (found == q_.end()) break;
                auto entry = found->second.find(a);
                if (entry == found->second.end()) continue;
                if (!found_estimate || entry->second > best) {
                    best = entry->second;
                    action = a;
                    found_estimate = true;
                }
            }
        }
    }

    if (!evaluation_mode) ++visits_[state][action];
    prev_state_ = state;
    prev_action_ = action;
    pending_decision_ = std::make_shared<DecisionSnapshot>();
    pending_decision_->q_state = state;
    pending_decision_->q_action = action;
    pending_decision_->is_dqn = false;

    auto placement = action_to_decision(action, gpus, llm_pool, env_state);
    if (action_trace_ && evaluation_mode) {
        size_t action_index = 0;
        auto action_position = std::find(actions_->begin(), actions_->end(), action);
        if (action_position != actions_->end()) action_index = static_cast<size_t>(action_position - actions_->begin());
        action_trace_->precision(17);
        *action_trace_ << action_trace_rows_++ << ',' << prompt.id << ',' << prompt.arrival_time << ','
                       << prompt.difficulty << ',' << std::get<0>(state) << ','
                       << std::get<1>(state) % n_load_bins_ << ',' << std::get<2>(state) << ','
                       << action_index << ',' << size_name(action.first) << ',' << action.second << ','
                       << (placement && placement->gpu ? placement->gpu->id : -1) << ','
                       << q_value(state, action) << ','
                       << q_value(state, Action{Size::SMALL, "least_loaded"}) << ','
                       << q_value(state, Action{Size::MEDIUM, "least_loaded"}) << ','
                       << q_value(state, Action{Size::LARGE, "least_loaded"}) << '\n';
    }
    return placement;
}

std::shared_ptr<DecisionSnapshot> QLearningAllocator::pop_last_decision() {
    auto d = pending_decision_;
    pending_decision_.reset();
    return d;
}

double QLearningAllocator::effective_gamma(std::optional<double> holding_time) const {
    if (beta_d_ <= 0.0 || !holding_time.has_value()) return gamma_;
    return std::exp(-beta_d_ * std::max(0.0, *holding_time));
}

std::shared_ptr<DecisionSnapshot> QLearningAllocator::arrival_state(
    const Prompt& prompt, const std::vector<GPU>& gpus, double time, const EnvObservation* observation) {
    auto snapshot = std::make_shared<DecisionSnapshot>();
    snapshot->q_state = get_state(prompt, gpus, time, observation);
    return snapshot;
}

void QLearningAllocator::observe_arrival_transition(
    const std::shared_ptr<DecisionSnapshot>& decision, double reward,
    const std::shared_ptr<DecisionSnapshot>& successor, bool done, double elapsed) {
    if (evaluation_mode || !decision) return;
    if (!done && !successor) throw std::invalid_argument("Nonterminal Q transition requires a successor state");
    const int next_index = done ? -1 :
        ((std::get<0>(successor->q_state) * n_load_bins_ * std::max(1, horizon_steps_) +
          std::get<1>(successor->q_state)) * n_batch_bins_ + std::get<2>(successor->q_state));
    auto& transition = transitions_[std::make_tuple(decision->q_state, decision->q_action, next_index)];
    ++transition.count;
    transition.reward_sum += reward;
    decision->q_transition_next_index = next_index;
    if (horizon_steps_ > 0) {
        int remaining_after = std::get<1>(decision->q_state) / n_load_bins_;
        if ((done && remaining_after != 0) ||
            (!done && std::get<1>(successor->q_state) / n_load_bins_ != remaining_after - 1))
            throw std::logic_error("Finite-horizon transition must advance exactly one arrival, then drain");
    }
    apply_td(decision->q_state, decision->q_action, reward,
             done ? 0.0 : max_q(successor->q_state), effective_gamma(elapsed), done);
    epsilon_ = std::max(epsilon_min_, epsilon_ * epsilon_decay_);
}

void QLearningAllocator::observe_transition_components(
    const std::shared_ptr<DecisionSnapshot>& decision, double energy,
    double quality_sum, size_t quality_count) {
    if (evaluation_mode || !decision || decision->q_transition_next_index == -2) return;
    auto found = transitions_.find(std::make_tuple(
        decision->q_state, decision->q_action, decision->q_transition_next_index));
    if (found == transitions_.end()) throw std::logic_error("Transition component has no matching transition sample");
    found->second.energy_sum += energy;
    found->second.quality_sum += quality_sum;
    found->second.quality_count += quality_count;
}

void QLearningAllocator::observe_transition(
    const std::shared_ptr<DecisionSnapshot>& decision, double reward,
    const EnvObservation* next_state, bool done, std::optional<double> holding_time) {
    if (evaluation_mode || !decision) return;
    if (horizon_steps_ > 0) throw std::logic_error("Finite-horizon Q-learning requires arrival transitions");
    const State& s = decision->q_state;
    const Action& a = decision->q_action;
    epsilon_ = std::max(epsilon_min_, epsilon_ * epsilon_decay_);

    double gamma_k = effective_gamma(holding_time);
    double bootstrap = 0.0;
    if (!done) {
        auto bins = next_state ? tabular_batch_bins(*next_state, n_load_bins_, n_batch_bins_) :
            std::make_pair(std::get<1>(s), std::get<2>(s));
        State s_next{std::get<0>(s), bins.first, bins.second};
        bootstrap = max_q(s_next);
    }
    apply_td(s, a, reward, bootstrap, gamma_k, done);
}

void QLearningAllocator::update(double reward) {
    if (evaluation_mode) return;
    prev_reward_ = reward;
    epsilon_ = std::max(epsilon_min_, epsilon_ * epsilon_decay_);
}

void QLearningAllocator::write_visits(std::ostream& output) const {
    output << "difficulty_bin,load_bin,batch_bin,model_size,gpu_rule,visits,updates,q_value";
    if (horizon_steps_ > 0) output << ",remaining_arrivals";
    output << '\n';
    if (!actions_) return;
    for (int difficulty = 0; difficulty < n_diff_bins_; ++difficulty) {
        for (int load = 0; load < n_load_bins_ * std::max(1, horizon_steps_); ++load) {
            for (int batch = 0; batch < n_batch_bins_; ++batch) {
                State state{difficulty, load, batch};
                for (const auto& action : *actions_) {
                    auto lookup = [&](const auto& table) -> double {
                        auto found = table.find(state);
                        if (found == table.end()) return 0.0;
                        auto entry = found->second.find(action);
                        return entry == found->second.end() ? 0.0 : static_cast<double>(entry->second);
                    };
                    output << difficulty << ',' << load % n_load_bins_ << ',' << batch << ','
                           << size_name(action.first) << ',' << action.second << ','
                           << lookup(visits_) << ',' << lookup(updates_) << ',' << lookup(q_);
                    if (horizon_steps_ > 0) output << ',' << load / n_load_bins_ + 1;
                    output << '\n';
                }
            }
        }
    }
}

void QLearningAllocator::write_transition_model(std::ostream& output) const {
    output.precision(17);
    output << "state_id,difficulty_bin,load_bin,batch_bin,model_size,gpu_rule,next_state_id,count,observations,probability,mean_reward,mean_energy,mean_quality_sum,mean_quality_count\n";
    if (!actions_) return;
    const int load_extent = n_load_bins_ * std::max(1, horizon_steps_);
    const int states = n_diff_bins_ * load_extent * n_batch_bins_;
    auto state_id = [&](const State& state) {
        return (std::get<0>(state) * load_extent + std::get<1>(state)) * n_batch_bins_ + std::get<2>(state);
    };
    for (int sid = 0; sid < states; ++sid) {
        const int batch = sid % n_batch_bins_;
        const int load_and_diff = sid / n_batch_bins_;
        const int load = load_and_diff % load_extent;
        const int difficulty = load_and_diff / load_extent;
        const State state{difficulty, load, batch};
        for (const Action& action : *actions_) {
            uint64_t total = 0;
            for (const auto& [key, value] : transitions_) {
                if (std::get<0>(key) == state && std::get<1>(key) == action) total += value.count;
            }
            for (int next = -1; next < states; ++next) {
                const auto found = transitions_.find(std::make_tuple(state, action, next));
                const uint64_t count = found == transitions_.end() ? 0 : found->second.count;
                const double mean_reward = count ? found->second.reward_sum / count : 0.0;
                const double mean_energy = count ? found->second.energy_sum / count : 0.0;
                const double mean_quality_sum = count ? found->second.quality_sum / count : 0.0;
                const double mean_quality_count = count ? static_cast<double>(found->second.quality_count) / count : 0.0;
                output << sid << ',' << difficulty << ',' << load % n_load_bins_ << ',' << batch << ','
                       << size_name(action.first) << ',' << action.second << ',' << next << ',' << count << ',' << total << ','
                       << (total ? static_cast<double>(count) / total : 0.0) << ',' << mean_reward << ','
                       << mean_energy << ',' << mean_quality_sum << ',' << mean_quality_count << '\n';
            }
        }
    }
}

void QLearningAllocator::load_fixed_policy(std::istream& input) {
    if (!model_only_actions_ || actions_ || !q_.empty() || !visits_.empty())
        throw std::logic_error("Load a fixed policy before allocation on a model-only Q allocator");
    std::string line;
    std::getline(input, line); // CSV header
    const int load_extent = n_load_bins_ * std::max(1, horizon_steps_);
    while (std::getline(input, line)) {
        std::vector<std::string> columns;
        std::stringstream row(line);
        std::string field;
        while (std::getline(row, field, ',')) columns.push_back(field);
        if (columns.size() < 10 || columns[9].empty()) continue;
        const int id = std::stoi(columns[0]);
        if (id < 0 || id >= state_space_size())
            throw std::invalid_argument("Policy CSV contains an out-of-range state id");
        Size size;
        if (columns[4] == "SMALL") size = Size::SMALL;
        else if (columns[4] == "MEDIUM") size = Size::MEDIUM;
        else if (columns[4] == "LARGE") size = Size::LARGE;
        else throw std::invalid_argument("Policy CSV has an unknown model size: " + columns[4]);
        if (columns[5] != "least_loaded" || columns[9] != columns[4] + "/" + columns[5])
            throw std::invalid_argument("Policy CSV contains an unsupported or inconsistent GPU rule");
        const int batch = id % n_batch_bins_;
        const int load_and_diff = id / n_batch_bins_;
        const int load = load_and_diff % load_extent;
        const int difficulty = load_and_diff / load_extent;
        fixed_policy_[State{difficulty, load, batch}] = Action{size, columns[5]};
    }
    if (input.bad() || fixed_policy_.empty())
        throw std::invalid_argument("Policy CSV could not be read or contains no selected actions");
    fixed_policy_mode_ = true;
}

double QLearningAllocator::q_value(const State& state, const Action& action) const {
    auto found = q_.find(state);
    if (found == q_.end()) return 0.0;
    auto entry = found->second.find(action);
    return entry == found->second.end() ? 0.0 : entry->second;
}

void QLearningAllocator::set_finite_horizon(int steps) {
    if (steps <= 0 || steps > 1000000)
        throw std::invalid_argument("Finite horizon must be between 1 and 1000000 arrivals");
    if (!q_.empty() || !visits_.empty())
        throw std::logic_error("Set the horizon before training, using a fresh Q table");
    horizon_steps_ = steps;
}

void QLearningAllocator::use_model_only_actions() {
    if (actions_ || !q_.empty() || !visits_.empty())
        throw std::logic_error("Configure model-only actions before training, using a fresh Q table");
    model_only_actions_ = true;
}

void QLearningAllocator::set_action_trace(std::ostream* output) {
    action_trace_ = output;
    action_trace_rows_ = 0;
    action_trace_header_written_ = false;
}

void QLearningAllocator::set_td_trace(std::ostream* output) {
    td_trace_ = output;
    if (td_trace_) {
        *td_trace_ << "update,difficulty_bin,load_bin,batch_bin,model_size,gpu_rule,reward,bootstrap,discount,target,td_error,q_before,q_after,alpha,epsilon,terminal";
        if (horizon_steps_ > 0) *td_trace_ << ",remaining_arrivals";
        *td_trace_ << '\n';
    }
}

void QLearningAllocator::Moments::add(double value) {
    if (count == 0) minimum = maximum = value;
    minimum = std::min(minimum, value);
    maximum = std::max(maximum, value);
    ++count;
    double delta = value - mean;
    mean += delta / count;
    squared_deviations += delta * (value - mean);
}

double QLearningAllocator::Moments::stddev() const {
    return count > 1 ? std::sqrt(std::max(0.0, squared_deviations / (count - 1))) : 0.0;
}

void QLearningAllocator::write_reward_stats(std::ostream& output) const {
    output.precision(17);
    output << "difficulty_bin,load_bin,batch_bin,model_size,gpu_rule,terminal,window_start,window_end,count,reward_mean,reward_stddev,reward_min,reward_max,target_mean,target_stddev,td_mean,td_stddev,abs_td_mean";
    if (horizon_steps_ > 0) output << ",remaining_arrivals";
    output << '\n';
    for (const auto& entry : reward_stats_) {
        const auto& state = std::get<0>(entry.first);
        const auto& action = std::get<1>(entry.first);
        auto window = std::get<3>(entry.first);
        const auto& stats = entry.second;
        output << std::get<0>(state) << ',' << std::get<1>(state) % n_load_bins_ << ',' << std::get<2>(state)
            << ',' << size_name(action.first) << ',' << action.second << ',' << std::get<2>(entry.first)
            << ',' << window * 5000 + 1 << ',' << std::min((window + 1) * 5000, td_update_count_)
            << ',' << stats.reward.count << ',' << stats.reward.mean << ',' << stats.reward.stddev()
            << ',' << stats.reward.minimum << ',' << stats.reward.maximum << ',' << stats.target.mean
            << ',' << stats.target.stddev() << ',' << stats.td_error.mean << ',' << stats.td_error.stddev()
            << ',' << stats.absolute_td_error.mean;
        if (horizon_steps_ > 0) output << ',' << std::get<1>(state) / n_load_bins_ + 1;
        output << '\n';
    }
}

void QLearningAllocator::apply_td(const State& state, const Action& action,
    double reward, double bootstrap, double discount, bool terminal) {
    double& value = q_[state][action];
    double before = value;
    double target = reward + (terminal ? 0.0 : discount * bootstrap);
    double error = target - before;
    auto& stats = reward_stats_[std::make_tuple(state, action, terminal, td_update_count_ / 5000)];
    stats.reward.add(reward);
    stats.target.add(target);
    stats.td_error.add(error);
    stats.absolute_td_error.add(std::abs(error));
    value += alpha_ * error;
    ++updates_[state][action];
    ++td_update_count_;
    if (td_trace_) {
        td_trace_->precision(17);
        *td_trace_ << td_update_count_ << ',' << std::get<0>(state) << ','
            << std::get<1>(state) % n_load_bins_ << ',' << std::get<2>(state) << ','
            << size_name(action.first) << ',' << action.second << ',' << reward << ','
            << bootstrap << ',' << discount << ',' << target << ',' << error << ','
            << before << ',' << value << ',' << alpha_ << ',' << epsilon_ << ',' << terminal;
        if (horizon_steps_ > 0) *td_trace_ << ',' << std::get<1>(state) / n_load_bins_ + 1;
        *td_trace_ << '\n';
    }
}

void QLearningAllocator::end_episode() {
    if (evaluation_mode) return;
    if (prev_state_.has_value() && prev_reward_.has_value()) {
        const State& s = *prev_state_;
        const Action& a = *prev_action_;
        double r = *prev_reward_;
        apply_td(s, a, r, 0.0, gamma_, true);
    }
    prev_state_.reset();
    prev_action_.reset();
    prev_reward_.reset();
    pending_decision_.reset();
}

// ======================================================================
// 3. DQN Allocator (LibTorch)
// ======================================================================
QNetworkImpl::QNetworkImpl(int state_dim, int n_actions, int hidden) {
    net = torch::nn::Sequential(
        torch::nn::Linear(state_dim, hidden),
        torch::nn::ReLU(),
        torch::nn::Linear(hidden, hidden),
        torch::nn::ReLU(),
        torch::nn::Linear(hidden, n_actions));
    register_module("net", net);
}

torch::Tensor QNetworkImpl::forward(torch::Tensor x) { return net->forward(x); }

DistDuelingNetImpl::DistDuelingNetImpl(int state_dim, int n_actions_, int hidden, bool dueling_, int atoms_)
    : n_actions(n_actions_), atoms(std::max(1, atoms_)), dueling(dueling_) {
    trunk = torch::nn::Sequential(
        torch::nn::Linear(state_dim, hidden), torch::nn::ReLU(),
        torch::nn::Linear(hidden, hidden), torch::nn::ReLU());
    register_module("trunk", trunk);
    advantage = register_module("advantage", torch::nn::Linear(hidden, n_actions * atoms));
    if (dueling) value = register_module("value", torch::nn::Linear(hidden, atoms));
}

torch::Tensor DistDuelingNetImpl::forward(torch::Tensor x) {
    auto h = trunk->forward(x);
    auto a = advantage->forward(h).view({-1, n_actions, atoms});
    if (!dueling) return a;
    auto v = value->forward(h).view({-1, 1, atoms});
    return v + a - a.mean(1, /*keepdim=*/true);
}

DQNAllocator::DQNAllocator(double epsilon, double epsilon_decay, double epsilon_min,
                           double gamma, double lr, int batch_size, int replay_size,
                           int target_update_freq, int hidden, double beta_d,
                           std::optional<uint64_t> seed, std::optional<FixedModelDqnRouting> routing)
    : epsilon_(epsilon), initial_epsilon_(epsilon), epsilon_decay_(epsilon_decay),
      epsilon_min_(epsilon_min), gamma_(gamma), beta_d_(beta_d), lr_(lr),
      batch_size_(batch_size), target_update_freq_(target_update_freq),
      hidden_(hidden), rng_(make_rng(seed)), routing_(std::move(routing)), replay_max_(replay_size) {
    if (routing_ && routing_->deadline_s &&
        (!std::isfinite(*routing_->deadline_s) || *routing_->deadline_s <= 0.0))
        throw std::invalid_argument("DQN routing deadline must be finite and positive");
    if (routing_)
        for (size_t i = 1; i < routing_->joint_models.size(); ++i)
            if (size_value(routing_->joint_models[i - 1].size) >= size_value(routing_->joint_models[i].size))
                throw std::invalid_argument("Joint DQN models must have distinct sizes in ascending order");
    if (seed.has_value()) torch::manual_seed(static_cast<int64_t>(*seed));
}

const LLM& DQNAllocator::action_model(int action_idx) const {
    const auto& models = routing_->joint_models;
    if (models.empty()) return routing_->model;
    const size_t grouped = models.size() * kGpuStrategies.size();
    const size_t index = static_cast<size_t>(action_idx);
    return index < grouped ? models[index / kGpuStrategies.size()] : models[index - grouped];
}

std::vector<std::optional<DQNAllocator::Route>> DQNAllocator::joint_candidate_routes(
    const Prompt& prompt, const std::vector<GPU>& gpus, double time, const EnvObservation& env) const {
    // Action layout follows build_actions (models by size, then GPU groups),
    // followed by one Active-GPU-first action per model when hybrid.
    const auto& models = routing_->joint_models;
    const size_t groups = kGpuStrategies.size();
    const bool hybrid = routing_->hybrid_active_first;
    std::vector<std::optional<Route>> routes(models.size() * (groups + (hybrid ? 1 : 0)));
    const bool slot_mask = routing_->deadline_s && routing_->require_free_slot;
    const double target = routing_->deadline_s.value_or(std::numeric_limits<double>::infinity());
    for (size_t m = 0; m < models.size(); ++m) {
        const LLM& model = models[m];
        const auto remember = [&](size_t action, Route route) {
            auto& best = routes[m * groups + action];
            if (!best || std::tie(route.latency, gpus[route.gpu_index].id) <
                             std::tie(best->latency, gpus[best->gpu_index].id))
                best = route;
        };
        std::optional<Route> fallback;
        for (size_t i = 0; i < gpus.size(); ++i) {
            const GPU& gpu = gpus[i];
            const GPUObservation* state = env.get(gpu.id);
            if (!state || !model.fits_on(gpu)) continue;
            Route route{i, predict_fixed_model_latency(prompt, gpu, model, time, *state)};
            if (!fallback || std::tie(route.latency, gpu.id) <
                                 std::tie(fallback->latency, gpus[fallback->gpu_index].id))
                fallback = route;
            // Immediately admissible: a free KV slot and no other model decoding.
            const bool other_model = state->loaded_llm_size && *state->loaded_llm_size != model.size &&
                                     state->active_count > 0;
            const bool full = other_model ||
                state->active_count + state->waiting_count >= gpu.kv_cache_slots(model);
            if (slot_mask && full) continue;
            remember(0, route);
            if (gpu.vram == model.size) remember(1, route);
            if (state->power_state == "sleep") remember(2, route);
            remember(3 + size_value(gpu.vram) - size_value(Size::SMALL), route);
        }
        if (slot_mask && !routes[m * groups] && fallback) routes[m * groups] = fallback;
        if (hybrid) {
            if (const auto choice = active_gpu_first_choice(prompt, gpus, model, time, env, target)) {
                const GPU& gpu = gpus[choice->index];
                const GPUObservation* state = env.get(gpu.id);
                const bool other_model = state->loaded_llm_size && *state->loaded_llm_size != model.size &&
                                         state->active_count > 0;
                const bool full = other_model ||
                    state->active_count + state->waiting_count >= gpu.kv_cache_slots(model);
                if (!(slot_mask && full)) routes[models.size() * groups + m] = Route{choice->index, choice->latency};
            }
        }
    }
    if (!routing_->deadline_s) return routes;
    // Deadline mask over all models: if nothing meets the target, only the
    // globally fastest placement remains.
    std::optional<size_t> fastest;
    for (size_t a = 0; a < routes.size(); ++a)
        if (routes[a] && (!fastest || routes[a]->latency < routes[*fastest]->latency)) fastest = a;
    if (!fastest) return routes;
    if (routes[*fastest]->latency > target) {
        for (size_t a = 0; a < routes.size(); ++a) if (a != *fastest) routes[a].reset();
    } else {
        for (auto& route : routes) if (route && route->latency > target) route.reset();
    }
    return routes;
}

std::vector<std::optional<DQNAllocator::Route>> DQNAllocator::candidate_routes(
    const Prompt& prompt, const std::vector<GPU>& gpus, double time, const EnvObservation& env) const {
    if (!routing_->joint_models.empty()) return joint_candidate_routes(prompt, gpus, time, env);
    const LLM& model = routing_->model;
    const bool hybrid = routing_->hybrid_active_first;
    std::vector<std::optional<Route>> routes(kGpuStrategies.size() + (hybrid ? 1 : 0));
    const auto remember = [&](size_t action, Route route) {
        auto& best = routes[action];
        if (!best || std::tie(route.latency, gpus[route.gpu_index].id) <
                         std::tie(best->latency, gpus[best->gpu_index].id))
            best = route;
    };
    // Fixed-model action indices follow kGpuStrategies, as in build_actions.
    const bool slot_mask = routing_->deadline_s && routing_->require_free_slot;
    std::optional<Route> fallback;
    for (size_t i = 0; i < gpus.size(); ++i) {
        const GPU& gpu = gpus[i];
        const GPUObservation* state = env.get(gpu.id);
        if (!state || !model.fits_on(gpu)) continue;
        Route route{i, predict_fixed_model_latency(prompt, gpu, model, time, *state)};
        if (!fallback || std::tie(route.latency, gpu.id) <
                             std::tie(fallback->latency, gpus[fallback->gpu_index].id))
            fallback = route;
        if (slot_mask && state->active_count + state->waiting_count >= gpu.kv_cache_slots(model)) continue;
        remember(0, route);  // earliest predicted finish over the whole fleet
        if (gpu.vram == model.size) remember(1, route);
        if (state->power_state == "sleep") remember(2, route);
        remember(3 + size_value(gpu.vram) - size_value(Size::SMALL), route);
    }
    if (hybrid) {
        const double target = routing_->deadline_s.value_or(std::numeric_limits<double>::infinity());
        if (const auto choice = active_gpu_first_choice(prompt, gpus, model, time, env, target)) {
            const GPU& gpu = gpus[choice->index];
            const GPUObservation* state = env.get(gpu.id);
            const bool full = state->active_count + state->waiting_count >= gpu.kv_cache_slots(model);
            if (!(slot_mask && full)) routes.back() = Route{choice->index, choice->latency};
        }
    }
    if (slot_mask && !routes[0] && fallback) {
        routes[0] = fallback;  // every GPU is full: queue where it finishes first
        return routes;
    }
    if (!routes[0] || !routing_->deadline_s) return routes;

    if (routes[0]->latency > *routing_->deadline_s) {
        // The globally fastest placement is the fallback when every route is late.
        std::fill(routes.begin() + 1, routes.end(), std::nullopt);
    } else {
        for (auto& route : routes)
            if (route && route->latency > *routing_->deadline_s) route.reset();
    }
    return routes;
}

torch::Tensor DQNAllocator::action_mask(const std::vector<std::optional<Route>>& routes) {
    std::vector<int64_t> allowed;
    allowed.reserve(routes.size());
    for (const auto& route : routes) allowed.push_back(route.has_value());
    return torch::tensor(allowed, torch::kInt64).to(torch::kBool);
}

void DQNAllocator::set_extensions(const DqnExtensions& extensions) {
    if (q_net_ || ext_net_) throw std::logic_error("Set DQN extensions before the first allocation");
    if (extensions.n_step < 1 || extensions.quantiles < 0 || extensions.quantiles == 1 ||
        extensions.cql_alpha < 0.0 || extensions.per_alpha < 0.0 || extensions.per_beta0 <= 0.0 ||
        extensions.per_beta0 > 1.0 || extensions.per_beta_steps <= 0)
        throw std::invalid_argument("Invalid DQN extension settings");
    ext_ = extensions;
}

std::vector<torch::Tensor> DQNAllocator::trainable_parameters() {
    return ext_net_ ? ext_net_->parameters() : q_net_->parameters();
}

void DQNAllocator::sync_target() {
    torch::NoGradGuard no_grad;
    auto src = trainable_parameters();
    auto dst = ext_net_ ? ext_target_->parameters() : target_net_->parameters();
    for (size_t i = 0; i < src.size(); ++i) dst[i].copy_(src[i]);
}

torch::Tensor DQNAllocator::q_values_of(const torch::Tensor& states, bool target) {
    if (ext_net_) return (target ? ext_target_ : ext_net_)->forward(states).mean(-1);
    return (target ? target_net_ : q_net_)->forward(states);
}

void DQNAllocator::init_networks(int n_actions) {
    if (ext_.dueling || ext_.quantiles > 0) {
        if (!model_load_path_.empty())
            throw std::logic_error("Loading saved weights is not supported with dueling/quantile networks");
        ext_net_ = DistDuelingNet(state_dim_, n_actions, hidden_, ext_.dueling, ext_.quantiles);
        ext_target_ = DistDuelingNet(state_dim_, n_actions, hidden_, ext_.dueling, ext_.quantiles);
        sync_target();
        optimizer_ = std::make_shared<torch::optim::Adam>(ext_net_->parameters(), torch::optim::AdamOptions(lr_));
        return;
    }
    q_net_ = QNetwork(state_dim_, n_actions, hidden_);
    target_net_ = QNetwork(state_dim_, n_actions, hidden_);
    // copy weights q -> target
    torch::NoGradGuard no_grad;
    auto src = q_net_->parameters();
    auto dst = target_net_->parameters();
    for (size_t i = 0; i < src.size(); ++i) dst[i].copy_(src[i]);
    optimizer_ = std::make_shared<torch::optim::Adam>(
        q_net_->parameters(), torch::optim::AdamOptions(lr_));
    if (!model_load_path_.empty()) {
        std::ifstream metadata(model_load_path_ + ".meta");
        if (!metadata) throw std::runtime_error("DQN model metadata is missing: " + model_load_path_ + ".meta");
        const std::string saved((std::istreambuf_iterator<char>(metadata)), std::istreambuf_iterator<char>());
        if (saved != model_manifest(model_engine_))
            throw std::runtime_error("DQN model architecture, action ordering, or engine does not match this run");
        torch::load(q_net_, model_load_path_);
        torch::NoGradGuard load_guard;
        auto loaded = q_net_->parameters();
        auto target = target_net_->parameters();
        for (size_t i = 0; i < loaded.size(); ++i) target[i].copy_(loaded[i]);
    }
}

namespace {
std::vector<std::string> dqn_feature_names(const std::string& engine) {
    if (engine == "batched") return {
        "difficulty", "input_tokens_norm", "fleet_occupied_fraction", "max_waiting_norm",
        "queued_gpu_fraction", "small_occupied_fraction", "small_queue_mean",
        "medium_occupied_fraction", "medium_queue_mean", "large_occupied_fraction",
        "large_queue_mean", "sleep_gpu_fraction", "active_gpu_fraction", "mean_batch_fill",
        "mean_queue_fill", "small_batch_fill", "medium_batch_fill", "large_batch_fill"};
    return {"difficulty", "input_tokens_norm", "system_load", "max_wait_norm", "queue_depth_norm",
        "small_busy_fraction", "small_wait_norm", "medium_busy_fraction", "medium_wait_norm",
        "large_busy_fraction", "large_wait_norm", "sleep_gpu_fraction", "active_gpu_fraction",
        "mean_batch_fill", "mean_queue_fill", "small_batch_fill", "medium_batch_fill", "large_batch_fill"};
}
}

std::string DQNAllocator::model_manifest(const std::string& engine) const {
    std::ostringstream manifest;
    manifest << "format=optimus_dqn_v1\nengine=" << engine << "\nstate_dim=" << state_dim_
             << "\nhidden=" << hidden_ << "\nactions=" << (actions_ ? actions_->size() : 0) << '\n';
    if (routing_) {
        manifest.precision(17);
        if (routing_->joint_models.empty())
            manifest << "routing=fixed_model_live\n" << "model=" << routing_->model.name << '\n';
        else
            manifest << "routing=joint_model_gpu\n";
        if (routing_->deadline_s) manifest << "deadline_s=" << *routing_->deadline_s << '\n';
    }
    if (actions_) {
        for (size_t i = 0; i < actions_->size(); ++i)
            manifest << "action." << i << '=' << size_name((*actions_)[i].first)
                     << '|' << (*actions_)[i].second << '\n';
    }
    const auto features = dqn_feature_names(engine);
    for (size_t i = 0; i < features.size(); ++i)
        manifest << "feature." << i << '=' << features[i] << '\n';
    return manifest.str();
}

void DQNAllocator::load_model(const std::string& path, const std::string& engine) {
    if (q_net_ || path.empty()) throw std::logic_error("Set a nonempty DQN model path before first allocation");
    model_load_path_ = path;
    model_engine_ = engine;
}

void DQNAllocator::save_model(const std::string& path, const std::string& engine) const {
    if (ext_net_) throw std::logic_error("Saving dueling/quantile DQN weights is not supported");
    if (!q_net_ || !actions_ || path.empty())
        throw std::logic_error("Cannot save DQN weights before network initialization");
    torch::save(q_net_, path);
    std::ofstream metadata(path + ".meta");
    if (!metadata) throw std::runtime_error("Cannot write DQN model metadata: " + path + ".meta");
    metadata << model_manifest(engine);
    metadata.close();
    if (!metadata) throw std::runtime_error("Failed to write DQN model metadata: " + path + ".meta");
}

std::string DQNAllocator::weights() const {
    if (ext_net_) throw std::logic_error("Checkpointing dueling/quantile DQN weights is not supported");
    if (!q_net_) throw std::logic_error("Cannot checkpoint DQN weights before network initialization");
    std::ostringstream buffer;
    torch::save(q_net_, buffer);
    return buffer.str();
}

void DQNAllocator::set_weights(const std::string& weights) {
    if (!q_net_) throw std::logic_error("Cannot restore DQN weights before network initialization");
    std::istringstream buffer(weights);
    torch::load(q_net_, buffer);
    sync_target();
}

// ---------------------------------------------------------------------------
// MetaSwitchAllocator
// ---------------------------------------------------------------------------
MetaSwitchAllocator::MetaSwitchAllocator(ArmFactory arms, MetaSwitchOptions options, uint64_t seed)
    : make_arms_(std::move(arms)), opt_(options), epsilon_(options.epsilon), rng_(seed),
      noise_rng_(seed ^ 0x9e3779b97f4a7c15ULL) {
    arms_ = make_arms_();
    if (arms_.empty()) throw std::invalid_argument("MetaSwitchAllocator needs at least one arm");
    if (opt_.default_arm < 0 || opt_.default_arm >= static_cast<int>(arms_.size()))
        throw std::invalid_argument("MetaSwitchAllocator: default arm out of range");
    for (const auto& arm : arms_) arm_names_.push_back(arm->name());
    q_.assign(static_cast<size_t>(kStates) * arms_.size(), 0.0);
    visits_.assign(q_.size(), 0);
    routed_per_arm_.assign(arms_.size(), 0);
}

int MetaSwitchAllocator::state_index(double rate_short, double rate_long, double awake_share) {
    static const double short_edges[] = {8.0, 18.0, 35.0, 70.0, 140.0};
    static const double long_edges[] = {18.0, 40.0, 80.0, 150.0};
    const auto bin = [](double value, const double* begin, const double* end) {
        return static_cast<int>(std::upper_bound(begin, end, value) - begin);
    };
    const int s = bin(rate_short, std::begin(short_edges), std::end(short_edges));
    const int l = bin(rate_long, std::begin(long_edges), std::end(long_edges));
    const int a = awake_share <= 1.0 / 3.0 + 1e-9 ? 0 : awake_share <= 2.0 / 3.0 + 1e-9 ? 1 : 2;
    return (s * kRateLongBins + l) * kAwakeBins + a;
}

int MetaSwitchAllocator::greedy_arm(int state) const {
    const size_t k = arms_.size();
    int best = -1;
    for (size_t a = 0; a < k; ++a) {
        const size_t i = static_cast<size_t>(state) * k + a;
        if (visits_[i] == 0) continue;
        if (best < 0 || q_[i] > q_[static_cast<size_t>(state) * k + best]) best = static_cast<int>(a);
    }
    return best < 0 ? opt_.default_arm : best;
}

std::vector<double> MetaSwitchAllocator::arm_usage() const {
    uint64_t total = 0;
    for (auto n : routed_per_arm_) total += n;
    std::vector<double> share(routed_per_arm_.size(), 0.0);
    for (size_t a = 0; a < share.size(); ++a)
        share[a] = total ? static_cast<double>(routed_per_arm_[a]) / total : 0.0;
    return share;
}

void MetaSwitchAllocator::reset_for_episode() {
    arms_ = make_arms_();  // heuristics with internal state start afresh
    arrivals_.clear();
    segments_.clear();
    pending_.reset();
    std::fill(routed_per_arm_.begin(), routed_per_arm_.end(), 0);
}

void MetaSwitchAllocator::close_segment(double time, int next_state, bool terminal) {
    if (segments_.empty() || segments_.back().closed) return;
    Segment& seg = segments_.back();
    seg.closed = true;
    seg.end = time;
    seg.next_state = next_state;
    seg.terminal = terminal;
    try_learn(static_cast<int>(segments_.size()) - 1);
}

void MetaSwitchAllocator::try_learn(int index) {
    if (evaluation_mode) return;
    Segment& seg = segments_[index];
    if (!seg.closed || seg.delivered < seg.routed) return;
    const size_t k = arms_.size();
    double bootstrap = 0.0;
    if (!seg.terminal && seg.next_state >= 0) {
        bool any = false;
        for (size_t a = 0; a < k; ++a) {
            const size_t i = static_cast<size_t>(seg.next_state) * k + a;
            if (visits_[i] == 0) continue;
            bootstrap = any ? std::max(bootstrap, q_[i]) : q_[i];
            any = true;
        }
    }
    const double discount = std::exp(-opt_.beta * std::max(0.0, seg.end - seg.start));
    const double target = seg.reward + discount * bootstrap;
    const size_t i = static_cast<size_t>(seg.state) * k + seg.arm;
    ++visits_[i];
    const double alpha = std::max(opt_.min_alpha, 1.0 / static_cast<double>(visits_[i]));
    q_[i] += alpha * (target - q_[i]);
    seg.routed = -1;  // learned; ignore any further deliveries
}

std::optional<AllocationDecision> MetaSwitchAllocator::allocate(
    const Prompt& prompt, std::vector<GPU>& gpus, const std::vector<LLM>& llm_pool,
    double current_time, const EnvObservation* env_state) {
    arrivals_.push_back(current_time);
    while (!arrivals_.empty() && arrivals_.front() < current_time - 20.0) arrivals_.pop_front();
    if (segments_.empty() || current_time >= segments_.back().start + opt_.period_s) {
        const auto recent = std::count_if(arrivals_.begin(), arrivals_.end(),
                                          [&](double t) { return t >= current_time - 2.0; });
        const double rate_short = recent / 2.0;
        double rate_long = arrivals_.size() / std::clamp(current_time, 2.0, 20.0);
        const auto& schedule = workload().schedule;
        if (opt_.forecast_s > 0.0 && schedule && prompt.cycle_time >= 0.0) {
            const double ahead = prompt.cycle_time + opt_.forecast_s + opt_.forecast_shift_s;
            rate_long = schedule->at(ahead + schedule->period()).rate;  // at() wraps; keep t >= 0
            if (opt_.forecast_noise > 0.0) {
                const double sigma = opt_.forecast_noise;
                rate_long *= std::exp(sigma * std::normal_distribution<double>(0.0, 1.0)(noise_rng_) -
                                      0.5 * sigma * sigma);
            }
        }
        double awake = 0.0;
        if (env_state && !env_state->gpus.empty()) {
            for (const auto& kv : env_state->gpus) awake += kv.second.power_state != "sleep";
            awake /= env_state->gpus.size();
        }
        const double scale = workload().fleet_scale;
        const int state = state_index(rate_short / scale, rate_long / scale, awake);
        close_segment(current_time, state, false);
        std::uniform_real_distribution<double> uni(0.0, 1.0);
        int arm;
        if (!evaluation_mode && uni(rng_) < epsilon_)
            arm = std::uniform_int_distribution<int>(0, static_cast<int>(arms_.size()) - 1)(rng_);
        else
            arm = greedy_arm(state);
        Segment seg;
        seg.state = state;
        seg.arm = arm;
        seg.start = current_time;
        segments_.push_back(seg);
    }
    Segment& seg = segments_.back();
    ++seg.routed;
    ++routed_per_arm_[seg.arm];
    pending_ = std::make_shared<DecisionSnapshot>();
    pending_->meta_segment = static_cast<int>(segments_.size()) - 1;
    return arms_[seg.arm]->allocate(prompt, gpus, llm_pool, current_time, env_state);
}

std::shared_ptr<DecisionSnapshot> MetaSwitchAllocator::pop_last_decision() {
    auto decision = std::move(pending_);
    pending_.reset();
    return decision;
}

void MetaSwitchAllocator::observe_arrival_transition(const std::shared_ptr<DecisionSnapshot>& decision,
                                                     double reward, const std::shared_ptr<DecisionSnapshot>&,
                                                     bool, double) {
    if (evaluation_mode || !decision || decision->meta_segment < 0) return;
    Segment& seg = segments_.at(static_cast<size_t>(decision->meta_segment));
    if (seg.routed < 0) return;
    seg.reward += reward;
    ++seg.delivered;
    try_learn(decision->meta_segment);
}

ScheduledSwitchAllocator::ScheduledSwitchAllocator(MetaSwitchAllocator::ArmFactory arms,
                                                   std::vector<int> phase_arm, double lead_s)
    : make_arms_(std::move(arms)), arms_(make_arms_()), phase_arm_(std::move(phase_arm)), lead_s_(lead_s) {
    for (int arm : phase_arm_)
        if (arm < 0 || arm >= static_cast<int>(arms_.size()))
            throw std::invalid_argument("ScheduledSwitchAllocator: arm out of range");
}

std::optional<AllocationDecision> ScheduledSwitchAllocator::allocate(
    const Prompt& prompt, std::vector<GPU>& gpus, const std::vector<LLM>& llm_pool,
    double current_time, const EnvObservation* env_state) {
    const auto& schedule = workload().schedule;
    if (!schedule || prompt.cycle_time < 0.0 || schedule->phases.size() != phase_arm_.size())
        throw std::logic_error("ScheduledSwitchAllocator needs prompts from its rate schedule");
    const size_t phase = schedule->at(prompt.cycle_time + lead_s_).phase;
    return arms_[phase_arm_[phase]]->allocate(prompt, gpus, llm_pool, current_time, env_state);
}

void MetaSwitchAllocator::end_episode() {
    if (!segments_.empty() && !segments_.back().closed)
        close_segment(segments_.back().start + opt_.period_s, -1, true);
    if (!evaluation_mode) epsilon_ = std::max(opt_.epsilon_min, epsilon_ * opt_.epsilon_decay);
}

void DQNAllocator::set_action_trace(std::ostream* output, const std::string& engine) {
    action_trace_ = output;
    model_engine_ = engine;
    action_trace_header_written_ = false;
}

void DQNAllocator::write_action_trace_header() {
    if (!action_trace_ || action_trace_header_written_ || !actions_) return;
    *action_trace_ << "row,prompt_id,arrival_time,action_index,model_size,gpu_rule,gpu_id,selected_q";
    for (const auto& feature : dqn_feature_names(model_engine_)) *action_trace_ << ",state_" << feature;
    for (const Action& action : *actions_)
        *action_trace_ << ",q_" << size_name(action.first) << '_' << action.second;
    *action_trace_ << '\n';
    action_trace_header_written_ = true;
}

torch::Tensor DQNAllocator::state_vector(const Prompt& prompt,
                                         const std::vector<GPU>& gpus,
                                         double current_time,
                                         const EnvObservation* env_state) const {
    int n_gpus = std::max<size_t>(1, gpus.size());
    std::vector<double> load_feats;
    if (env_state != nullptr) {
        load_feats = env_load_features(env_state);
    } else {
        const double max_wait = std::max(0.0, max_queue_wait(gpus, current_time));
        load_feats = {
            system_load(gpus, current_time),
            std::min(max_wait / 30.0, 1.0),
            static_cast<double>(queue_depth(gpus, current_time)) / n_gpus,
        };
        auto tiers = per_tier_state(gpus, current_time);
        for (double value : tiers) load_feats.push_back(value);
    }
    double input_tokens_norm = std::min(prompt.input_tokens / 1024.0, 1.0);
    auto power_feats = env_power_features(env_state);            // 4
    auto tier_batch_feats = env_tier_batch_features(env_state);  // 3

    std::vector<float> vec;
    vec.reserve(18);
    vec.push_back(static_cast<float>(prompt.difficulty));
    vec.push_back(static_cast<float>(input_tokens_norm));
    for (double v : load_feats) vec.push_back(static_cast<float>(v));
    for (double v : power_feats) vec.push_back(static_cast<float>(v));
    for (double v : tier_batch_feats) vec.push_back(static_cast<float>(v));
    if (gpu_features_) {
        // Four features per GPU in id order (the fleet is fixed per run).
        const double timeout = std::max(1e-9, physics().sleep_timeout);
        if (env_state == nullptr) {
            vec.resize(vec.size() + 4 * gpus.size(), 0.0f);
        } else {
            for (const auto& entry : env_state->gpus) {
                const GPUObservation& o = entry.second;
                const double load = o.capacity > 0
                    ? std::min(1.0, static_cast<double>(o.active_count + o.waiting_count) / o.capacity) : 0.0;
                double until_sleep = 1.0;  // busy or waking: the sleep clock is not running
                if (o.power_state == "sleep") until_sleep = 0.0;
                else if (o.power_state == "idle")
                    until_sleep = std::clamp((timeout - (current_time - o.idle_since)) / timeout, 0.0, 1.0);
                vec.push_back(static_cast<float>(load));
                vec.push_back(o.power_state == "sleep" ? 1.0f : 0.0f);
                vec.push_back(o.power_state == "waking" ? 1.0f : 0.0f);
                vec.push_back(static_cast<float>(until_sleep));
            }
        }
    }
    return torch::tensor(vec, torch::kFloat32);
}

void DQNAllocator::set_gpu_features(bool on) {
    if (q_net_ || ext_net_) throw std::logic_error("Set DQN GPU features before the first allocation");
    gpu_features_ = on;
}

void DQNAllocator::set_explore_agf(double p) {
    if (!(p >= 0.0 && p <= 1.0)) throw std::invalid_argument("explore_agf must be in [0, 1]");
    if (p > 0.0 && (!routing_ || !routing_->joint_models.empty()))
        throw std::invalid_argument("Active-GPU-first exploration needs fixed-model live routing");
    explore_agf_ = p;
}

int DQNAllocator::agf_action(const Prompt& prompt, const std::vector<GPU>& gpus, double time,
                             const EnvObservation& env, const std::vector<std::optional<Route>>& routes,
                             const std::vector<int>& allowed) const {
    const double target = routing_->deadline_s.value_or(std::numeric_limits<double>::infinity());
    const auto choice = active_gpu_first_choice(prompt, gpus, routing_->model, time, env, target);
    if (!choice) return -1;
    int matched = -1;
    for (int a : allowed) {
        if (routes[a]->gpu_index != choice->index) continue;
        if (matched < 0) matched = a;
        if (static_cast<size_t>(a) >= kGpuStrategies.size()) return a;  // the hybrid AGF action
    }
    return matched;
}

void DQNAllocator::reset_for_episode() {
    prev_state_vec_.reset();
    prev_action_idx_.reset();
    prev_reward_.reset();
    pending_decision_.reset();
    n_step_queue_.clear();
    epsilon_ = std::max(epsilon_min_, epsilon_);
}

std::optional<AllocationDecision> DQNAllocator::allocate(
    const Prompt& prompt, std::vector<GPU>& gpus, const std::vector<LLM>& llm_pool,
    double current_time, const EnvObservation* env_state) {
    std::vector<std::optional<Route>> routes;
    std::vector<int> allowed;
    if (routing_) {
        const auto same = [](const LLM& a, const LLM& b) {
            return a.name == b.name && a.size == b.size && a.base_speed == b.base_speed &&
                   a.capability == b.capability;
        };
        const auto& joint = routing_->joint_models;
        const bool pool_matches = joint.empty()
            ? llm_pool.size() == 1 && same(llm_pool.front(), routing_->model)
            : llm_pool.size() == joint.size() &&
              std::equal(joint.begin(), joint.end(), llm_pool.begin(), same);
        if (!env_state || !pool_matches)
            throw std::invalid_argument("Live DQN routing requires the batched engine and its configured model pool");
        routes = candidate_routes(prompt, gpus, current_time, *env_state);
        for (size_t i = 0; i < routes.size(); ++i)
            if (routes[i]) allowed.push_back(static_cast<int>(i));
        if (allowed.empty()) return std::nullopt;
    }
    if (!actions_) {
        actions_ = build_actions(llm_pool);
        if (routing_ && routing_->hybrid_active_first) {
            if (routing_->joint_models.empty()) actions_->emplace_back(routing_->model.size, "active_gpu_first");
            for (const LLM& model : routing_->joint_models) actions_->emplace_back(model.size, "active_gpu_first");
        }
        if (gpu_features_) state_dim_ = 18 + 4 * static_cast<int>(gpus.size());
        init_networks(static_cast<int>(actions_->size()));
    }
    write_action_trace_header();

    torch::Tensor state_vec = state_vector(prompt, gpus, current_time, env_state);

    // legacy static-engine transition store
    if (!evaluation_mode && prev_state_vec_.has_value() && prev_reward_.has_value()) {
        store_transition(*prev_state_vec_, *prev_action_idx_, *prev_reward_,
                         state_vec, false, gamma_);
        train_step();
    }

    if (teacher_ && !evaluation_mode) {
        if (!routing_) throw std::logic_error("DQN teacher mode requires live routing");
        // Offline data: the teacher acts; record which masked action (if
        // any) reproduces its placement, preferring the hybrid
        // Active-GPU-first action of that model.
        auto taught = teacher_->allocate(prompt, gpus, llm_pool, current_time, env_state);
        int matched = -1;
        if (taught && taught->gpu) {
            const size_t gpu_index = static_cast<size_t>(taught->gpu - gpus.data());
            const size_t grouped = kGpuStrategies.size() *
                std::max<size_t>(1, routing_->joint_models.size());
            for (int a : allowed) {
                if (routes[a]->gpu_index != gpu_index || action_model(a).size != taught->llm.size) continue;
                if (matched < 0) matched = a;
                if (static_cast<size_t>(a) >= grouped) { matched = a; break; }
            }
        }
        ++(matched >= 0 ? teacher_matched_ : teacher_unmatched_);
        pending_decision_ = std::make_shared<DecisionSnapshot>();
        pending_decision_->dqn_state = state_vec;
        pending_decision_->dqn_action_idx = matched;
        pending_decision_->dqn_decision_mask = action_mask(routes);
        pending_decision_->is_dqn = true;
        return taught;
    }

    int action_idx;
    torch::Tensor q_values;
    std::uniform_real_distribution<double> uni(0.0, 1.0);
    if (!evaluation_mode && uni(rng_) < epsilon_) {
        int guided = -1;
        if (explore_agf_ > 0.0 && uni(rng_) < explore_agf_)
            guided = agf_action(prompt, gpus, current_time, *env_state, routes, allowed);
        if (guided >= 0) {
            action_idx = guided;
        } else {
            const size_t count = routing_ ? allowed.size() : actions_->size();
            std::uniform_int_distribution<int> pick(0, static_cast<int>(count) - 1);
            const int index = pick(rng_);
            action_idx = routing_ ? allowed[index] : index;
        }
    } else {
        torch::NoGradGuard no_grad;
        q_values = q_values_of(state_vec.unsqueeze(0), false);
        auto eligible_values = routing_ ? q_values.masked_fill(
            action_mask(routes).logical_not(), -std::numeric_limits<float>::infinity()) : q_values;
        action_idx = static_cast<int>(eligible_values.argmax(1).item<int64_t>());
    }

    prev_state_vec_ = state_vec;
    prev_action_idx_ = action_idx;
    pending_decision_ = std::make_shared<DecisionSnapshot>();
    pending_decision_->dqn_state = state_vec;
    pending_decision_->dqn_action_idx = action_idx;
    if (routing_ && ext_.cql_alpha > 0.0) pending_decision_->dqn_decision_mask = action_mask(routes);
    pending_decision_->is_dqn = true;

    auto decision = routing_
        ? std::optional<AllocationDecision>(AllocationDecision(&gpus[routes[action_idx]->gpu_index],
                                                                action_model(action_idx)))
        : action_to_decision((*actions_)[action_idx], gpus, llm_pool, env_state);
    if (action_trace_) {
        if (!q_values.defined()) {
            torch::NoGradGuard no_grad;
            q_values = q_values_of(state_vec.unsqueeze(0), false);
        }
        torch::Tensor q_flat = q_values.squeeze(0).to(torch::kCPU).contiguous();
        torch::Tensor state_flat = state_vec.to(torch::kCPU).contiguous();
        auto q = q_flat.accessor<float, 1>();
        auto state = state_flat.accessor<float, 1>();
        const Action& selected = (*actions_)[action_idx];
        action_trace_->precision(17);
        *action_trace_ << action_trace_rows_++ << ',' << prompt.id << ',' << prompt.arrival_time << ','
                       << action_idx << ',' << size_name(selected.first) << ',' << selected.second << ','
                       << (decision && decision->gpu ? decision->gpu->id : -1) << ',' << q[action_idx];
        for (int i = 0; i < state_dim_; ++i) *action_trace_ << ',' << state[i];
        for (size_t i = 0; i < actions_->size(); ++i) *action_trace_ << ',' << q[i];
        *action_trace_ << '\n';
    }
    return decision;
}

std::shared_ptr<DecisionSnapshot> DQNAllocator::pop_last_decision() {
    auto d = pending_decision_;
    pending_decision_.reset();
    return d;
}

double DQNAllocator::effective_gamma(std::optional<double> holding_time) const {
    if (beta_d_ <= 0.0 || !holding_time.has_value()) return gamma_;
    return std::exp(-beta_d_ * std::max(0.0, *holding_time));
}

std::shared_ptr<DecisionSnapshot> DQNAllocator::arrival_state(
    const Prompt& prompt, const std::vector<GPU>& gpus, double time, const EnvObservation* observation) {
    auto snapshot = std::make_shared<DecisionSnapshot>();
    snapshot->dqn_state = state_vector(prompt, gpus, time, observation);
    if (routing_ && observation)
        snapshot->dqn_action_mask = action_mask(candidate_routes(prompt, gpus, time, *observation));
    snapshot->is_dqn = true;
    return snapshot;
}

void DQNAllocator::observe_arrival_transition(
    const std::shared_ptr<DecisionSnapshot>& decision, double reward,
    const std::shared_ptr<DecisionSnapshot>& successor, bool done, double elapsed) {
    if (evaluation_mode || !decision) return;
    auto next = done ? torch::zeros({state_dim_}, torch::kFloat32) : successor->dqn_state;
    auto next_mask = done ? torch::Tensor{} : successor->dqn_action_mask;
    if (ext_.n_step > 1) {
        n_step_queue_.push_back(PendingStep{decision->dqn_state, decision->dqn_action_idx, reward, next,
                                            done, effective_gamma(elapsed), next_mask,
                                            decision->dqn_decision_mask});
        if (done) while (!n_step_queue_.empty()) emit_n_step();
        else if (static_cast<int>(n_step_queue_.size()) >= ext_.n_step) emit_n_step();
    } else if (decision->dqn_action_idx >= 0) {
        store_transition(decision->dqn_state, decision->dqn_action_idx, reward, next,
                         done, effective_gamma(elapsed), next_mask, decision->dqn_decision_mask);
    }
    train_step();
    epsilon_ = std::max(epsilon_min_, epsilon_ * epsilon_decay_);
}

torch::Tensor DQNAllocator::next_vec_from_obs(const torch::Tensor& prev_vec,
                                              const EnvObservation* next_state) const {
    torch::Tensor next_vec = prev_vec.clone();
    auto load_feats = env_load_features(next_state);
    auto power_feats = env_power_features(next_state);          // 4
    auto tier_batch_feats = env_tier_batch_features(next_state);  // 3
    auto acc = next_vec.accessor<float, 1>();
    for (size_t i = 0; i < load_feats.size(); ++i)
        acc[2 + static_cast<int>(i)] = static_cast<float>(load_feats[i]);
    for (size_t i = 0; i < power_feats.size(); ++i)
        acc[11 + static_cast<int>(i)] = static_cast<float>(power_feats[i]);
    for (size_t i = 0; i < tier_batch_feats.size(); ++i)
        acc[15 + static_cast<int>(i)] = static_cast<float>(tier_batch_feats[i]);
    return next_vec;
}

void DQNAllocator::observe_transition(
    const std::shared_ptr<DecisionSnapshot>& decision, double reward,
    const EnvObservation* next_state, bool done, std::optional<double> holding_time) {
    if (evaluation_mode || !decision) return;
    torch::Tensor state_vec = decision->dqn_state;
    int action_idx = decision->dqn_action_idx;
    epsilon_ = std::max(epsilon_min_, epsilon_ * epsilon_decay_);

    torch::Tensor next_vec;
    if (done) {
        next_vec = torch::zeros({state_dim_}, torch::kFloat32);
    } else {
        next_vec = next_vec_from_obs(state_vec, next_state);
    }
    double gamma_k = effective_gamma(holding_time);
    store_transition(state_vec, action_idx, reward, next_vec, done, gamma_k);
    train_step();
}

void DQNAllocator::update(double reward) {
    if (evaluation_mode) return;
    prev_reward_ = reward;
    epsilon_ = std::max(epsilon_min_, epsilon_ * epsilon_decay_);
}

void DQNAllocator::end_episode() {
    if (evaluation_mode) return;
    if (prev_state_vec_.has_value() && prev_reward_.has_value()) {
        torch::Tensor dummy_next = torch::zeros({state_dim_}, torch::kFloat32);
        store_transition(*prev_state_vec_, *prev_action_idx_, *prev_reward_,
                         dummy_next, true, gamma_);
        train_step();
    }
    prev_state_vec_.reset();
    prev_action_idx_.reset();
    prev_reward_.reset();
    pending_decision_.reset();
}

void DQNAllocator::store_transition(torch::Tensor s, int a, double r,
                                    torch::Tensor s_next, bool done, double gamma,
                                    torch::Tensor next_action_mask, torch::Tensor action_mask) {
    if (static_cast<int>(replay_.size()) >= replay_max_) {
        replay_.erase(replay_.begin());
        if (!priorities_.empty()) priorities_.erase(priorities_.begin());
    }
    replay_.push_back(ReplayItem{std::move(s), a, r, std::move(s_next), done, gamma,
                                 std::move(next_action_mask), std::move(action_mask)});
    if (ext_.prioritized) priorities_.push_back(max_priority_);
}

void DQNAllocator::emit_n_step() {
    // n-step SMDP return of the oldest queued decision:
    //   R = sum_j (prod_{i<j} gamma_i) r_j,  bootstrap discount prod_j gamma_j.
    // Rewards of teacher steps without a representable action still count.
    const PendingStep& first = n_step_queue_.front();
    double ret = 0.0, discount = 1.0;
    for (const PendingStep& step : n_step_queue_) {
        ret += discount * step.r;
        discount *= step.gamma;
    }
    const PendingStep& last = n_step_queue_.back();
    if (first.a >= 0)
        store_transition(first.s, first.a, ret, last.s_next, last.done, discount,
                         last.next_action_mask, first.action_mask);
    n_step_queue_.pop_front();
}

void DQNAllocator::train_step() {
    if (ext_.any()) return train_step_extended();
    if (static_cast<int>(replay_.size()) < batch_size_) return;

    // seeded sampling without replacement
    std::vector<size_t> idx(replay_.size());
    for (size_t i = 0; i < idx.size(); ++i) idx[i] = i;
    for (int i = 0; i < batch_size_; ++i) {
        std::uniform_int_distribution<size_t> pick(i, idx.size() - 1);
        std::swap(idx[i], idx[pick(rng_)]);
    }

    std::vector<torch::Tensor> states, next_states, next_masks;
    std::vector<int64_t> actions;
    std::vector<float> rewards, dones, gammas;
    states.reserve(batch_size_);
    next_states.reserve(batch_size_);
    for (int i = 0; i < batch_size_; ++i) {
        const ReplayItem& it = replay_[idx[i]];
        states.push_back(it.s);
        next_states.push_back(it.s_next);
        actions.push_back(it.a);
        rewards.push_back(static_cast<float>(it.r));
        dones.push_back(it.done ? 1.0f : 0.0f);
        gammas.push_back(static_cast<float>(it.gamma));
        if (routing_) {
            next_masks.push_back(it.next_action_mask.defined() ? it.next_action_mask :
                torch::zeros({static_cast<int64_t>(actions_->size())}, torch::kBool));
        }
    }

    torch::Tensor s = torch::stack(states);
    torch::Tensor s_next = torch::stack(next_states);
    torch::Tensor a = torch::tensor(actions, torch::kLong);
    torch::Tensor r = torch::tensor(rewards, torch::kFloat32);
    torch::Tensor d = torch::tensor(dones, torch::kFloat32);
    torch::Tensor g = torch::tensor(gammas, torch::kFloat32);

    torch::Tensor q_values = q_net_->forward(s);
    torch::Tensor q_selected = q_values.gather(1, a.unsqueeze(1)).squeeze(1);

    torch::Tensor target;
    {
        torch::NoGradGuard no_grad;
        torch::Tensor next_online = q_net_->forward(s_next);
        torch::Tensor valid;
        if (routing_) {
            valid = torch::stack(next_masks);
            next_online = next_online.masked_fill(valid.logical_not(), -std::numeric_limits<float>::infinity());
        }
        torch::Tensor next_actions = next_online.argmax(1, /*keepdim=*/true);
        torch::Tensor q_next = target_net_->forward(s_next).gather(1, next_actions).squeeze(1);
        if (routing_) q_next = q_next.masked_fill(valid.any(1).logical_not(), 0.0);
        target = r + g * q_next * (1 - d);
    }

    torch::Tensor loss = torch::nn::functional::mse_loss(q_selected, target);
    optimizer_->zero_grad();
    loss.backward();
    torch::nn::utils::clip_grad_norm_(q_net_->parameters(), 10.0);
    optimizer_->step();

    step_count_ += 1;
    if (step_count_ % target_update_freq_ == 0) {
        torch::NoGradGuard no_grad;
        auto src = q_net_->parameters();
        auto dst = target_net_->parameters();
        for (size_t i = 0; i < src.size(); ++i) dst[i].copy_(src[i]);
    }
}

void DQNAllocator::train_step_extended() {
    const size_t n = replay_.size();
    if (static_cast<int>(n) < batch_size_) return;
    const int64_t batch = batch_size_;
    const int64_t n_actions = static_cast<int64_t>(actions_->size());

    // --- sample (prioritised: stratified proportional, else uniform) ---
    std::vector<size_t> idx;
    std::vector<float> weights(batch, 1.0f);
    if (ext_.prioritized) {
        std::vector<double> cumulative(n);
        double total = 0.0;
        for (size_t i = 0; i < n; ++i) {
            total += std::pow(priorities_[i], ext_.per_alpha);
            cumulative[i] = total;
        }
        const double beta = std::min(1.0, ext_.per_beta0 + step_count_ * (1.0 - ext_.per_beta0) /
                                                            static_cast<double>(ext_.per_beta_steps));
        std::uniform_real_distribution<double> uni(0.0, 1.0);
        double max_weight = 0.0;
        for (int64_t b = 0; b < batch; ++b) {
            const double u = (b + uni(rng_)) * total / batch;
            size_t i = static_cast<size_t>(std::lower_bound(cumulative.begin(), cumulative.end(), u) -
                                           cumulative.begin());
            i = std::min(i, n - 1);
            idx.push_back(i);
            const double probability = std::pow(priorities_[i], ext_.per_alpha) / total;
            weights[b] = static_cast<float>(std::pow(n * probability, -beta));
            max_weight = std::max(max_weight, static_cast<double>(weights[b]));
        }
        for (float& w : weights) w = static_cast<float>(w / max_weight);
    } else {
        idx.resize(n);
        for (size_t i = 0; i < n; ++i) idx[i] = i;
        for (int64_t i = 0; i < batch; ++i) {
            std::uniform_int_distribution<size_t> pick(i, n - 1);
            std::swap(idx[i], idx[pick(rng_)]);
        }
        idx.resize(batch);
    }

    std::vector<torch::Tensor> states, next_states, next_masks, masks;
    std::vector<int64_t> actions;
    std::vector<float> rewards, continues;
    for (size_t i : idx) {
        const ReplayItem& it = replay_[i];
        states.push_back(it.s);
        next_states.push_back(it.s_next);
        actions.push_back(it.a);
        rewards.push_back(static_cast<float>(it.r));
        continues.push_back(it.done ? 0.0f : static_cast<float>(it.gamma));
        next_masks.push_back(routing_ && it.next_action_mask.defined() ? it.next_action_mask
            : routing_ ? torch::zeros({n_actions}, torch::kBool) : torch::ones({n_actions}, torch::kBool));
        auto mask = it.action_mask.defined() ? it.action_mask.clone() : torch::ones({n_actions}, torch::kBool);
        mask[it.a] = true;
        masks.push_back(mask);
    }
    auto s = torch::stack(states);
    auto s_next = torch::stack(next_states);
    auto a = torch::tensor(actions, torch::kLong);
    auto r = torch::tensor(rewards, torch::kFloat32);
    auto cont = torch::tensor(continues, torch::kFloat32);
    auto valid = torch::stack(next_masks);
    auto w = torch::tensor(weights, torch::kFloat32);
    const auto neg_inf = -std::numeric_limits<float>::infinity();

    torch::Tensor per_sample, td_size, q_all;
    if (ext_net_ && ext_.quantiles > 0) {
        // QR-DQN with Double-DQN action choice and masked successors.
        const int64_t atoms = ext_.quantiles;
        auto theta = ext_net_->forward(s);                                     // [B, A, N]
        auto theta_a = theta.gather(1, a.view({batch, 1, 1}).expand({batch, 1, atoms})).squeeze(1);
        q_all = theta.mean(-1);
        torch::Tensor target;
        {
            torch::NoGradGuard no_grad;
            auto next_online = ext_net_->forward(s_next).mean(-1).masked_fill(valid.logical_not(), neg_inf);
            auto next_action = next_online.argmax(1);
            auto theta_next = ext_target_->forward(s_next)
                .gather(1, next_action.view({batch, 1, 1}).expand({batch, 1, atoms})).squeeze(1);
            theta_next = theta_next * valid.any(1).to(torch::kFloat32).unsqueeze(1);
            target = r.unsqueeze(1) + cont.unsqueeze(1) * theta_next;           // [B, N]
        }
        auto u = target.unsqueeze(1) - theta_a.unsqueeze(2);                   // [B, N_i, N_j]
        auto abs_u = u.abs();
        auto huber = torch::where(abs_u <= 1.0, 0.5 * u * u, abs_u - 0.5);
        auto tau = (torch::arange(atoms, torch::kFloat32) + 0.5) / atoms;
        auto rho = (tau.view({1, atoms, 1}) - (u.detach() < 0).to(torch::kFloat32)).abs() * huber;
        per_sample = rho.mean(2).sum(1);
        td_size = per_sample.detach();
    } else {
        q_all = q_values_of(s, false);
        auto q_selected = q_all.gather(1, a.unsqueeze(1)).squeeze(1);
        torch::Tensor target;
        {
            torch::NoGradGuard no_grad;
            auto next_online = q_values_of(s_next, false).masked_fill(valid.logical_not(), neg_inf);
            auto next_action = next_online.argmax(1, /*keepdim=*/true);
            auto q_next = q_values_of(s_next, true).gather(1, next_action).squeeze(1);
            q_next = q_next.masked_fill(valid.any(1).logical_not(), 0.0);
            target = r + cont * q_next;
        }
        auto td = q_selected - target;
        per_sample = td.pow(2);
        td_size = td.detach().abs();
    }
    if (teacher_ && ext_.cql_alpha > 0.0) {
        // CQL(H): push down Q of all allowed actions, push up the data action.
        auto allowed = torch::stack(masks);
        auto lse = torch::logsumexp(q_all.masked_fill(allowed.logical_not(), neg_inf), 1);
        per_sample = per_sample + ext_.cql_alpha * (lse - q_all.gather(1, a.unsqueeze(1)).squeeze(1));
    }
    auto loss = (per_sample * w).mean();
    optimizer_->zero_grad();
    loss.backward();
    torch::nn::utils::clip_grad_norm_(trainable_parameters(), 10.0);
    optimizer_->step();

    if (ext_.prioritized) {
        auto sizes = td_size.contiguous();
        auto view = sizes.accessor<float, 1>();
        for (int64_t b = 0; b < batch; ++b) {
            const double priority = static_cast<double>(view[b]) + 1e-6;
            priorities_[idx[b]] = priority;
            max_priority_ = std::max(max_priority_, priority);
        }
    }
    step_count_ += 1;
    if (step_count_ % target_update_freq_ == 0) sync_target();
}

// ======================================================================
// 4. Multi-episode training loop
// ======================================================================
namespace {
int g_progress_offset = 0;
int g_progress_total = 0;
std::chrono::steady_clock::time_point g_progress_start;
}  // namespace

void set_training_progress_window(int offset, int total) {
    if (offset == 0) g_progress_start = std::chrono::steady_clock::now();
    g_progress_offset = offset;
    g_progress_total = total;
}

TrainingCurve train_learner(Allocator& allocator, int n_episodes, int n_prompts,
                            uint64_t seed, int n_small_gpus, int n_medium_gpus,
                            int n_large_gpus, const std::string& objective,
                            bool verbose, const std::string& engine,
                            double mean_interarrival, const std::vector<LLM>& llm_pool,
                            std::optional<RewardWeights> training_weights,
                            std::optional<BurstProfile> bursts) {
    RewardWeights weights = training_weights.value_or(RewardWeights::profile(objective));
    const bool quality_constrained_energy = objective == "energy_q93";
    constexpr double quality_floor = 0.93;
    constexpr double dual_step = 100.0;
    double quality_multiplier = 0.0;
    TrainingCurve curve;
    const auto training_start = std::chrono::steady_clock::now();

    for (int ep = 0; ep < n_episodes; ++ep) {
        if (quality_constrained_energy) weights.quality_loss = quality_multiplier;
        PromptGenerator gen(0.5, 0.2, mean_interarrival, 256, seed + ep, bursts);
        std::vector<Prompt> prompts = gen.generate(n_prompts);

        std::vector<GPU> gpus = create_gpu_pool(n_small_gpus, n_medium_gpus, n_large_gpus);

        allocator.reset_for_episode();

        bool is_learner = allocator.is_learner();
        std::vector<JobResult> results;
        double idle_energy = 0.0;
        int dropped = 0;

        if (engine == "batched") {
            BatchedSimulator sim(gpus, llm_pool, BatchedConfig{weights});
            results = sim.run(allocator, prompts, is_learner);
            idle_energy = sim.total_idle_energy;
            dropped = sim.dropped;
        } else {
            SimulatorConfig scfg;
            scfg.n_prompts = n_prompts;
            scfg.reward_weights = weights;
            Simulator sim(gpus, llm_pool, scfg);
            results = sim.run(allocator, prompts, is_learner);
            idle_energy = sim.total_idle_energy;
            dropped = sim.dropped;
        }

        allocator.end_episode();

        AggregatedMetrics m = aggregate(allocator.name(), results, idle_energy, dropped);
        if (quality_constrained_energy) {
            // Projected dual ascent for E[quality] >= quality_floor.
            // Quality is averaged over prompts, matching the reported constraint.
            quality_multiplier = std::clamp(
                quality_multiplier + dual_step * (quality_floor - m.mean_quality),
                0.0, 100000.0);
        }
        double eps_val = allocator.epsilon();

        curve.episode.push_back(ep);
        curve.mean_reward.push_back(m.mean_reward);
        curve.total_energy.push_back(m.total_energy);
        curve.system_energy.push_back(m.system_energy);
        curve.mean_quality.push_back(m.mean_quality);
        curve.epsilon.push_back(eps_val);

        if (verbose && (ep % std::max(1, n_episodes / 10) == 0 || ep == n_episodes - 1)) {
            std::printf("  ep %4d/%d | reward %8.3f | sys_energy %8.0fJ | "
                        "quality %.3f | eps=%.4f",
                        ep, n_episodes, m.mean_reward, m.system_energy,
                        m.mean_quality, eps_val);
            if (quality_constrained_energy)
                std::printf(" | quality_lambda=%.3f", quality_multiplier);
            std::printf("\n");
        }
        if (verbose) {
            // Machine-readable progress for tools/slurm/sweep_eta.py; the
            // remaining time extrapolates the mean episode duration so far.
            const bool window = g_progress_total > 0;
            const double elapsed = std::chrono::duration<double>(
                std::chrono::steady_clock::now() - (window ? g_progress_start : training_start)).count();
            const int total = window ? g_progress_total : n_episodes;
            const int done = (window ? g_progress_offset : 0) + ep + 1;
            const double remaining = elapsed / done * (total - done);
            std::printf("PROGRESS phase=train ep=%d/%d elapsed_s=%.1f eta_s=%.1f (még ~%.0f perc)\n",
                        done, total, elapsed, remaining, std::ceil(remaining / 60.0));
            std::fflush(stdout);
        }
    }

    return curve;
}

}  // namespace llm_alloc
