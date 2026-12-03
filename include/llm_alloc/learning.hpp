// Learning allocators: epsilon-greedy bandit, tabular Q-learning, DQN (LibTorch).
#pragma once

#include <algorithm>
#include <cstdint>
#include <deque>
#include <functional>
#include <map>
#include <memory>
#include <optional>
#include <ostream>
#include <istream>
#include <random>
#include <string>
#include <tuple>
#include <vector>

#include <torch/torch.h>

#include "llm_alloc/simulator.hpp"
#include "llm_alloc/batched_simulator.hpp"

namespace llm_alloc {

// ---------------------------------------------------------------------------
// Shared helpers (exposed for sweep/tests)
// ---------------------------------------------------------------------------
int discretise(double value, double lo, double hi, int n_bins);
double system_load(const std::vector<GPU>& gpus, double current_time);
double max_queue_wait(const std::vector<GPU>& gpus, double current_time);
int queue_depth(const std::vector<GPU>& gpus, double current_time);
std::vector<double> per_tier_state(const std::vector<GPU>& gpus, double current_time);
std::vector<double> env_power_features(const EnvObservation* env_state);
std::vector<double> env_tier_batch_features(const EnvObservation* env_state);

// Action = (LLM size, gpu-pick strategy)
using Action = std::pair<Size, std::string>;

GPU* pick_gpu(std::vector<GPU>& gpus, const LLM& llm, const std::string& strategy,
              const EnvObservation* env_state);
std::vector<Action> build_actions(const std::vector<LLM>& llm_pool);
std::optional<AllocationDecision> action_to_decision(
    const Action& action, std::vector<GPU>& gpus, const std::vector<LLM>& llm_pool,
    const EnvObservation* env_state);

extern const std::vector<std::string> kGpuStrategies;

// ---------------------------------------------------------------------------
// DecisionSnapshot — opaque learner-provided (state, action) snapshot.
// A single struct holds both tabular (Q-learning) and vector (DQN) forms;
// each learner uses only its relevant fields.
// ---------------------------------------------------------------------------
struct DecisionSnapshot {
    // Q-learning: discrete state (d_bin, l_bin, b_bin) + action
    std::tuple<int, int, int> q_state{0, 0, 0};
    Action q_action{Size::SMALL, "least_loaded"};
    int q_transition_next_index = -2;
    // DQN: state vector + action index
    torch::Tensor dqn_state;
    torch::Tensor dqn_action_mask;       // mask of this state (as a successor)
    torch::Tensor dqn_decision_mask;     // mask the decision was taken under
    int dqn_action_idx = 0;              // -1: teacher action not representable
    bool is_dqn = false;
    // Meta-controller: the switching segment the request was routed in.
    int meta_segment = -1;
};

// ---------------------------------------------------------------------------
// 1. Epsilon-Greedy Contextual Bandit
// ---------------------------------------------------------------------------
class EpsilonGreedyAllocator : public Allocator {
public:
    EpsilonGreedyAllocator(double epsilon = 0.15, double decay = 0.999,
                           int n_difficulty_bins = 5,
                           std::optional<uint64_t> seed = std::nullopt);

    std::optional<AllocationDecision> allocate(
        const Prompt&, std::vector<GPU>&, const std::vector<LLM>&, double,
        const EnvObservation*) override;
    std::string name() const override { return "epsilon_greedy"; }
    bool is_learner() const override { return true; }
    void reset_for_episode() override;
    void update(double reward) override;
    double epsilon() const override { return epsilon_; }

    // test accessors
    size_t q_size() const { return q_.size(); }
    size_t counts_size() const { return counts_.size(); }
    void set_action_trace(std::ostream* output);

private:
    double epsilon_;
    double initial_epsilon_;
    double decay_;
    int n_bins_;
    std::mt19937_64 rng_;
    std::map<std::pair<int, int>, double> q_;      // (bin, size_value) -> value
    std::map<std::pair<int, int>, int> counts_;
    std::optional<std::pair<int, int>> last_key_;
    std::ostream* action_trace_ = nullptr;
    uint64_t action_trace_rows_ = 0;
};

// ---------------------------------------------------------------------------
// 2. Tabular Q-Learning
// ---------------------------------------------------------------------------
class QLearningAllocator : public Allocator {
public:
    QLearningAllocator(double alpha = 0.1, double gamma = 0.95,
                       double epsilon = 0.2, double epsilon_decay = 0.998,
                       double epsilon_min = 0.01, int n_difficulty_bins = 5,
                       int n_load_bins = 4, int n_batch_bins = 3,
                       double beta_d = 0.0,
                       std::optional<uint64_t> seed = std::nullopt);

    std::optional<AllocationDecision> allocate(
        const Prompt&, std::vector<GPU>&, const std::vector<LLM>&, double,
        const EnvObservation*) override;
    std::string name() const override { return fixed_policy_mode_ ? "value_iteration" : "q_learning"; }
    bool is_learner() const override { return true; }
    void reset_for_episode() override;
    void update(double reward) override;
    void end_episode() override;
    double epsilon() const override { return epsilon_; }

    bool supports_observe_transition() const override { return true; }
    std::shared_ptr<DecisionSnapshot> pop_last_decision() override;
    void observe_transition(const std::shared_ptr<DecisionSnapshot>& decision,
                            double reward, const EnvObservation* next_state,
                            bool done, std::optional<double> holding_time) override;

    int state_space_size() const { return n_diff_bins_ * n_load_bins_ * n_batch_bins_ * std::max(1, horizon_steps_); }
    void set_finite_horizon(int steps);
    // Restrict actions to one least-loaded GPU-placement rule per model size.
    // Configure before the first allocation/training step.
    void use_model_only_actions();
    std::shared_ptr<DecisionSnapshot> arrival_state(const Prompt&, const std::vector<GPU>&,
        double, const EnvObservation*) override;
    void observe_arrival_transition(const std::shared_ptr<DecisionSnapshot>&, double,
        const std::shared_ptr<DecisionSnapshot>&, bool, double) override;
    void observe_transition_components(const std::shared_ptr<DecisionSnapshot>&,
        double energy, double quality_sum, size_t quality_count) override;
    int action_space_size() const { return actions_ ? static_cast<int>(actions_->size()) : 0; }
    size_t q_size() const { return q_.size(); }
    double effective_gamma(std::optional<double> holding_time) const;
    void set_epsilon(double e) { epsilon_ = e; }
    void write_visits(std::ostream& output) const;
    void write_transition_model(std::ostream& output) const;
    void load_fixed_policy(std::istream& input);
    size_t fixed_policy_misses() const { return fixed_policy_misses_; }
    void set_action_trace(std::ostream* output);

    using State = std::tuple<int, int, int>;
    double q_value(const State& state, const Action& action) const;
    void set_td_trace(std::ostream* output);
    void write_reward_stats(std::ostream& output) const;

private:
    struct Moments {
        uint64_t count = 0;
        double mean = 0.0, squared_deviations = 0.0;
        double minimum = 0.0, maximum = 0.0;
        void add(double value);
        double stddev() const;
    };
    struct RewardStats {
        Moments reward, target, td_error, absolute_td_error;
    };
    struct TransitionCount {
        uint64_t count = 0;
        double reward_sum = 0.0;
        double energy_sum = 0.0;
        double quality_sum = 0.0;
        uint64_t quality_count = 0;
    };
    std::map<std::tuple<State, Action, bool, uint64_t>, RewardStats> reward_stats_;
    void apply_td(const State&, const Action&, double reward, double bootstrap,
                  double discount, bool terminal);
    std::ostream* td_trace_ = nullptr;
    uint64_t td_update_count_ = 0;
    int horizon_steps_ = 0;
    State get_state(const Prompt& prompt, const std::vector<GPU>& gpus,
                    double current_time, const EnvObservation* env_state) const;
    double max_q(const State& state) const;

    double alpha_, gamma_, beta_d_;
    double epsilon_, initial_epsilon_, epsilon_decay_, epsilon_min_;
    int n_diff_bins_, n_load_bins_, n_batch_bins_;
    bool model_only_actions_ = false;
    bool fixed_policy_mode_ = false;
    size_t fixed_policy_misses_ = 0;
    std::mt19937_64 rng_;

    std::map<State, std::map<Action, double>> q_;
    std::map<State, std::map<Action, uint64_t>> visits_;
    std::map<State, std::map<Action, uint64_t>> updates_;
    std::map<std::tuple<State, Action, int>, TransitionCount> transitions_;
    std::map<State, Action> fixed_policy_;
    std::ostream* action_trace_ = nullptr;
    bool action_trace_header_written_ = false;
    uint64_t action_trace_rows_ = 0;
    std::optional<State> prev_state_;
    std::optional<Action> prev_action_;
    std::optional<double> prev_reward_;
    std::optional<std::vector<Action>> actions_;
    std::shared_ptr<DecisionSnapshot> pending_decision_;
};

// ---------------------------------------------------------------------------
// 3. DQN Allocator (LibTorch)
// ---------------------------------------------------------------------------
struct QNetworkImpl : torch::nn::Module {
    QNetworkImpl(int state_dim, int n_actions, int hidden = 64);
    torch::Tensor forward(torch::Tensor x);
    torch::nn::Sequential net{nullptr};
};
TORCH_MODULE(QNetwork);

// Optional DQN extensions (all off = the plain masked Double DQN):
//  dueling     V(s) + A(s,a) - mean_a A(s,a) heads (Wang et al. 2016)
//  n_step      n-step SMDP returns: sum_j (prod_{i<j} gamma_i) r_j, bootstrap
//              with prod gamma_i (Rainbow component)
//  prioritized proportional prioritised replay with importance weights
//  quantiles   QR-DQN: N return quantiles per action, quantile Huber loss
//  cql_alpha   conservative Q-learning term on teacher (offline) data
struct DqnExtensions {
    bool dueling = false;
    int n_step = 1;
    bool prioritized = false;
    double per_alpha = 0.6;
    double per_beta0 = 0.4;
    long per_beta_steps = 100000;
    int quantiles = 0;
    double cql_alpha = 0.0;
    bool any() const { return dueling || n_step > 1 || prioritized || quantiles > 0 || cql_alpha > 0.0; }
};

// Q network with optional dueling heads and quantile outputs: [B, A, atoms].
struct DistDuelingNetImpl : torch::nn::Module {
    DistDuelingNetImpl(int state_dim, int n_actions, int hidden, bool dueling, int atoms);
    torch::Tensor forward(torch::Tensor x);
    torch::nn::Sequential trunk{nullptr};
    torch::nn::Linear value{nullptr}, advantage{nullptr};
    int n_actions, atoms;
    bool dueling;
};
TORCH_MODULE(DistDuelingNet);

struct FixedModelDqnRouting {
    LLM model;
    std::optional<double> deadline_s;
    // With a deadline, also require an immediately free KV-cache slot (as the
    // Active-GPU-first rule does); full GPUs remain only as the fallback.
    bool require_free_slot = false;
    // Adds the Active-GPU-first rule as a seventh action, so the learned
    // policy can always fall back to the heuristic and learn when to deviate.
    bool hybrid_active_first = false;
    // Joint model + GPU routing: when non-empty (sorted by size, matching the
    // engine's model pool), each action picks a model and a GPU group, and
    // the hybrid adds one Active-GPU-first action per model. `model` is then
    // unused.
    std::vector<LLM> joint_models;
};

class DQNAllocator : public Allocator {
public:
    DQNAllocator(double epsilon = 0.3, double epsilon_decay = 0.995,
                 double epsilon_min = 0.01, double gamma = 0.95,
                 double lr = 1e-3, int batch_size = 64, int replay_size = 5000,
                 int target_update_freq = 50, int hidden = 64,
                 double beta_d = 0.0, std::optional<uint64_t> seed = std::nullopt,
                 std::optional<FixedModelDqnRouting> routing = std::nullopt);

    std::optional<AllocationDecision> allocate(
        const Prompt&, std::vector<GPU>&, const std::vector<LLM>&, double,
        const EnvObservation*) override;
    std::string name() const override { return "dqn"; }
    bool needs_queue_details() const override { return routing_.has_value(); }
    bool is_learner() const override { return true; }
    void reset_for_episode() override;
    void update(double reward) override;
    void end_episode() override;
    double epsilon() const override { return epsilon_; }

    bool supports_observe_transition() const override { return true; }
    std::shared_ptr<DecisionSnapshot> pop_last_decision() override;
    void observe_transition(const std::shared_ptr<DecisionSnapshot>& decision,
                            double reward, const EnvObservation* next_state,
                            bool done, std::optional<double> holding_time) override;

    int state_dim() const { return state_dim_; }
    std::shared_ptr<DecisionSnapshot> arrival_state(const Prompt&, const std::vector<GPU>&,
        double, const EnvObservation*) override;
    void observe_arrival_transition(const std::shared_ptr<DecisionSnapshot>&, double,
        const std::shared_ptr<DecisionSnapshot>&, bool, double) override;
    size_t replay_size() const { return replay_.size(); }
    double effective_gamma(std::optional<double> holding_time) const;
    void load_model(const std::string& path, const std::string& engine);
    void save_model(const std::string& path, const std::string& engine) const;
    void set_action_trace(std::ostream* output, const std::string& engine);
    // Configure before the first allocation.
    void set_extensions(const DqnExtensions& extensions);
    const DqnExtensions& extensions() const { return ext_; }
    // While set, the teacher allocator acts and the DQN learns from its
    // decisions (offline data; CQL applies). Requires live routing.
    void set_teacher(Allocator* teacher) { teacher_ = teacher; }
    void set_epsilon(double epsilon) { epsilon_ = epsilon; }
    void set_epsilon_min(double epsilon_min) { epsilon_min_ = epsilon_min; }
    // Per-GPU state features (occupancy, asleep, waking, time left until the
    // idle GPU falls asleep); configure before the first allocation.
    void set_gpu_features(bool on);
    // In-memory copy of the online network's weights (checkpoint selection);
    // the target network is synced on restore. Plain networks only.
    std::string weights() const;
    void set_weights(const std::string& weights);
    bool gpu_features() const { return gpu_features_; }
    // Exploration guided by Active-GPU-first: an exploratory step follows the
    // heuristic's placement with probability p (when an allowed action
    // reproduces it), otherwise a uniformly random allowed action.
    void set_explore_agf(double p);
    double explore_agf() const { return explore_agf_; }
    uint64_t teacher_matched() const { return teacher_matched_; }
    uint64_t teacher_unmatched() const { return teacher_unmatched_; }

    torch::Tensor state_vector(const Prompt& prompt, const std::vector<GPU>& gpus,
                               double current_time, const EnvObservation* env_state) const;

private:
    struct ReplayItem {
        torch::Tensor s;
        int a;
        double r;
        torch::Tensor s_next;
        bool done;
        double gamma;
        torch::Tensor next_action_mask;
        torch::Tensor action_mask;  // mask of s (CQL); may be undefined
    };
    struct PendingStep {
        torch::Tensor s;
        int a;
        double r;
        torch::Tensor s_next;
        bool done;
        double gamma;
        torch::Tensor next_action_mask, action_mask;
    };

    struct Route {
        size_t gpu_index;
        double latency;
    };

    std::vector<std::optional<Route>> candidate_routes(const Prompt&, const std::vector<GPU>&,
                                                       double, const EnvObservation&) const;
    std::vector<std::optional<Route>> joint_candidate_routes(const Prompt&, const std::vector<GPU>&,
                                                             double, const EnvObservation&) const;
    const LLM& action_model(int action_idx) const;
    static torch::Tensor action_mask(const std::vector<std::optional<Route>>& routes);
    void init_networks(int n_actions);
    torch::Tensor next_vec_from_obs(const torch::Tensor& prev_vec,
                                    const EnvObservation* next_state) const;
    void store_transition(torch::Tensor s, int a, double r, torch::Tensor s_next,
                          bool done, double gamma, torch::Tensor next_action_mask = {},
                          torch::Tensor action_mask = {});
    void emit_n_step();
    void train_step();
    void train_step_extended();
    torch::Tensor q_values_of(const torch::Tensor& states, bool target);
    std::vector<torch::Tensor> trainable_parameters();
    void sync_target();
    std::string model_manifest(const std::string& engine) const;
    void write_action_trace_header();

    double epsilon_, initial_epsilon_, epsilon_decay_, epsilon_min_;
    double gamma_, beta_d_, lr_;
    int batch_size_, target_update_freq_, hidden_;
    std::mt19937_64 rng_;

    std::optional<std::vector<Action>> actions_;
    std::optional<FixedModelDqnRouting> routing_;
    // [difficulty, input size, fleet load/queue (3), tier load/queue (6),
    //  fleet power/batch/queue (4), per-tier batch fill (3)]
    int state_dim_ = 18;
    std::vector<ReplayItem> replay_;
    int replay_max_;
    long step_count_ = 0;
    std::string model_load_path_;
    std::string model_engine_;
    std::ostream* action_trace_ = nullptr;
    bool action_trace_header_written_ = false;
    uint64_t action_trace_rows_ = 0;

    QNetwork q_net_{nullptr};
    QNetwork target_net_{nullptr};
    DqnExtensions ext_;
    DistDuelingNet ext_net_{nullptr};
    DistDuelingNet ext_target_{nullptr};
    std::vector<double> priorities_;
    double max_priority_ = 1.0;
    std::deque<PendingStep> n_step_queue_;
    Allocator* teacher_ = nullptr;
    bool gpu_features_ = false;
    double explore_agf_ = 0.0;
    int agf_action(const Prompt& prompt, const std::vector<GPU>& gpus, double time,
                   const EnvObservation& env, const std::vector<std::optional<Route>>& routes,
                   const std::vector<int>& allowed) const;
    uint64_t teacher_matched_ = 0, teacher_unmatched_ = 0;
    std::shared_ptr<torch::optim::Adam> optimizer_;

    std::optional<torch::Tensor> prev_state_vec_;
    std::optional<int> prev_action_idx_;
    std::optional<double> prev_reward_;
    std::shared_ptr<DecisionSnapshot> pending_decision_;
};

// ---------------------------------------------------------------------------
// 3b. Meta-controller: learns which heuristic to run under the current load
// ---------------------------------------------------------------------------
// Every `period_s` seconds of simulated time (at the next arrival) the
// controller observes a coarse load state and picks one of K heuristic arms,
// which then routes every request until the next switch. The state is what an
// operator can see online, never the schedule phase: the arrival rate of the
// last 2 s and of the last 20 s, and the share of GPUs awake. A segment's
// return is the sum of its requests' per-arrival rewards (decision credit:
// energy and the SLO penalties of the requests it routed); tabular SMDP
// Q-learning bootstraps across segments with e^{-beta * duration}, so the cost
// of a GPU put to sleep now is charged to the switch that caused it.
struct MetaSwitchOptions {
    double period_s = 2.0;
    double beta = 0.1;              // per-second discount
    double epsilon = 1.0;           // initial, decays per episode
    double epsilon_decay = 0.98;
    double epsilon_min = 0.02;
    double min_alpha = 0.01;        // step size max(min_alpha, 1 / visits)
    int default_arm = 0;            // used in a state never seen in training
    // Load forecast: when > 0 and the workload follows a rate schedule, the
    // second state feature is the scheduled rate forecast_s seconds ahead
    // (a time-of-day forecast) instead of the arrival rate of the last 20 s.
    double forecast_s = 0.0;
    // Forecast error: the forecast reads the schedule forecast_s +
    // forecast_shift_s ahead (a positive shift looks further ahead, a negative
    // one less far) and multiplies the rate by a log-normal factor
    // exp(sigma z - sigma^2 / 2), z ~ N(0, 1), drawn at every switch.
    double forecast_shift_s = 0.0;
    double forecast_noise = 0.0;
};

class MetaSwitchAllocator : public Allocator {
public:
    using ArmFactory = std::function<std::vector<std::unique_ptr<Allocator>>()>;
    MetaSwitchAllocator(ArmFactory arms, MetaSwitchOptions options, uint64_t seed);

    std::optional<AllocationDecision> allocate(
        const Prompt&, std::vector<GPU>&, const std::vector<LLM>&, double,
        const EnvObservation*) override;
    std::string name() const override { return "meta"; }
    bool needs_queue_details() const override { return true; }
    bool is_learner() const override { return true; }
    void reset_for_episode() override;
    void end_episode() override;
    double epsilon() const override { return epsilon_; }
    std::shared_ptr<DecisionSnapshot> pop_last_decision() override;
    void observe_arrival_transition(const std::shared_ptr<DecisionSnapshot>&, double reward,
        const std::shared_ptr<DecisionSnapshot>&, bool, double) override;

    static constexpr int kRateShortBins = 6, kRateLongBins = 5, kAwakeBins = 3;
    static constexpr int kStates = kRateShortBins * kRateLongBins * kAwakeBins;
    static int state_index(double rate_short, double rate_long, double awake_share);
    int n_arms() const { return static_cast<int>(arm_names_.size()); }
    const std::vector<std::string>& arm_names() const { return arm_names_; }
    // Q table [state][arm] and visit counts, for checkpoints and reports.
    struct Table { std::vector<double> q; std::vector<uint64_t> visits; };
    Table table() const { return {q_, visits_}; }
    void set_table(const Table& table) { q_ = table.q; visits_ = table.visits; }
    int greedy_arm(int state) const;
    // Share of the routed requests per arm in the last episode.
    std::vector<double> arm_usage() const;

private:
    struct Segment {
        int state = 0, arm = 0;
        double start = 0.0, end = 0.0;
        double reward = 0.0;
        int routed = 0, delivered = 0;
        bool closed = false, terminal = false;
        int next_state = -1;
    };
    void close_segment(double time, int next_state, bool terminal);
    void try_learn(int segment);

    ArmFactory make_arms_;
    std::vector<std::unique_ptr<Allocator>> arms_;
    std::vector<std::string> arm_names_;
    MetaSwitchOptions opt_;
    double epsilon_;
    std::mt19937_64 rng_;
    std::vector<double> q_;
    std::vector<uint64_t> visits_;
    std::deque<double> arrivals_;
    std::vector<Segment> segments_;
    std::vector<uint64_t> routed_per_arm_;
    std::shared_ptr<DecisionSnapshot> pending_;
    std::mt19937_64 noise_rng_;
};

// Clairvoyant reference for non-stationary load: knows the rate schedule and
// runs arm phase_arm[p] while the schedule is lead_s seconds into phase p (so
// it can switch, e.g. wake GPUs, ahead of a phase). It pays for every switch
// like any policy, so unlike the per-phase best-heuristic splice, its cost is
// achievable.
class ScheduledSwitchAllocator : public Allocator {
public:
    ScheduledSwitchAllocator(MetaSwitchAllocator::ArmFactory arms, std::vector<int> phase_arm, double lead_s);
    std::optional<AllocationDecision> allocate(
        const Prompt&, std::vector<GPU>&, const std::vector<LLM>&, double,
        const EnvObservation*) override;
    std::string name() const override { return "switch_oracle"; }
    bool needs_queue_details() const override { return true; }
    void reset_for_episode() override { arms_ = make_arms_(); }
private:
    MetaSwitchAllocator::ArmFactory make_arms_;
    std::vector<std::unique_ptr<Allocator>> arms_;
    std::vector<int> phase_arm_;
    double lead_s_;
};

inline bool torch_available() { return true; }

// ---------------------------------------------------------------------------
// 4. Multi-episode training loop
// ---------------------------------------------------------------------------
struct TrainingCurve {
    std::vector<int> episode;
    std::vector<double> mean_reward;
    std::vector<double> total_energy;
    std::vector<double> system_energy;
    std::vector<double> mean_quality;
    std::vector<double> epsilon;
};

// Report training progress as episodes [offset+1, offset+n] of `total`, so a
// run split into several train_learner calls prints one consistent ETA.
void set_training_progress_window(int offset, int total);

TrainingCurve train_learner(Allocator& allocator, int n_episodes = 50,
                            int n_prompts = 200, uint64_t seed = 42,
                            int n_small_gpus = 2, int n_medium_gpus = 2,
                            int n_large_gpus = 1,
                            const std::string& objective = "energy",
                            bool verbose = true,
                            const std::string& engine = "static",
                            double mean_interarrival = 1.0,
                            const std::vector<LLM>& llm_pool = default_llm_pool(),
                            std::optional<RewardWeights> training_weights = std::nullopt,
                            std::optional<BurstProfile> bursts = std::nullopt);

}  // namespace llm_alloc
