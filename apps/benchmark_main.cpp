// Benchmark runner: runs a single configuration and exports results to JSON.
#include <algorithm>
#include <charconv>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <functional>
#include <limits>
#include <map>
#include <memory>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#include <nlohmann/json.hpp>

#include "llm_alloc/allocators.hpp"
#include "llm_alloc/batched_simulator.hpp"
#include "llm_alloc/domain.hpp"
#include "llm_alloc/tiered.hpp"
#include "llm_alloc/learning.hpp"
#include "llm_alloc/metrics.hpp"
#include "llm_alloc/mpc.hpp"
#include "llm_alloc/simulator.hpp"

using namespace llm_alloc;
using json = nlohmann::json;

namespace {

struct Config {
    std::string description;
    std::string engine = "static";
    int n_prompts = 200;
    int episodes = 100;
    std::string objective = "energy";
    int n_small = 2, n_medium = 2, n_large = 1;
    int dqn_hidden = 64;
    int dqn_batch_size = 64;
    int dqn_replay_size = 5000;
    double beta_d = 0.0;
    uint64_t seed = 42;
    double mean_interarrival = 1.0;
    double fixed_small_latency_target = 0.0;
    std::optional<BurstProfile> bursts;
    bool mask_free_slot = false;
    bool hybrid_actions = false;
    // Joint model + GPU routing over all three LLMs (quality now depends on
    // the decision); otherwise the fixed-model configs keep only SmallLM.
    bool joint = false;
    std::optional<double> min_quality;  // overrides the objective's quality floor
    DqnExtensions dqn_ext;              // dueling / n-step / PER / QR / CQL
    int teacher_episodes = 0;           // leading episodes learned from the heuristic
    bool gpu_features = false;          // per-GPU DQN state features
    double explore_agf = 0.0;           // share of exploratory steps that follow Active-GPU-first
    std::optional<double> epsilon_min;  // DQN exploration floor (default 0.01)
    double miss_penalty_mwh = 30.0;     // slo objective: cost of one missed deadline
    double quality_penalty_mwh = 300.0; // slo objective: cost per unit of quality below the floor
    // Meta-controller that learns which heuristic to run (fixed-model configs).
    bool meta = false;
    int meta_episodes = 200;
    MetaSwitchOptions meta_options;
    // Model predictive control over the meta-controller's arms (--learners
    // mpc, evaluation only: it plans with simulator rollouts, nothing is trained).
    bool run_mpc = false;
    MpcOptions mpc_options;
    // --split-rules: also evaluate AGF and EC on the fleet split into
    // round(fleet_scale) parts of the unscaled size (SplitAllocator).
    bool split_rules = false;
    // Checkpoint selection: every select_every training episodes, the greedy
    // policy is scored on validation_streams held-out streams and the best
    // checkpoint is kept for the final evaluation (0 = keep the last).
    int select_every = 0;
    int validation_streams = 2;
    // Which learners to train and evaluate (--learners, a comma list of dqn,
    // meta, switch; default all). Splitting a run over several processes
    // shortens it; each part evaluates the heuristics, and every learner's
    // result is the same as in the full run.
    bool run_dqn = true, run_meta = true, run_switch = true;
    // Lead times (s) the clairvoyant switch search tries (--switch-leads, a
    // comma list). A long search can run as one part per lead; the merge then
    // keeps the part with the best validation reward.
    std::vector<double> switch_leads{0.0, 5.0, 10.0};
    // After the evaluation, evaluate again under each perturbed load
    // (--eval-perturb): arrivals follow the changed schedule, while forecasts
    // and switch plans still follow the nominal one. Kinds: shift (s; the load
    // pattern comes that much later), peak (factor on the highest-rate
    // phases), level (factor on every rate).
    std::vector<std::pair<std::string, double>> eval_perturb;
    // Training under varied load (--train-perturb, same kinds): training chunk
    // c (select_every episodes) and validation stream j draw their arrivals
    // from perturbation c (j) modulo the list, so the meta-controller, its
    // checkpoint and the switch plan are chosen for a range of loads.
    std::vector<std::pair<std::string, double>> train_perturb;
    // Tiered memory (--tiered-model): the fixed model is a MoE preset whose experts
    // are spread over VRAM, host RAM and SSD on every node (see tiered.hpp).
    std::string tiered_model;
    std::string tiered_hosts = "SMALL:ram,MEDIUM:ram,LARGE:ram";  // TIER:HOST preset per tier
    double tiered_ram_gb = 64.0;
    ExpertPlacement tiered_placement = ExpertPlacement::Layer;
};

RateSchedule perturb_schedule(const RateSchedule& nominal, const std::string& kind, double value) {
    RateSchedule out;
    if (kind == "level" || kind == "peak") {
        out = nominal;
        double peak = 0.0;
        for (const auto& phase : nominal.phases) peak = std::max(peak, phase.first);
        for (auto& phase : out.phases)
            if (kind == "level" || phase.first >= peak) phase.first *= value;
    } else if (kind == "shift") {
        // rate(t) = nominal rate at t - value, one full period.
        const double period = nominal.period();
        double t = std::fmod(-value, period);
        if (t < 0.0) t += period;
        for (double left = period; left > 1e-9;) {
            const auto point = nominal.at(t);
            const double length = std::min(point.left_s, left);
            if (length > 1e-9) out.phases.emplace_back(point.rate, length);
            left -= length;
            t = std::fmod(t + length, period);
        }
    } else {
        throw std::invalid_argument("unknown --eval-perturb kind " + kind);
    }
    return out;
}

std::map<std::string, Config> make_configs() {
    std::map<std::string, Config> c;
    c["small_energy"] = Config{"Small-scale energy optimisation (quick validation)",
                               "static", 200, 100, "energy", 2, 2, 1, 64, 64, 5000, 0.0, 42};
    c["medium_energy"] = Config{"Medium-scale energy optimisation",
                                "static", 500, 300, "energy", 3, 3, 2, 128, 64, 10000, 0.0, 42};
    c["medium_balanced"] = Config{"Medium-scale balanced objective",
                                  "static", 500, 300, "balanced", 3, 3, 2, 128, 64, 10000, 0.0, 42};
    c["medium_quality"] = Config{"Medium-scale quality objective",
                                 "static", 500, 300, "quality", 3, 3, 2, 128, 64, 10000, 0.0, 42};
    c["medium_latency"] = Config{"Medium-scale latency objective",
                                 "static", 500, 300, "latency", 3, 3, 2, 128, 64, 10000, 0.0, 42};
    c["night_batched_energy"] = Config{"[batched] energy objective, deep training",
                                       "batched", 600, 300, "energy", 4, 4, 2, 128, 128, 20000, 0.0, 42};
    c["night_batched_balanced"] = Config{"[batched] balanced objective",
                                         "batched", 600, 300, "balanced", 4, 4, 2, 128, 128, 20000, 0.0, 42};
    c["night_batched_quality"] = Config{"[batched] quality objective",
                                        "batched", 600, 300, "quality", 4, 4, 2, 128, 128, 20000, 0.0, 42};
    c["night_batched_latency"] = Config{"[batched] latency objective",
                                        "batched", 600, 300, "latency", 4, 4, 2, 128, 128, 20000, 0.0, 42};
    Config routing{"[batched] fixed small LLM, shared workload, 3 s response target",
                   "batched", 150, 150, "energy"};
    routing.fixed_small_latency_target = 3.0;
    c["fixed_small_routing_light"] = routing;
    routing.mean_interarrival = 0.2;
    c["fixed_small_routing_moderate"] = routing;
    routing.mean_interarrival = 0.08;
    c["fixed_small_routing_heavy"] = routing;

    // Stress tests in which the response target binds. The fleet saturates
    // near 500 requests/s, so the high-load configs use 10 s streams and
    // fewer (but longer) training episodes.
    Config stress = routing;
    stress.description = "[batched] fixed small LLM, 12.5 requests/s, tight 1 s response target";
    stress.fixed_small_latency_target = 1.0;
    c["fixed_small_routing_tight"] = stress;
    stress = routing;
    stress.description = "[batched] fixed small LLM, 12.5 requests/s mean in 8x MMPP bursts, 3 s target";
    stress.n_prompts = 600;
    stress.bursts = BurstProfile{8.0, 0.1, 2.0};
    c["fixed_small_routing_bursty"] = stress;
    stress.description = "[batched] fixed small LLM, 12.5 requests/s mean in 8x MMPP bursts, 1 s target";
    stress.fixed_small_latency_target = 1.0;
    c["fixed_small_routing_bursty_tight"] = stress;
    stress = routing;
    stress.description = "[batched] fixed small LLM, 400 requests/s (80% of fleet capacity), 3 s target";
    stress.mean_interarrival = 1.0 / 400.0;
    stress.n_prompts = 4000;
    stress.episodes = 50;
    c["fixed_small_routing_high"] = stress;
    stress.description = "[batched] fixed small LLM, 500 requests/s (fleet capacity), 3 s target";
    stress.mean_interarrival = 1.0 / 500.0;
    stress.n_prompts = 5000;
    c["fixed_small_routing_saturation"] = stress;

    // Tiered memory: one MoE model on every node, experts spread over VRAM / RAM / SSD
    // (parameters measured on llama.cpp runs, see experiments/tiered/RESULTS.md). The
    // response target is 10 s: a request is about 100 tokens at 20 to 190 tokens/s.
    Config tiered{"[batched] tiered memory: Qwen3-30B-A3B experts in VRAM / RAM, 10 s target",
                  "batched", 530, 40, "energy"};
    tiered.fixed_small_latency_target = 10.0;
    tiered.tiered_model = "qwen3-30b-a3b";
    tiered.mean_interarrival = 0.25;
    c["tiered_qwen3_routing"] = tiered;
    tiered.description = "[batched] tiered memory: gpt-oss-120b experts in VRAM / RAM (63 GB model), 10 s target";
    tiered.tiered_model = "gpt-oss-120b";
    c["tiered_gptoss120b_routing"] = tiered;

    Config joint = routing;
    joint.description = "[batched] joint model + GPU routing (3 LLMs), 3 s target, quality floor 0.6";
    joint.joint = true;
    c["joint_routing"] = joint;
    return c;
}

void list_configs(const std::map<std::string, Config>& configs) {
    std::printf("\nAvailable benchmark configs:\n\n");
    for (const auto& kv : configs) {
        std::printf("  %-24s %s\n", kv.first.c_str(), kv.second.description.c_str());
    }
    std::printf("\n");
}

json curve_to_json(const TrainingCurve& c) {
    json j;
    j["episode"] = c.episode;
    j["mean_reward"] = c.mean_reward;
    j["system_energy"] = c.system_energy;
    j["mean_quality"] = c.mean_quality;
    j["epsilon"] = c.epsilon;
    return j;
}

enum class RoutingVariant { legacy, live, masked, penalized };

const std::map<std::string, RoutingVariant> routing_variants = {
    {"legacy", RoutingVariant::legacy}, {"live", RoutingVariant::live},
    {"masked", RoutingVariant::masked}, {"penalized", RoutingVariant::penalized},
};

struct Evaluation {
    AggregatedMetrics metrics;
    double deadline_miss_rate = 0.0;
    double wake_energy = 0.0;
    double quality_violation_rate = 0.0;
    std::map<std::string, double> model_share;
    json trace;
    json phases;  // per rate-schedule phase (non-stationary load only)
    json extra;   // allocator-specific report fields
};

void append_curve(TrainingCurve& into, const TrainingCurve& part, int offset) {
    for (size_t i = 0; i < part.episode.size(); ++i) {
        into.episode.push_back(part.episode[i] + offset);
        into.mean_reward.push_back(part.mean_reward[i]);
        into.total_energy.push_back(part.total_energy[i]);
        into.system_energy.push_back(part.system_energy[i]);
        into.mean_quality.push_back(part.mean_quality[i]);
        into.epsilon.push_back(part.epsilon[i]);
    }
}

std::string run_benchmark(const std::string& name, Config cfg,
                          const std::string& outdir, const std::string& routing_name,
                          int evaluation_streams, std::optional<uint64_t> training_seed,
                          bool record_trace) {
    const uint64_t first_evaluation_seed = cfg.seed + 9999;
    if (training_seed) cfg.seed = *training_seed;
    std::printf("\n============================================================\n");
    std::printf("  BENCHMARK: %s\n  %s\n", name.c_str(), cfg.description.c_str());
    std::printf("  %d episodes x %d prompts, GPUs=(%d+%d+%d), objective=%s, engine=%s\n",
                cfg.episodes, cfg.n_prompts, cfg.n_small, cfg.n_medium, cfg.n_large,
                cfg.objective.c_str(), cfg.engine.c_str());
    std::printf("============================================================\n\n");

    // LLM_DUMP_EVAL_STREAMS=DIR: write the evaluation prompts of the nominal
    // and of every --eval-perturb load as DIR/<load>_<stream>.csv and return
    // without training or evaluating (tools/fluid_bound.py reads them).
    if (const char* dump = std::getenv("LLM_DUMP_EVAL_STREAMS")) {
        std::vector<std::pair<std::string, std::optional<RateSchedule>>> loads{{"nominal", std::nullopt}};
        if (workload().schedule)
            for (const auto& [kind, value] : cfg.eval_perturb) {
                char key[64];
                std::snprintf(key, sizeof key, "%s:%g", kind.c_str(), value);
                loads.emplace_back(key, perturb_schedule(*workload().schedule, kind, value));
            }
        std::filesystem::create_directories(dump);
        for (const auto& [key, arrivals] : loads) {
            workload().arrival_schedule = arrivals;
            for (int stream = 0; stream < evaluation_streams; ++stream) {
                PromptGenerator gen(0.5, 0.2, cfg.mean_interarrival, 256, first_evaluation_seed + stream, cfg.bursts);
                const auto prompts = gen.generate(cfg.n_prompts);
                std::ofstream f(std::string(dump) + "/" + key + "_" + std::to_string(stream) + ".csv");
                f << "arrival_time,input_tokens,difficulty\n";
                char line[96];
                for (const auto& p : prompts) {
                    std::snprintf(line, sizeof line, "%.17g,%d,%.17g\n", p.arrival_time, p.input_tokens, p.difficulty);
                    f << line;
                }
            }
        }
        workload().arrival_schedule.reset();
        std::printf("wrote %zu loads x %d evaluation streams to %s\n", loads.size(), evaluation_streams, dump);
        return {};
    }

    RewardWeights weights = RewardWeights::profile(cfg.objective);
    if (cfg.min_quality) weights.min_quality = *cfg.min_quality;
    if (cfg.objective == "slo") {
        if (cfg.fixed_small_latency_target <= 0.0)
            throw std::invalid_argument("the slo objective needs a config with a response target");
        constexpr double joule_per_mwh = 3.6;
        weights.deadline_s = cfg.fixed_small_latency_target;
        weights.deadline_miss_penalty = cfg.miss_penalty_mwh * joule_per_mwh;
        weights.min_quality_penalty = cfg.quality_penalty_mwh * joule_per_mwh;
        // With one fixed model the answer quality is not a decision.
        if (!cfg.joint) weights.min_quality = 0.0;
    }
    std::vector<LLM> llm_pool = default_llm_pool();
    const bool fixed_routing = cfg.fixed_small_latency_target > 0.0;
    const auto variant = routing_variants.at(routing_name);
    if (!cfg.tiered_model.empty()) {
        // Hosts first: create_gpu_pool reads them wherever the fleet is built.
        std::stringstream spec(cfg.tiered_hosts);
        for (std::string item; std::getline(spec, item, ',');) {
            const auto colon = item.find(':');
            if (colon == std::string::npos) throw std::invalid_argument("--tiered-hosts needs TIER:HOST items");
            const std::string tier_name = item.substr(0, colon);
            const Size tier = tier_name == "SMALL" ? Size::SMALL : tier_name == "MEDIUM" ? Size::MEDIUM : Size::LARGE;
            HostSpec host = host_preset(item.substr(colon + 1), tier);
            if (host.ram_gb > 0.0) host.ram_gb = cfg.tiered_ram_gb;
            host.placement = cfg.tiered_placement;
            workload().tier_hosts[size_value(tier) - 1] = host;
        }
        llm_pool = {moe_model_preset(cfg.tiered_model)};
    } else if (fixed_routing && !cfg.joint) {
        std::erase_if(llm_pool, [](const LLM& model) { return model.size != Size::SMALL; });
    }
    std::stable_sort(llm_pool.begin(), llm_pool.end(), [](const LLM& a, const LLM& b) {
        return size_value(a.size) < size_value(b.size);
    });
    std::optional<FixedModelDqnRouting> routing;
    if (variant != RoutingVariant::legacy) {
        routing = FixedModelDqnRouting{llm_pool.front(), std::nullopt};
        if (variant != RoutingVariant::live) routing->deadline_s = cfg.fixed_small_latency_target;
        routing->require_free_slot = cfg.mask_free_slot;
        routing->hybrid_active_first = cfg.hybrid_actions;
        if (cfg.joint) routing->joint_models = llm_pool;
    }
    RewardWeights training_weights = weights;
    if (variant == RoutingVariant::penalized) {
        training_weights.deadline_s = cfg.fixed_small_latency_target;
        training_weights.deadline_miss_penalty = 100.0;
    }

    // The heuristics a meta-controller switches between (first = default arm).
    const double target_s = cfg.fixed_small_latency_target;
    const double floor_q = weights.min_quality;
    const bool joint = cfg.joint;
    auto meta_arms = [target_s, floor_q, joint]() {
        std::vector<std::unique_ptr<Allocator>> arms;
        if (joint) {
            arms.push_back(std::make_unique<ModelRuleAllocator>(ModelRule::adequate, GpuRule::earliest, target_s, floor_q));
            arms.push_back(std::make_unique<ModelRuleAllocator>(ModelRule::adequate, GpuRule::active_first, target_s, floor_q));
            arms.push_back(std::make_unique<ModelRuleAllocator>(ModelRule::middle, GpuRule::active_first, target_s, floor_q));
            arms.push_back(std::make_unique<ModelRuleAllocator>(ModelRule::middle, GpuRule::earliest, target_s, floor_q));
        } else {
            arms.push_back(std::make_unique<ActiveGpuFirstAllocator>(target_s));
            arms.push_back(std::make_unique<EarliestCompletionAllocator>());
            arms.push_back(std::make_unique<SpeedAwareLeastLoadedAllocator>());
        }
        return arms;
    };

    // Mean reward of the greedy policy on held-out validation streams.
    const std::optional<RateSchedule> nominal_schedule = workload().schedule;
    auto set_train_load = [&](size_t index) {
        if (cfg.train_perturb.empty()) return;
        const auto& [kind, value] = cfg.train_perturb[index % cfg.train_perturb.size()];
        workload().arrival_schedule = perturb_schedule(*nominal_schedule, kind, value);
    };
    auto validate = [&](Allocator& alloc) {
        double total = 0.0;
        for (int j = 0; j < cfg.validation_streams; ++j) {
            set_train_load(static_cast<size_t>(j));
            PromptGenerator gen(0.5, 0.2, cfg.mean_interarrival, 256, cfg.seed + 300000 + j, cfg.bursts);
            const auto prompts = gen.generate(cfg.n_prompts);
            workload().arrival_schedule.reset();
            std::vector<GPU> gpus = create_gpu_pool(cfg.n_small, cfg.n_medium, cfg.n_large);
            BatchedSimulator sim(gpus, llm_pool, BatchedConfig{weights});
            alloc.evaluation_mode = true;
            alloc.reset_for_episode();
            const auto results = sim.run(alloc, prompts, false);
            alloc.evaluation_mode = false;
            double sum = 0.0;
            for (const auto& job : results) sum += job.reward;
            total += sum / std::max<size_t>(1, results.size());
        }
        return total / cfg.validation_streams;
    };
    json checkpoints;
    // Trains `episodes` episodes in chunks of select_every, scoring each
    // checkpoint and restoring the best one at the end.
    auto train_selected = [&](Allocator& alloc, int episodes, int offset, int total, uint64_t seed,
                              const std::function<std::function<void()>()>& snapshot, const std::string& label) {
        TrainingCurve curve;
        const int chunk = cfg.select_every > 0 ? cfg.select_every : episodes;
        double best = -std::numeric_limits<double>::infinity();
        int best_episode = -1;
        std::function<void()> restore;
        json scores = json::array();
        for (int done = 0; done < episodes; done += chunk) {
            const int n = std::min(chunk, episodes - done);
            set_training_progress_window(offset + done, total);
            set_train_load(static_cast<size_t>(done / chunk));
            TrainingCurve part = train_learner(
                alloc, n, cfg.n_prompts, seed + done, cfg.n_small, cfg.n_medium, cfg.n_large,
                cfg.objective, true, cfg.engine, cfg.mean_interarrival, llm_pool, training_weights, cfg.bursts);
            workload().arrival_schedule.reset();
            append_curve(curve, part, done);
            if (cfg.select_every <= 0) continue;
            const double score = validate(alloc);
            scores.push_back({{"episode", offset + done + n}, {"validation_mean_reward", score}});
            std::printf("  %s checkpoint ep %d: validation reward %.3f%s\n", label.c_str(), offset + done + n,
                        score, score > best ? " (best)" : "");
            if (score > best) {
                best = score;
                best_episode = offset + done + n;
                restore = snapshot();
            }
        }
        set_training_progress_window(0, 0);
        if (restore) restore();
        if (cfg.select_every > 0)
            checkpoints[label] = {{"best_episode", best_episode}, {"best_validation_mean_reward", best},
                                  {"scores", scores}};
        return curve;
    };

    // --- Train learners ---
    std::vector<std::pair<std::string, std::unique_ptr<Allocator>>> learners;
    if (!fixed_routing) {
        learners.emplace_back("epsilon_greedy",
            std::make_unique<EpsilonGreedyAllocator>(0.15, 0.999, 5, cfg.seed));
        learners.emplace_back("q_learning",
            std::make_unique<QLearningAllocator>(0.1, 0.95, 0.2, 0.998, 0.01, 5, 4, 3, cfg.beta_d, cfg.seed));
    }
    auto dqn = std::make_unique<DQNAllocator>(0.3, 0.995, 0.01, 0.95, 1e-3, cfg.dqn_batch_size,
                                              cfg.dqn_replay_size, 50, cfg.dqn_hidden, cfg.beta_d,
                                              cfg.seed, routing);
    dqn->set_extensions(cfg.dqn_ext);
    dqn->set_gpu_features(cfg.gpu_features);
    if (cfg.explore_agf > 0.0) dqn->set_explore_agf(cfg.explore_agf);
    if (cfg.epsilon_min) dqn->set_epsilon_min(*cfg.epsilon_min);
    DQNAllocator* const dqn_learner = dqn.get();
    learners.emplace_back("dqn", std::move(dqn));
    MetaSwitchAllocator* meta_learner = nullptr;
    if (cfg.meta) {
        auto meta = std::make_unique<MetaSwitchAllocator>(meta_arms, cfg.meta_options, cfg.seed);
        meta_learner = meta.get();
        learners.emplace_back("meta", std::move(meta));
    }
    MpcAllocator* mpc_learner = nullptr;
    if (cfg.run_mpc) {
        if (!fixed_routing || cfg.engine != "batched")
            throw std::invalid_argument("--learners mpc needs a fixed-routing config on the batched engine");
        auto mpc = std::make_unique<MpcAllocator>(meta_arms, cfg.mpc_options, cfg.seed);
        mpc_learner = mpc.get();
        learners.emplace_back("mpc", std::move(mpc));
    }
    auto dqn_snapshot = [dqn_learner]() -> std::function<void()> {
        return [weights = dqn_learner->weights(), dqn_learner] { dqn_learner->set_weights(weights); };
    };

    json training_curves;
    for (auto& lr : learners) {
        if (lr.first == "dqn" && !cfg.run_dqn) continue;
        if (lr.first == "meta" && !cfg.run_meta) continue;
        if (lr.first == "mpc") continue;  // plans; nothing to train
        if (lr.first == "dqn" && cfg.teacher_episodes > 0) {
            // Offline phase: the heuristic acts and the DQN learns from its
            // decisions with the CQL term; then online fine-tuning from a
            // small exploration rate. The episode budget stays cfg.episodes.
            const double target = cfg.fixed_small_latency_target;
            std::unique_ptr<Allocator> teacher;
            if (cfg.joint)
                teacher = std::make_unique<ModelRuleAllocator>(ModelRule::adequate, GpuRule::active_first,
                                                               target, weights.min_quality);
            else
                teacher = std::make_unique<ActiveGpuFirstAllocator>(target);
            std::printf("  Training dqn from %s for %d episodes...\n", teacher->name().c_str(),
                        cfg.teacher_episodes);
            set_training_progress_window(0, cfg.episodes);
            dqn_learner->set_teacher(teacher.get());
            TrainingCurve offline = train_learner(
                *dqn_learner, cfg.teacher_episodes, cfg.n_prompts, cfg.seed + 100000,
                cfg.n_small, cfg.n_medium, cfg.n_large, cfg.objective, true, cfg.engine,
                cfg.mean_interarrival, llm_pool, training_weights, cfg.bursts);
            dqn_learner->set_teacher(nullptr);
            dqn_learner->set_epsilon(0.05);
            std::printf("  Fine-tuning dqn online...\n");
            TrainingCurve online = train_selected(*dqn_learner, cfg.episodes - cfg.teacher_episodes,
                                                  cfg.teacher_episodes, cfg.episodes, cfg.seed, dqn_snapshot, "dqn");
            training_curves["dqn_teacher"] = curve_to_json(offline);
            training_curves["dqn"] = curve_to_json(online);
            continue;
        }
        if (lr.first == "dqn" && fixed_routing) {
            std::printf("  Training dqn...\n");
            training_curves["dqn"] = curve_to_json(
                train_selected(*dqn_learner, cfg.episodes, 0, cfg.episodes, cfg.seed, dqn_snapshot, "dqn"));
            continue;
        }
        if (lr.first == "meta") {
            std::printf("  Training meta-controller over");
            for (const auto& arm : meta_learner->arm_names()) std::printf(" %s", arm.c_str());
            std::printf(" for %d episodes...\n", cfg.meta_episodes);
            auto meta_snapshot = [meta_learner]() -> std::function<void()> {
                return [table = meta_learner->table(), meta_learner] { meta_learner->set_table(table); };
            };
            training_curves["meta"] = curve_to_json(train_selected(
                *meta_learner, cfg.meta_episodes, 0, cfg.meta_episodes, cfg.seed + 200000, meta_snapshot, "meta"));
            continue;
        }
        std::printf("  Training %s...\n", lr.first.c_str());
        TrainingCurve curve = train_learner(
            *lr.second, cfg.episodes, cfg.n_prompts, cfg.seed,
            cfg.n_small, cfg.n_medium, cfg.n_large, cfg.objective, true, cfg.engine,
            cfg.mean_interarrival, llm_pool, training_weights, cfg.bursts);
        training_curves[lr.first] = curve_to_json(curve);
    }

    // Clairvoyant scheduled switch (an achievable reference for the
    // meta-controller): per schedule phase the best arm, with a common lead
    // time, found by coordinate descent on the validation streams.
    json switch_oracle;
    if (cfg.meta && cfg.run_switch && workload().schedule) {
        const size_t n_phases = workload().schedule->phases.size();
        const int k = meta_learner->n_arms();
        std::vector<int> best_map;
        double best_lead = 0.0, best_score = -std::numeric_limits<double>::infinity();
        std::string switch_search = "coordinate_descent";
        for (double lead : cfg.switch_leads) {
            auto score_of = [&](const std::vector<int>& map) {
                ScheduledSwitchAllocator candidate(meta_arms, map, lead);
                return validate(candidate);
            };
            std::vector<int> map(n_phases, 0);
            double score = -std::numeric_limits<double>::infinity();
            if (std::pow(k, n_phases) <= 32.0) {
                // Few maps: try them all.
                std::vector<int> trial(n_phases, 0);
                while (true) {
                    if (const double v = score_of(trial); v > score) score = v, map = trial;
                    size_t p = 0;
                    while (p < n_phases && ++trial[p] == k) trial[p++] = 0;
                    if (p == n_phases) break;
                }
                switch_search = "exhaustive";
            }
            for (int a = 0; a < k && switch_search != "exhaustive"; ++a) {
                std::vector<int> uniform(n_phases, a);
                if (const double v = score_of(uniform); v > score) score = v, map = uniform;
            }
            for (int pass = 0; pass < 2 && switch_search != "exhaustive"; ++pass) {
                bool improved = false;
                for (size_t p = 0; p < n_phases; ++p) {
                    for (int a = 0; a < k; ++a) {
                        if (a == map[p]) continue;
                        auto trial = map;
                        trial[p] = a;
                        if (const double v = score_of(trial); v > score) score = v, map = trial, improved = true;
                    }
                }
                if (!improved) break;
            }
            std::printf("  switch_oracle lead %.0f s: validation reward %.3f\n", lead, score);
            if (score > best_score) best_score = score, best_map = map, best_lead = lead;
        }
        switch_oracle = {{"lead_s", best_lead}, {"validation_mean_reward", best_score},
                         {"search", switch_search}, {"validation_streams", cfg.validation_streams},
                         {"leads_tried", cfg.switch_leads},
                         {"phase_arm", json::array()}};
        for (int a : best_map) switch_oracle["phase_arm"].push_back(meta_learner->arm_names()[a]);
        learners.emplace_back("switch_oracle",
                              std::make_unique<ScheduledSwitchAllocator>(meta_arms, best_map, best_lead));
    }

    // --- Final evaluation ---
    std::printf("\n  Final evaluation...\n");
    auto make_sim_eval = [&](Allocator& alloc, const std::vector<Prompt>& eval_prompts) -> Evaluation {
        std::vector<GPU> gpus = create_gpu_pool(cfg.n_small, cfg.n_medium, cfg.n_large);
        if (cfg.engine == "batched") {
            BatchedConfig sim_config{weights};
            sim_config.record_wake_events = record_trace;
            BatchedSimulator sim(gpus, llm_pool, sim_config);
            auto results = sim.run(alloc, eval_prompts, false);
            auto on_time = std::count_if(results.begin(), results.end(), [&](const JobResult& job) {
                return job.latency <= cfg.fixed_small_latency_target;
            });
            Evaluation evaluation{aggregate(alloc.name(), results, sim.total_idle_energy, sim.dropped, &gpus),
                                  1.0 - static_cast<double>(on_time) / eval_prompts.size(), sim.wake_energy};
            if (const auto& schedule = workload().schedule; schedule && !results.empty()) {
                const size_t n_phases = schedule->phases.size();
                std::vector<double> count(n_phases), energy(n_phases), cost(n_phases), late(n_phases),
                    below(n_phases);
                for (const auto& job : results) {
                    if (job.prompt.phase < 0) continue;
                    const auto i = static_cast<size_t>(job.prompt.phase);
                    count[i] += 1.0;
                    energy[i] += job.energy;
                    cost[i] -= job.reward;
                    late[i] += job.latency > cfg.fixed_small_latency_target;
                    below[i] += cfg.joint && job.quality < weights.min_quality;
                }
                evaluation.phases = json::array();
                for (size_t i = 0; i < n_phases; ++i) {
                    const double n = std::max(1.0, count[i]);
                    evaluation.phases.push_back({{"phase", i}, {"rate", schedule->phases[i].first},
                        {"n_jobs", count[i]}, {"energy_per_request_mwh", energy[i] / n / 3.6},
                        {"slo_cost_per_request_mwh", cost[i] / n / 3.6},
                        {"deadline_miss_rate", late[i] / n}, {"quality_violation_rate", below[i] / n}});
                }
            }
            if (cfg.joint && !results.empty()) {
                const auto below_floor = std::count_if(results.begin(), results.end(), [&](const JobResult& job) {
                    return job.quality < weights.min_quality;
                });
                evaluation.quality_violation_rate = static_cast<double>(below_floor) / results.size();
                for (const auto& job : results) evaluation.model_share[job.llm.name] += 1.0 / results.size();
            }
            if (auto* meta = dynamic_cast<MetaSwitchAllocator*>(&alloc)) {
                const auto usage = meta->arm_usage();
                for (size_t a = 0; a < usage.size(); ++a)
                    evaluation.extra["arm_usage"][meta->arm_names()[a]] = usage[a];
            }
            if (record_trace) {
                auto& trace = evaluation.trace;
                trace["energy_j"] = {{"active", sim.active_energy}, {"idle_and_waking", sim.idle_energy},
                                     {"sleep", sim.sleep_energy}, {"wake", sim.wake_energy}};
                trace["wake_events"] = json::array();
                for (const auto& wake : sim.wake_events)
                    trace["wake_events"].push_back({{"gpu_id", wake.gpu_id}, {"start_s", wake.start_time},
                                                    {"ready_at_s", wake.ready_at}, {"energy_j", wake.energy}});
                trace["requests"] = json::array();
                for (const auto& job : results)
                    trace["requests"].push_back({{"id", job.prompt.id}, {"gpu_id", job.gpu.id},
                                                 {"arrival_s", job.prompt.arrival_time},
                                                 {"latency_s", job.latency}});
            }
            return evaluation;
        }
        SimulatorConfig scfg;
        scfg.n_prompts = cfg.n_prompts;
        scfg.reward_weights = weights;
        Simulator sim(gpus, llm_pool, scfg);
        auto results = sim.run(alloc, eval_prompts, false);
        return {aggregate(alloc.name(), results, sim.total_idle_energy, sim.dropped, &gpus), 0.0, 0.0};
    };

    std::vector<std::unique_ptr<Allocator>> heuristics;
    if (cfg.joint) {
        const double target = cfg.fixed_small_latency_target;
        heuristics.push_back(std::make_unique<ModelRuleAllocator>(ModelRule::smallest, GpuRule::active_first,
                                                                  target, weights.min_quality));
        heuristics.push_back(std::make_unique<ModelRuleAllocator>(ModelRule::middle, GpuRule::active_first,
                                                                  target, weights.min_quality));
        heuristics.push_back(std::make_unique<ModelRuleAllocator>(ModelRule::largest, GpuRule::active_first,
                                                                  target, weights.min_quality));
        heuristics.push_back(std::make_unique<ModelRuleAllocator>(ModelRule::adequate, GpuRule::active_first,
                                                                  target, weights.min_quality));
        heuristics.push_back(std::make_unique<ModelRuleAllocator>(ModelRule::adequate, GpuRule::earliest,
                                                                  target, weights.min_quality));
        heuristics.push_back(std::make_unique<ModelRuleAllocator>(ModelRule::adequate, GpuRule::adaptive,
                                                                  target, weights.min_quality));
        if (cfg.meta)  // the meta-controller's fourth arm, so the per-phase oracle covers it
            heuristics.push_back(std::make_unique<ModelRuleAllocator>(ModelRule::middle, GpuRule::earliest,
                                                                      target, weights.min_quality));
    } else if (fixed_routing) {
        heuristics.push_back(std::make_unique<LeastLoadedAllocator>(true));
        heuristics.push_back(std::make_unique<SpeedAwareLeastLoadedAllocator>());
        heuristics.push_back(std::make_unique<ActiveGpuFirstAllocator>(cfg.fixed_small_latency_target));
        heuristics.push_back(std::make_unique<EarliestCompletionAllocator>());
        heuristics.push_back(std::make_unique<ModelRuleAllocator>(ModelRule::smallest, GpuRule::adaptive,
                                                                  cfg.fixed_small_latency_target, 0.0));
        if (cfg.split_rules) {
            const int parts = std::max(1, static_cast<int>(std::lround(workload().fleet_scale)));
            heuristics.push_back(std::make_unique<SplitAllocator>(
                std::make_unique<ActiveGpuFirstAllocator>(cfg.fixed_small_latency_target), parts));
            heuristics.push_back(std::make_unique<SplitAllocator>(std::make_unique<EarliestCompletionAllocator>(), parts));
        }
    } else {
        heuristics = all_heuristic_allocators(cfg.seed);
    }
    // Validation reward of every heuristic on the learners' validation
    // streams: a safe controller falls back to the best of them when the
    // learner's validation reward is lower (evaluated afterwards from these).
    json heuristic_validation;
    if (fixed_routing && cfg.meta && cfg.select_every > 0)
        for (auto& h : heuristics) heuristic_validation[h->name()] = validate(*h);
    auto to_json = [&](const Evaluation& evaluation) {
        const auto& m = evaluation.metrics;
        double util_sum = 0.0;
        for (const auto& kv : m.gpu_utilisation) util_sum += kv.second;
        double util_avg = util_sum / std::max<size_t>(1, m.gpu_utilisation.size());
        json row = {
            {"allocator", m.allocator_name}, {"n_jobs", m.n_jobs},
            {"mean_reward", m.mean_reward}, {"total_reward", m.total_reward},
            {"mean_latency", m.mean_latency}, {"p95_latency", m.p95_latency},
            {"total_energy", m.total_energy}, {"idle_energy", m.idle_energy},
            {"system_energy", m.system_energy}, {"mean_quality", m.mean_quality},
            {"gpu_utilisation_avg", util_avg},
            {"n_gpus", m.gpu_utilisation.size()}, {"dropped", m.dropped},
        };
        if (fixed_routing) {
            row["energy_per_request_j"] = m.n_jobs > 0
                ? json(m.system_energy / m.n_jobs) : json(nullptr);
            row["deadline_miss_rate"] = evaluation.deadline_miss_rate;
            row["wake_energy_j"] = evaluation.wake_energy;
            row["energy_per_request_mwh"] = m.n_jobs > 0
                ? json(m.system_energy / m.n_jobs / 3.6) : json(nullptr);
            row["slo_cost_per_request_mwh"] = -m.mean_reward / 3.6;  // = energy only unless objective slo
        }
        if (!evaluation.phases.is_null()) row["phases"] = evaluation.phases;
        if (evaluation.extra.is_object())
            for (const auto& [key, value] : evaluation.extra.items()) row[key] = value;
        if (cfg.joint) {
            row["quality_violation_rate"] = evaluation.quality_violation_rate;
            row["model_share"] = evaluation.model_share;
        }
        return row;
    };

    json result;
    result["config_name"] = name;
    result["seed"] = cfg.seed;
    result["training_curves"] = training_curves;
    if (fixed_routing) {
        result["fixed_model"] = cfg.joint ? "joint" : llm_pool.front().name;
        if (cfg.joint) {
            result["joint_models"] = json::array();
            for (const auto& model : llm_pool) result["joint_models"].push_back(model.name);
            result["min_quality"] = weights.min_quality;
            result["reward_weights"] = {{"energy_per_j", weights.energy}, {"latency_per_s", weights.latency},
                                        {"quality_loss", weights.quality_loss},
                                        {"min_quality_penalty", weights.min_quality_penalty}};
        }
        result["latency_target_s"] = cfg.fixed_small_latency_target;
        result["mean_interarrival_s"] = cfg.mean_interarrival;
        result["requests_per_stream"] = cfg.n_prompts;
        result["beta_d"] = cfg.beta_d;
        result["mask_free_slot"] = cfg.mask_free_slot;
        result["hybrid_actions"] = cfg.hybrid_actions;
        if (cfg.bursts)
            result["bursts"] = {{"process", "MMPP-2"}, {"peak_factor", cfg.bursts->peak_factor},
                                {"burst_fraction", cfg.bursts->burst_fraction},
                                {"mean_burst_s", cfg.bursts->mean_burst_s}};
        result["physics"] = {{"wake_scale", physics().wake_scale}, {"sleep_timeout_s", physics().sleep_timeout},
                             {"batch_slowdown", physics().batch_slowdown}};
        result["credit"] = {{"decision_service", credit_options().decision_service},
                            {"request_energy", credit_options().request_energy}};
        result["gpu_features"] = cfg.gpu_features;
        result["objective"] = cfg.objective;
        if (cfg.objective == "slo")
            result["slo"] = {{"deadline_s", weights.deadline_s}, {"miss_penalty_mwh", cfg.miss_penalty_mwh},
                             {"quality_floor", weights.min_quality},
                             {"quality_penalty_mwh_per_unit", cfg.quality_penalty_mwh}};
        if (const auto& schedule = workload().schedule) {
            result["rate_schedule"] = json::array();
            for (const auto& phase : schedule->phases)
                result["rate_schedule"].push_back({{"rate", phase.first}, {"seconds", phase.second}});
            result["rate_schedule_mean"] = schedule->mean_rate();
        }
        result["fleet_scale"] = workload().fleet_scale;
        result["learners"] = {{"dqn", cfg.run_dqn}, {"meta", cfg.run_meta && cfg.meta},
                              {"switch", cfg.run_switch && cfg.meta}, {"mpc", cfg.run_mpc}};
        result["fleet"] = {{"small", cfg.n_small}, {"medium", cfg.n_medium}, {"large", cfg.n_large}};
        result["exploration"] = {{"explore_agf", cfg.explore_agf},
                                 {"epsilon_min", cfg.epsilon_min.value_or(0.01)}};
        result["evaluation_seed"] = first_evaluation_seed;
        if (cfg.meta) {
            const auto& o = cfg.meta_options;
            result["meta"] = {{"arms", meta_learner->arm_names()}, {"episodes", cfg.meta_episodes},
                              {"period_s", o.period_s}, {"beta_per_s", o.beta},
                              {"epsilon", o.epsilon}, {"epsilon_decay", o.epsilon_decay},
                              {"epsilon_min", o.epsilon_min}, {"min_alpha", o.min_alpha},
                              {"state", "rate 2 s (6 bins) x rate 20 s (5 bins) x awake share (3 bins)"}};
            json policy = json::array();
            const auto table = meta_learner->table();
            const int k = meta_learner->n_arms();
            for (int state = 0; state < MetaSwitchAllocator::kStates; ++state) {
                uint64_t visits = 0;
                for (int a = 0; a < k; ++a) visits += table.visits[static_cast<size_t>(state) * k + a];
                if (visits == 0) continue;
                json q = json::object();
                for (int a = 0; a < k; ++a)
                    if (table.visits[static_cast<size_t>(state) * k + a])
                        q[meta_learner->arm_names()[a]] = table.q[static_cast<size_t>(state) * k + a];
                policy.push_back({{"state", state}, {"visits", visits},
                                  {"greedy", meta_learner->arm_names()[meta_learner->greedy_arm(state)]},
                                  {"q", q}});
            }
            result["meta"]["policy"] = policy;
            result["meta"]["forecast_s"] = o.forecast_s;
            result["meta"]["forecast_shift_s"] = o.forecast_shift_s;
            result["meta"]["forecast_noise"] = o.forecast_noise;
            if (!switch_oracle.is_null()) result["switch_oracle"] = switch_oracle;
            if (!heuristic_validation.is_null()) result["heuristic_validation"] = heuristic_validation;
            if (!cfg.train_perturb.empty()) {
                result["train_perturb"] = json::array();
                for (const auto& [kind, value] : cfg.train_perturb) result["train_perturb"].push_back({kind, value});
            }
        }
        if (cfg.select_every > 0)
            result["checkpoint_selection"] = {{"every_episodes", cfg.select_every},
                                              {"validation_streams", cfg.validation_streams},
                                              {"learners", checkpoints}};
        const auto& ext = cfg.dqn_ext;
        result["dqn_extensions"] = {{"dueling", ext.dueling}, {"n_step", ext.n_step},
                                    {"prioritized", ext.prioritized}, {"quantiles", ext.quantiles},
                                    {"cql_alpha", ext.cql_alpha}, {"teacher_episodes", cfg.teacher_episodes},
                                    {"teacher_matched", dqn_learner->teacher_matched()},
                                    {"teacher_unmatched", dqn_learner->teacher_unmatched()}};
        result["base_decode_tokens_per_s"] = llm_pool.front().base_speed;
        {
            // Single-stream speed on the first node of the fleet that can serve the model.
            const auto nodes = create_gpu_pool(cfg.n_small, cfg.n_medium, cfg.n_large);
            const auto it = std::find_if(nodes.rbegin(), nodes.rend(),
                                         [&](const GPU& g) { return llm_pool.front().fits_on(g); });
            result["large_gpu_single_stream_tokens_per_s"] =
                it == nodes.rend() ? 0.0 : batch_tokens_per_sec(llm_pool.front(), *it, 1);
        }
        if (!cfg.tiered_model.empty()) {
            json tiered = {{"model", cfg.tiered_model}, {"hosts", cfg.tiered_hosts}, {"ram_gb", cfg.tiered_ram_gb},
                           {"placement", cfg.tiered_placement == ExpertPlacement::Hot ? "hot" : "layer"},
                           {"nodes", json::array()}};
            for (const GPU& g : create_gpu_pool(cfg.n_small, cfg.n_medium, cfg.n_large)) {
                json node = {{"id", g.id}, {"tier", size_name(g.vram)}, {"fits", llm_pool.front().fits_on(g)}};
                if (node["fits"]) {
                    const Placement pl = place_moe(llm_pool.front(), g);
                    node["f_vram"] = pl.f_vram; node["f_ram"] = pl.f_ram; node["f_ssd"] = pl.f_ssd;
                    node["slots"] = pl.slots;
                    node["tokens_per_s_b1"] = 1.0 / tiered_step_seconds(llm_pool.front(), g, 1);
                    node["idle_w"] = g.idle_power();
                }
                tiered["nodes"].push_back(node);
            }
            result["tiered"] = tiered;
        }
        result["dqn_routing"] = routing_name;
        result["deadline_miss_penalty"] = training_weights.deadline_miss_penalty;
        result["evaluation_streams"] = json::array();
    }

    // primary: the nominal evaluation (final_metrics, evaluation_streams);
    // otherwise the streams go to *streams_out (a perturbed load).
    auto evaluate = [&](json* streams_out, bool primary) {
    const auto evaluation_start = std::chrono::steady_clock::now();
    for (int stream = 0; stream < evaluation_streams; ++stream) {
        const auto seed = first_evaluation_seed + stream;
        PromptGenerator gen(0.5, 0.2, cfg.mean_interarrival, 256, seed, cfg.bursts);
        const auto prompts = gen.generate(cfg.n_prompts);
        std::vector<Evaluation> evaluations;
        for (auto& allocator : heuristics) evaluations.push_back(make_sim_eval(*allocator, prompts));
        for (auto& learner : learners) {
            if ((learner.first == "dqn" && !cfg.run_dqn) || (learner.first == "meta" && !cfg.run_meta)) continue;
            if (fixed_routing) {
                learner.second->evaluation_mode = true;
                learner.second->reset_for_episode();
            }
            evaluations.push_back(make_sim_eval(*learner.second, prompts));
        }
        std::stable_sort(evaluations.begin(), evaluations.end(), [](const auto& a, const auto& b) {
            return a.metrics.mean_reward > b.metrics.mean_reward;
        });
        json metrics = json::array();
        for (const auto& evaluation : evaluations) metrics.push_back(to_json(evaluation));
        if (stream == 0 && primary) result["final_metrics"] = metrics;
        if (fixed_routing) {
            json report = {{"seed", seed}, {"metrics", std::move(metrics)}};
            if (record_trace)
                for (const auto& evaluation : evaluations)
                    report["traces"][evaluation.metrics.allocator_name] = evaluation.trace;
            streams_out->push_back(std::move(report));
        }
        const double elapsed = std::chrono::duration<double>(std::chrono::steady_clock::now() -
                                                             evaluation_start).count();
        const double remaining = elapsed / (stream + 1) * (evaluation_streams - stream - 1);
        std::printf("PROGRESS phase=eval stream=%d/%d elapsed_s=%.1f eta_s=%.1f\n",
                    stream + 1, evaluation_streams, elapsed, remaining);
        std::fflush(stdout);
    }
    };
    evaluate(fixed_routing ? &result["evaluation_streams"] : nullptr, true);
    if (!cfg.eval_perturb.empty()) {
        const RateSchedule nominal = *workload().schedule;
        for (const auto& [kind, value] : cfg.eval_perturb) {
            const RateSchedule arrivals = perturb_schedule(nominal, kind, value);
            char key[64];
            std::snprintf(key, sizeof key, "%s:%g", kind.c_str(), value);
            json entry = {{"kind", kind}, {"value", value}, {"rate_schedule", json::array()},
                          {"evaluation_streams", json::array()}};
            for (const auto& [rate, seconds] : arrivals.phases)
                entry["rate_schedule"].push_back({{"rate", rate}, {"seconds", seconds}});
            result["perturbed"][key] = std::move(entry);
            std::printf("Evaluating under perturbed load %s...\n", key);
            workload().arrival_schedule = arrivals;
            evaluate(&result["perturbed"][key]["evaluation_streams"], false);
            workload().arrival_schedule.reset();
        }
    }

    if (mpc_learner) {
        const auto& o = mpc_learner->options();
        json usage = json::object();
        const auto names = mpc_learner->arm_names();
        for (size_t i = 0; i < names.size(); ++i) usage[names[i]] = mpc_learner->arm_decisions()[i];
        result["mpc"] = {{"arms", names}, {"period_s", o.period_s}, {"horizon_s", o.horizon_s},
                         {"tail_s", o.tail_s}, {"samples", o.samples}, {"forecast", o.forecast},
                         {"level_spread", o.level_spread}, {"shifts_s", o.shifts_s}, {"risk", o.risk}, {"drain_s", o.drain_s},
                         {"warm_levels", o.warm_levels}, {"warm_decisions", mpc_learner->warm_decisions()},
                         {"decisions", usage}, {"switches", mpc_learner->switches()},
                         {"planning_seconds", mpc_learner->planning_seconds()}};
    }
    const std::string suffix = variant == RoutingVariant::legacy ? "" : "_" + routing_name;
    const std::string seed_suffix = training_seed ? "_seed" + std::to_string(*training_seed) : "";
    std::string out_path = outdir + "/" + name + suffix + seed_suffix + ".json";
    std::ofstream f(out_path);
    f << result.dump(2) << "\n";
    f.close();
    if (!f) throw std::runtime_error("Could not write benchmark results to " + out_path);

    std::printf("\n============================================================\n");
    std::printf("  DONE: %s  ->  %s\n", name.c_str(), out_path.c_str());
    std::printf("============================================================\n");
    std::printf("\n  %-20s | %8s | %10s | %7s\n", "Allocator", "reward", "sys_energy", "quality");
    for (const auto& row : result["final_metrics"]) {
        std::printf("  %-20s | %8.3f | %10.0f | %.3f\n", row["allocator"].get<std::string>().c_str(),
                    row["mean_reward"].get<double>(), row["system_energy"].get<double>(),
                    row["mean_quality"].get<double>());
    }
    return out_path;
}

}  // namespace

int main(int argc, char** argv) {
    auto configs = make_configs();
    std::string config_name, outdir = "benchmarks";
    std::string routing_name = "legacy";
    int evaluation_streams = 1;
    std::optional<uint64_t> training_seed;
    bool record_trace = false;
    bool run_all = false, list = false;
    std::optional<double> interarrival_override, target_override;
    std::optional<BurstProfile> burst_override;
    std::optional<int> prompts_override, episodes_override;
    int fleet_scale = 1;
    std::string learners_choice = "all";
    std::string eval_perturb_text, train_perturb_text;
    std::vector<double> switch_leads{0.0, 5.0, 10.0};
    std::optional<double> beta_d_override, min_quality_override;
    bool mask_free_slot = false, hybrid_actions = false, gpu_features = false;
    bool split_rules = false;
    std::optional<double> explore_agf, epsilon_min, miss_penalty_mwh, quality_penalty_mwh;
    std::optional<std::string> objective_override;
    DqnExtensions dqn_ext;
    std::optional<int> teacher_episodes;
    bool dqn_ext_set = false;
    bool meta = false;
    std::optional<int> meta_episodes, select_every, validation_streams;
    std::optional<std::string> tiered_model_override, tiered_hosts_override;
    std::optional<double> tiered_ram_override, rate_reference_scale;
    std::optional<ExpertPlacement> tiered_placement_override;
    MetaSwitchOptions meta_options;
    MpcOptions mpc_options;
    const auto parse_positive = [](const std::string& value, double& out) {
        // std::from_chars for double is unavailable in Apple libc++.
        char* end = nullptr;
        out = std::strtod(value.c_str(), &end);
        return !value.empty() && end == value.c_str() + value.size() && std::isfinite(out) && out > 0.0;
    };
    const auto usage = [] {
        std::printf("Usage: llm_benchmark [--config NAME | --all | --list] [--outdir DIR]\n"
                    "  Fixed-model configs: [--dqn-routing legacy|live|masked|penalized] [--eval-streams N]\n"
                    "                       [--training-seed N] [--record-trace]\n"
                    "                       [--mean-interarrival S] [--latency-target S]\n"
                    "                       [--n-prompts N] [--episodes N] [--beta-d PER_S]\n"
                    "                       [--mask-free-slot] [--hybrid-actions] [--min-quality Q]\n"
                    "  DQN extensions:      [--dueling] [--n-step N] [--per] [--quantiles N]\n"
                    "                       [--teacher-episodes K [--cql-alpha A]]\n"
                    "                       [--bursts PEAK_FACTOR BURST_FRACTION MEAN_BURST_S]\n"
                    "  Tiered memory:       [--tiered-model NAME] [--tiered-hosts SMALL:ram,MEDIUM:ram,LARGE:ram]\n"
                    "                       [--tiered-ram-gb G] [--tiered-placement layer|hot] [--rate-reference-scale X]\n"
                    "  Physics sensitivity: [--wake-scale X] [--sleep-timeout S] [--batch-slowdown C]\n"
                    "  Reward credit:       [--decision-credit] [--request-energy]\n"
                    "  DQN state/explore:   [--gpu-features] [--explore-agf P] [--epsilon-min E]\n"
                    "  Objective/workload:  [--objective slo [--miss-penalty-mwh X] [--quality-penalty-mwh Y]]\n"
                    "                       [--rate-schedule RATE:SECONDS,...] [--fleet-scale K]\n"
                    "                       [--eval-perturb shift:S,peak:F,level:F,...] [--train-perturb ...]\n"
                    "                       [--learners all|dqn,meta,switch]\n"
                    "  Meta-controller:     [--meta [--meta-episodes N] [--meta-period S] [--meta-beta PER_S] [--meta-forecast S]\n"
                    "                        [--forecast-noise SIGMA] [--forecast-shift S]]\n"
                    "  Checkpoints:         [--select-every K [--validation-streams N]]\n");
    };

    for (int i = 1; i < argc; ++i) {
        std::string s = argv[i];
        if (s == "--list") list = true;
        else if (s == "--tiered-model" && i + 1 < argc) tiered_model_override = argv[++i];
        else if (s == "--tiered-hosts" && i + 1 < argc) tiered_hosts_override = argv[++i];
        else if (s == "--tiered-ram-gb" && i + 1 < argc) tiered_ram_override = std::stod(argv[++i]);
        else if (s == "--tiered-placement" && i + 1 < argc)
            tiered_placement_override = std::string(argv[++i]) == "hot" ? ExpertPlacement::Hot : ExpertPlacement::Layer;
        else if (s == "--rate-reference-scale" && i + 1 < argc) rate_reference_scale = std::stod(argv[++i]);
        else if (s == "--all") run_all = true;
        else if (s == "--config" && i + 1 < argc) config_name = argv[++i];
        else if ((s == "--wake-scale" || s == "--sleep-timeout" || s == "--batch-slowdown") && i + 1 < argc) {
            double value = 0.0;
            if (!parse_positive(argv[++i], value)) {
                std::fprintf(stderr, "%s requires a positive number\n", s.c_str());
                return 1;
            }
            auto& phys = physics();
            (s == "--wake-scale" ? phys.wake_scale : s == "--sleep-timeout" ? phys.sleep_timeout
                                                                           : phys.batch_slowdown) = value;
        }
        else if (s == "--outdir" && i + 1 < argc) outdir = argv[++i];
        else if (s == "--dqn-routing" && i + 1 < argc) routing_name = argv[++i];
        else if (s == "--record-trace") record_trace = true;
        else if (s == "--mask-free-slot") mask_free_slot = true;
        else if (s == "--split-rules") split_rules = true;
        else if (s == "--hybrid-actions") hybrid_actions = true;
        else if (s == "--decision-credit") credit_options().decision_service = true;
        else if (s == "--gpu-features") gpu_features = true;
        else if (s == "--objective" && i + 1 < argc) {
            objective_override = argv[++i];
            try { (void)RewardWeights::profile(*objective_override); }
            catch (const std::invalid_argument& error) { std::fprintf(stderr, "%s\n", error.what()); return 1; }
        } else if ((s == "--miss-penalty-mwh" || s == "--quality-penalty-mwh") && i + 1 < argc) {
            double value = 0.0;
            if (!parse_positive(argv[++i], value)) {
                std::fprintf(stderr, "%s requires a positive number\n", s.c_str());
                return 1;
            }
            (s == "--miss-penalty-mwh" ? miss_penalty_mwh : quality_penalty_mwh) = value;
        } else if (s == "--learners" && i + 1 < argc) {
            learners_choice = argv[++i];
            std::string rest = learners_choice + ",";
            for (size_t pos; (pos = rest.find(',')) != std::string::npos; rest.erase(0, pos + 1)) {
                const std::string part = rest.substr(0, pos);
                if (part != "all" && part != "dqn" && part != "meta" && part != "switch" && part != "mpc" && part != "none") {
                    std::fprintf(stderr, "--learners takes a comma list of all, dqn, meta, switch, mpc\n");
                    return 1;
                }
            }
        } else if (s == "--switch-leads" && i + 1 < argc) {
            switch_leads.clear();
            std::string rest = std::string(argv[++i]) + ",";
            for (size_t pos; (pos = rest.find(',')) != std::string::npos; rest.erase(0, pos + 1)) {
                const std::string part = rest.substr(0, pos);
                char* end = nullptr;
                const double lead = std::strtod(part.c_str(), &end);
                if (part.empty() || end != part.c_str() + part.size() || !(lead >= 0.0)) {
                    std::fprintf(stderr, "--switch-leads takes a comma list of non-negative seconds\n");
                    return 1;
                }
                switch_leads.push_back(lead);
            }
        } else if (s == "--eval-perturb" && i + 1 < argc) {
            eval_perturb_text = argv[++i];
        } else if (s == "--train-perturb" && i + 1 < argc) {
            train_perturb_text = argv[++i];
        } else if (s == "--fleet-scale" && i + 1 < argc) {
            const std::string value = argv[++i];
            const auto parsed = std::from_chars(value.data(), value.data() + value.size(), fleet_scale);
            if (parsed.ec != std::errc{} || parsed.ptr != value.data() + value.size() || fleet_scale < 1) {
                std::fprintf(stderr, "--fleet-scale requires a positive integer\n");
                return 1;
            }
        } else if (s == "--rate-schedule" && i + 1 < argc) {
            try { workload().schedule = RateSchedule::parse(argv[++i]); }
            catch (const std::exception& error) {
                std::fprintf(stderr, "--rate-schedule: %s\n", error.what());
                return 1;
            }
        }
        else if ((s == "--explore-agf" || s == "--epsilon-min") && i + 1 < argc) {
            double value = 0.0;
            if (!parse_positive(argv[++i], value) || value > 1.0) {
                std::fprintf(stderr, "%s requires a number in (0, 1]\n", s.c_str());
                return 1;
            }
            (s == "--explore-agf" ? explore_agf : epsilon_min) = value;
        }
        else if (s == "--request-energy") credit_options().request_energy = true;
        else if (s == "--meta") meta = true;
        else if ((s == "--meta-period" || s == "--meta-beta") && i + 1 < argc) {
            double value = 0.0;
            if (!parse_positive(argv[++i], value)) {
                std::fprintf(stderr, "%s requires a positive number\n", s.c_str());
                return 1;
            }
            (s == "--meta-period" ? meta_options.period_s : meta_options.beta) = value;
        } else if (s == "--forecast-noise" && i + 1 < argc) {
            if (!parse_positive(argv[++i], meta_options.forecast_noise)) {
                std::fprintf(stderr, "--forecast-noise requires a positive sigma\n");
                return 1;
            }
        } else if (s == "--forecast-shift" && i + 1 < argc) {
            const std::string value = argv[++i];
            char* end = nullptr;
            meta_options.forecast_shift_s = std::strtod(value.c_str(), &end);
            if (value.empty() || end != value.c_str() + value.size() || !std::isfinite(meta_options.forecast_shift_s)) {
                std::fprintf(stderr, "--forecast-shift requires a number of seconds\n");
                return 1;
            }
        } else if ((s == "--mpc-horizon" || s == "--mpc-tail" || s == "--mpc-period") && i + 1 < argc) {
            double value = 0.0;
            if (!parse_positive(argv[++i], value)) {
                std::fprintf(stderr, "%s requires a positive number of seconds\n", s.c_str());
                return 1;
            }
            (s == "--mpc-horizon" ? mpc_options.horizon_s
                                  : s == "--mpc-tail" ? mpc_options.tail_s : mpc_options.period_s) = value;
        } else if (s == "--mpc-samples" && i + 1 < argc) {
            const std::string value = argv[++i];
            const auto parsed = std::from_chars(value.data(), value.data() + value.size(), mpc_options.samples);
            if (parsed.ec != std::errc{} || parsed.ptr != value.data() + value.size() || mpc_options.samples < 1) {
                std::fprintf(stderr, "--mpc-samples requires a positive integer\n");
                return 1;
            }
        } else if (s == "--mpc-forecast" && i + 1 < argc) {
            mpc_options.forecast = argv[++i];
            if (mpc_options.forecast != "schedule" && mpc_options.forecast != "persistence" &&
                mpc_options.forecast != "max") {
                std::fprintf(stderr, "--mpc-forecast takes schedule, persistence or max\n");
                return 1;
            }
        } else if (s == "--mpc-warm" && i + 1 < argc) {
            mpc_options.warm_levels.clear();
            std::stringstream list(argv[++i]);
            std::string part;
            while (std::getline(list, part, ',')) {
                char* end = nullptr;
                const long k = std::strtol(part.c_str(), &end, 10);
                if (part.empty() || *end != '\0' || k < 0) {
                    std::fprintf(stderr, "--mpc-warm takes a comma list of GPU counts >= 0, e.g. 0,2,5\n");
                    return 1;
                }
                mpc_options.warm_levels.push_back(static_cast<int>(k));
            }
            if (mpc_options.warm_levels.empty()) {
                std::fprintf(stderr, "--mpc-warm takes a comma list of GPU counts >= 0, e.g. 0,2,5\n");
                return 1;
            }
        } else if (s == "--mpc-shifts" && i + 1 < argc) {
            mpc_options.shifts_s.clear();
            std::string rest = std::string(argv[++i]) + ",";
            for (size_t pos; (pos = rest.find(',')) != std::string::npos; rest.erase(0, pos + 1)) {
                if (pos == 0) continue;
                char* end = nullptr;
                const std::string part = rest.substr(0, pos);
                const double v = std::strtod(part.c_str(), &end);
                if (*end != '\0' || !std::isfinite(v)) {
                    std::fprintf(stderr, "--mpc-shifts takes a comma list of seconds, e.g. -5,5\n");
                    return 1;
                }
                mpc_options.shifts_s.push_back(v);
            }
        } else if (s == "--mpc-drain" && i + 1 < argc) {
            char* end = nullptr;
            mpc_options.drain_s = std::strtod(argv[++i], &end);
            if (*end != '\0' || !(mpc_options.drain_s >= 0.0)) {
                std::fprintf(stderr, "--mpc-drain takes a number of seconds >= 0\n");
                return 1;
            }
        } else if (s == "--mpc-level-spread" && i + 1 < argc) {
            char* end = nullptr;
            mpc_options.level_spread = std::strtod(argv[++i], &end);
            if (*end != '\0' || !(mpc_options.level_spread >= 0.0 && mpc_options.level_spread < 1.0)) {
                std::fprintf(stderr, "--mpc-level-spread takes a number in [0, 1)\n");
                return 1;
            }
        } else if (s == "--mpc-risk" && i + 1 < argc) {
            mpc_options.risk = argv[++i];
            if (mpc_options.risk != "mean" && mpc_options.risk != "max") {
                std::fprintf(stderr, "--mpc-risk takes mean or max\n");
                return 1;
            }
        } else if (s == "--meta-forecast" && i + 1 < argc) {
            if (!parse_positive(argv[++i], meta_options.forecast_s)) {
                std::fprintf(stderr, "--meta-forecast requires a positive number of seconds\n");
                return 1;
            }
        } else if ((s == "--meta-episodes" || s == "--select-every" || s == "--validation-streams") && i + 1 < argc) {
            const std::string value = argv[++i];
            int count = 0;
            const auto parsed = std::from_chars(value.data(), value.data() + value.size(), count);
            if (parsed.ec != std::errc{} || parsed.ptr != value.data() + value.size() || count <= 0) {
                std::fprintf(stderr, "%s requires a positive integer\n", s.c_str());
                return 1;
            }
            (s == "--meta-episodes" ? meta_episodes : s == "--select-every" ? select_every : validation_streams) = count;
        }
        else if (s == "--dueling") { dqn_ext.dueling = true; dqn_ext_set = true; }
        else if (s == "--per") { dqn_ext.prioritized = true; dqn_ext_set = true; }
        else if ((s == "--n-step" || s == "--quantiles" || s == "--teacher-episodes") && i + 1 < argc) {
            const std::string value = argv[++i];
            int count = 0;
            const auto parsed = std::from_chars(value.data(), value.data() + value.size(), count);
            if (parsed.ec != std::errc{} || parsed.ptr != value.data() + value.size() || count < 1 ||
                (s == "--quantiles" && count < 2)) {
                std::fprintf(stderr, "%s requires a positive integer (quantiles >= 2)\n", s.c_str());
                return 1;
            }
            if (s == "--n-step") dqn_ext.n_step = count;
            else if (s == "--quantiles") dqn_ext.quantiles = count;
            else teacher_episodes = count;
            dqn_ext_set = true;
        } else if (s == "--cql-alpha" && i + 1 < argc) {
            if (!parse_positive(argv[++i], dqn_ext.cql_alpha)) {
                std::fprintf(stderr, "--cql-alpha requires a positive number\n");
                return 1;
            }
            dqn_ext_set = true;
        }
        else if (s == "--min-quality" && i + 1 < argc) {
            double value = 0.0;
            if (!parse_positive(argv[++i], value) || value > 1.0) {
                std::fprintf(stderr, "--min-quality requires a number in (0, 1]\n");
                return 1;
            }
            min_quality_override = value;
        } else if (s == "--beta-d" && i + 1 < argc) {
            double value = 0.0;
            if (!parse_positive(argv[++i], value)) {
                std::fprintf(stderr, "--beta-d requires a positive number\n");
                return 1;
            }
            beta_d_override = value;
        } else if ((s == "--mean-interarrival" || s == "--latency-target") && i + 1 < argc) {
            double value = 0.0;
            if (!parse_positive(argv[++i], value)) {
                std::fprintf(stderr, "%s requires a positive number\n", s.c_str());
                return 1;
            }
            (s == "--mean-interarrival" ? interarrival_override : target_override) = value;
        } else if ((s == "--n-prompts" || s == "--episodes") && i + 1 < argc) {
            const std::string value = argv[++i];
            int count = 0;
            const auto parsed = std::from_chars(value.data(), value.data() + value.size(), count);
            if (parsed.ec != std::errc{} || parsed.ptr != value.data() + value.size() || count <= 0) {
                std::fprintf(stderr, "%s requires a positive integer\n", s.c_str());
                return 1;
            }
            (s == "--n-prompts" ? prompts_override : episodes_override) = count;
        } else if (s == "--bursts" && i + 3 < argc) {
            BurstProfile b;
            if (!parse_positive(argv[i + 1], b.peak_factor) || !parse_positive(argv[i + 2], b.burst_fraction) ||
                !parse_positive(argv[i + 3], b.mean_burst_s)) {
                std::fprintf(stderr, "--bursts requires PEAK_FACTOR BURST_FRACTION MEAN_BURST_S\n");
                return 1;
            }
            i += 3;
            burst_override = b;
        }
        else if (s == "--training-seed" && i + 1 < argc) {
            const std::string value = argv[++i];
            uint64_t seed = 0;
            const auto parsed = std::from_chars(value.data(), value.data() + value.size(), seed);
            if (parsed.ec != std::errc{} || parsed.ptr != value.data() + value.size()) {
                std::fprintf(stderr, "--training-seed requires an unsigned integer\n");
                return 1;
            }
            training_seed = seed;
        }
        else if (s == "--eval-streams" && i + 1 < argc) {
            const std::string count = argv[++i];
            const auto parsed = std::from_chars(count.data(), count.data() + count.size(), evaluation_streams);
            if (parsed.ec != std::errc{} || parsed.ptr != count.data() + count.size() || evaluation_streams <= 0) {
                std::fprintf(stderr, "--eval-streams requires a positive integer\n");
                return 1;
            }
        } else if (s == "-h" || s == "--help") {
            usage();
            return 0;
        } else {
            usage();
            return 1;
        }
    }

    if (list) { list_configs(configs); return 0; }
    if (credit_options().deferred() && dqn_ext.n_step > 1) {
        std::fprintf(stderr, "--decision-credit/--request-energy deliver transitions out of arrival order; "
                             "they cannot be combined with --n-step\n");
        return 1;
    }
    if (!routing_variants.contains(routing_name)) {
        std::fprintf(stderr, "Unknown DQN routing variant '%s'\n", routing_name.c_str());
        return 1;
    }
    const bool overrides = interarrival_override || target_override || burst_override ||
                           prompts_override || episodes_override || beta_d_override || min_quality_override || dqn_ext_set ||
                           mask_free_slot ||
                           hybrid_actions || gpu_features || explore_agf || epsilon_min ||
                           objective_override || workload().schedule.has_value() || meta || select_every;
    const bool routing_experiment = routing_name != "legacy" || evaluation_streams != 1 || training_seed ||
                                    record_trace || overrides;
    if (routing_experiment && (run_all || !configs.contains(config_name) ||
                              configs.at(config_name).fixed_small_latency_target <= 0.0)) {
        std::fprintf(stderr, "DQN routing experiment options require a fixed-model config\n");
        return 1;
    }

    if (run_all) {
        std::filesystem::create_directories(outdir);
        for (const auto& kv : configs)
            run_benchmark(kv.first, kv.second, outdir, routing_name, evaluation_streams, training_seed, record_trace);
        return 0;
    }
    if (!config_name.empty()) {
        auto it = configs.find(config_name);
        if (it == configs.end()) {
            std::printf("Unknown config '%s'. Use --list.\n", config_name.c_str());
            return 1;
        }
        Config cfg = it->second;
        if (tiered_model_override) cfg.tiered_model = *tiered_model_override;
        if (tiered_hosts_override) cfg.tiered_hosts = *tiered_hosts_override;
        if (tiered_ram_override) cfg.tiered_ram_gb = *tiered_ram_override;
        if (tiered_placement_override) cfg.tiered_placement = *tiered_placement_override;
        // The meta-controller's rate bins and the burst detector were set for a fleet that
        // serves hundreds of requests/s; this divides the observed rates by the factor.
        if (rate_reference_scale) workload().fleet_scale = *rate_reference_scale;
        if (interarrival_override) cfg.mean_interarrival = *interarrival_override;
        if (target_override) cfg.fixed_small_latency_target = *target_override;
        if (burst_override) cfg.bursts = burst_override;
        if (prompts_override) cfg.n_prompts = *prompts_override;
        if (episodes_override) cfg.episodes = *episodes_override;
        if (beta_d_override) cfg.beta_d = *beta_d_override;
        if (min_quality_override) cfg.min_quality = min_quality_override;
        if (teacher_episodes) {
            if (routing_name == "legacy" || *teacher_episodes >= cfg.episodes) {
                std::fprintf(stderr, "--teacher-episodes needs live DQN routing and fewer than --episodes\n");
                return 1;
            }
            cfg.teacher_episodes = *teacher_episodes;
            if (dqn_ext.cql_alpha <= 0.0) dqn_ext.cql_alpha = 1.0;
        }
        cfg.dqn_ext = dqn_ext;
        cfg.switch_leads = switch_leads;
        cfg.mask_free_slot = mask_free_slot;
        cfg.split_rules = split_rules;
        cfg.hybrid_actions = hybrid_actions;
        cfg.gpu_features = gpu_features;
        cfg.explore_agf = explore_agf.value_or(0.0);
        cfg.epsilon_min = epsilon_min;
        if (objective_override) cfg.objective = *objective_override;
        if (miss_penalty_mwh) cfg.miss_penalty_mwh = *miss_penalty_mwh;
        if (quality_penalty_mwh) cfg.quality_penalty_mwh = *quality_penalty_mwh;
        if ((miss_penalty_mwh || quality_penalty_mwh) && cfg.objective != "slo") {
            std::fprintf(stderr, "--miss-penalty-mwh/--quality-penalty-mwh need --objective slo\n");
            return 1;
        }
        if (cfg.explore_agf > 0.0 && (routing_name == "legacy" || cfg.joint)) {
            std::fprintf(stderr, "--explore-agf needs fixed-model live DQN routing\n");
            return 1;
        }
        {
            const std::string list = "," + learners_choice + ",";
            const bool all = list.find(",all,") != std::string::npos;
            cfg.run_dqn = all || list.find(",dqn,") != std::string::npos;
            cfg.run_meta = all || list.find(",meta,") != std::string::npos;
            cfg.run_switch = all || list.find(",switch,") != std::string::npos;
            // Opt-in only ("all" leaves it out): it is slow and needs no training.
            cfg.run_mpc = list.find(",mpc,") != std::string::npos;
        }
        cfg.mpc_options = mpc_options;
        if (!meta && !cfg.run_dqn && !cfg.run_mpc) {
            std::fprintf(stderr, "--learners without dqn needs --meta\n");
            return 1;
        }
        // A part without the meta-controller keeps its set-up (arms and the
        // heuristic that is its fourth arm), so every part evaluates the same
        // heuristics; only training and evaluation of the learner are skipped.
        cfg.meta = meta;
        for (auto [text, target] : {std::pair{&eval_perturb_text, &cfg.eval_perturb},
                                    std::pair{&train_perturb_text, &cfg.train_perturb}}) {
            if (text->empty()) continue;
            if (!workload().schedule) {
                std::fprintf(stderr, "--eval-perturb and --train-perturb need --rate-schedule\n");
                return 1;
            }
            std::string rest = *text + ",";
            for (size_t pos; (pos = rest.find(',')) != std::string::npos; rest.erase(0, pos + 1)) {
                const std::string item = rest.substr(0, pos);
                const size_t colon = item.find(':');
                const std::string kind = item.substr(0, colon);
                double value = 0.0;
                bool ok = colon != std::string::npos && (kind == "shift" || kind == "peak" || kind == "level");
                if (ok) {
                    try { value = std::stod(item.substr(colon + 1)); } catch (const std::exception&) { ok = false; }
                }
                if (!ok || !std::isfinite(value) || (kind != "shift" && value <= 0.0)) {
                    std::fprintf(stderr, "--eval-perturb / --train-perturb take a comma list of shift:SECONDS, "
                                         "peak:FACTOR, level:FACTOR\n");
                    return 1;
                }
                target->emplace_back(kind, value);
            }
        }
        cfg.meta_options = meta_options;
        if (meta_episodes) cfg.meta_episodes = *meta_episodes;
        // Exploration reaches its floor after 70% of the meta episodes.
        cfg.meta_options.epsilon_decay = std::pow(cfg.meta_options.epsilon_min / cfg.meta_options.epsilon,
                                                  1.0 / (0.7 * cfg.meta_episodes));
        if ((meta_options.forecast_noise > 0.0 || meta_options.forecast_shift_s != 0.0) &&
            meta_options.forecast_s <= 0.0) {
            std::fprintf(stderr, "--forecast-noise/--forecast-shift need --meta-forecast\n");
            return 1;
        }
        if (select_every) cfg.select_every = *select_every;
        if (validation_streams) cfg.validation_streams = *validation_streams;
        if ((meta || select_every) && (routing_name == "legacy" || cfg.engine != "batched")) {
            std::fprintf(stderr, "--meta/--select-every need live DQN routing on the batched engine\n");
            return 1;
        }
        if (select_every && (dqn_ext.dueling || dqn_ext.quantiles > 0)) {
            std::fprintf(stderr, "--select-every cannot checkpoint dueling/quantile networks\n");
            return 1;
        }
        // --fleet-scale K: K times as many GPUs of every tier and K times the
        // load (rates, schedule, and requests per sample), so that the load per
        // GPU and the sample duration stay the same.
        if (fleet_scale > 1) {
            cfg.n_small *= fleet_scale;
            cfg.n_medium *= fleet_scale;
            cfg.n_large *= fleet_scale;
            cfg.n_prompts *= fleet_scale;
            cfg.mean_interarrival /= fleet_scale;
            if (auto& schedule = workload().schedule)
                for (auto& phase : schedule->phases) phase.first *= fleet_scale;
            workload().fleet_scale = fleet_scale;
        }
        std::filesystem::create_directories(outdir);
        run_benchmark(config_name, cfg, outdir, routing_name, evaluation_streams, training_seed, record_trace);
        return 0;
    }
    usage();
    return 0;
}
