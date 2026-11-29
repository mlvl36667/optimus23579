// Benchmark runner: runs a single configuration and exports results to JSON.
#include <algorithm>
#include <charconv>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <map>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

#include <nlohmann/json.hpp>

#include "llm_alloc/allocators.hpp"
#include "llm_alloc/batched_simulator.hpp"
#include "llm_alloc/domain.hpp"
#include "llm_alloc/learning.hpp"
#include "llm_alloc/metrics.hpp"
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
};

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
    json trace;
};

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

    RewardWeights weights = RewardWeights::profile(cfg.objective);
    std::vector<LLM> llm_pool = default_llm_pool();
    const bool fixed_routing = cfg.fixed_small_latency_target > 0.0;
    const auto variant = routing_variants.at(routing_name);
    if (fixed_routing)
        std::erase_if(llm_pool, [](const LLM& model) { return model.size != Size::SMALL; });
    std::optional<FixedModelDqnRouting> routing;
    if (variant != RoutingVariant::legacy) {
        routing = FixedModelDqnRouting{llm_pool.front(), std::nullopt};
        if (variant != RoutingVariant::live) routing->deadline_s = cfg.fixed_small_latency_target;
    }
    RewardWeights training_weights = weights;
    if (variant == RoutingVariant::penalized) {
        training_weights.deadline_s = cfg.fixed_small_latency_target;
        training_weights.deadline_miss_penalty = 100.0;
    }

    // --- Train learners ---
    std::vector<std::pair<std::string, std::unique_ptr<Allocator>>> learners;
    if (!fixed_routing) {
        learners.emplace_back("epsilon_greedy",
            std::make_unique<EpsilonGreedyAllocator>(0.15, 0.999, 5, cfg.seed));
        learners.emplace_back("q_learning",
            std::make_unique<QLearningAllocator>(0.1, 0.95, 0.2, 0.998, 0.01, 5, 4, 3, cfg.beta_d, cfg.seed));
    }
    learners.emplace_back("dqn",
        std::make_unique<DQNAllocator>(0.3, 0.995, 0.01, 0.95, 1e-3, cfg.dqn_batch_size,
                                       cfg.dqn_replay_size, 50, cfg.dqn_hidden, cfg.beta_d, cfg.seed, routing));

    json training_curves;
    for (auto& lr : learners) {
        std::printf("  Training %s...\n", lr.first.c_str());
        TrainingCurve curve = train_learner(
            *lr.second, cfg.episodes, cfg.n_prompts, cfg.seed,
            cfg.n_small, cfg.n_medium, cfg.n_large, cfg.objective, true, cfg.engine,
            cfg.mean_interarrival, llm_pool, training_weights);
        training_curves[lr.first] = curve_to_json(curve);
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
                                  1.0 - static_cast<double>(on_time) / eval_prompts.size(), sim.wake_energy, {}};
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
        return {aggregate(alloc.name(), results, sim.total_idle_energy, sim.dropped, &gpus), 0.0, 0.0, {}};
    };

    std::vector<std::unique_ptr<Allocator>> heuristics;
    if (fixed_routing) {
        heuristics.push_back(std::make_unique<LeastLoadedAllocator>(true));
        heuristics.push_back(std::make_unique<ActiveGpuFirstAllocator>(cfg.fixed_small_latency_target));
        heuristics.push_back(std::make_unique<EarliestCompletionAllocator>());
    } else {
        heuristics = all_heuristic_allocators(cfg.seed);
    }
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
        }
        return row;
    };

    json result;
    result["config_name"] = name;
    result["seed"] = cfg.seed;
    result["training_curves"] = training_curves;
    if (fixed_routing) {
        result["fixed_model"] = llm_pool.front().name;
        result["latency_target_s"] = cfg.fixed_small_latency_target;
        result["mean_interarrival_s"] = cfg.mean_interarrival;
        result["evaluation_seed"] = first_evaluation_seed;
        result["base_decode_tokens_per_s"] = llm_pool.front().base_speed;
        result["large_gpu_single_stream_tokens_per_s"] = batch_tokens_per_sec(
            llm_pool.front(), GPU(0, Size::LARGE), 1);
        result["dqn_routing"] = routing_name;
        result["deadline_miss_penalty"] = training_weights.deadline_miss_penalty;
        result["evaluation_streams"] = json::array();
    }

    for (int stream = 0; stream < evaluation_streams; ++stream) {
        const auto seed = first_evaluation_seed + stream;
        PromptGenerator gen(0.5, 0.2, cfg.mean_interarrival, 256, seed);
        const auto prompts = gen.generate(cfg.n_prompts);
        std::vector<Evaluation> evaluations;
        for (auto& allocator : heuristics) evaluations.push_back(make_sim_eval(*allocator, prompts));
        for (auto& learner : learners) {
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
        if (stream == 0) result["final_metrics"] = metrics;
        if (fixed_routing) {
            json report = {{"seed", seed}, {"metrics", std::move(metrics)}};
            if (record_trace)
                for (const auto& evaluation : evaluations)
                    report["traces"][evaluation.metrics.allocator_name] = evaluation.trace;
            result["evaluation_streams"].push_back(std::move(report));
        }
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
    const auto usage = [] {
        std::printf("Usage: llm_benchmark [--config NAME | --all | --list] [--outdir DIR]\n"
                    "  Fixed-model configs: [--dqn-routing legacy|live|masked|penalized] [--eval-streams N]\n"
                    "                       [--training-seed N] [--record-trace]\n");
    };

    for (int i = 1; i < argc; ++i) {
        std::string s = argv[i];
        if (s == "--list") list = true;
        else if (s == "--all") run_all = true;
        else if (s == "--config" && i + 1 < argc) config_name = argv[++i];
        else if (s == "--outdir" && i + 1 < argc) outdir = argv[++i];
        else if (s == "--dqn-routing" && i + 1 < argc) routing_name = argv[++i];
        else if (s == "--record-trace") record_trace = true;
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
    if (!routing_variants.contains(routing_name)) {
        std::fprintf(stderr, "Unknown DQN routing variant '%s'\n", routing_name.c_str());
        return 1;
    }
    const bool routing_experiment = routing_name != "legacy" || evaluation_streams != 1 || training_seed || record_trace;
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
        std::filesystem::create_directories(outdir);
        run_benchmark(config_name, it->second, outdir, routing_name, evaluation_streams, training_seed, record_trace);
        return 0;
    }
    usage();
    return 0;
}
