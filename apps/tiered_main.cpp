// llm_tiered: serving on nodes whose model weights live in VRAM, host RAM and
// on SSD (mixture-of-experts expert offload).
//
//   llm_tiered curves --model qwen3-30b-a3b --nodes LARGE:none,SMALL:ram,SMALL:ssd
//   llm_tiered fleet  --pool qwen3-30b-a3b --nodes LARGE:ram:2,SMALL:ram:2 --rate 4
//
// A node is TIER:HOST[:COUNT] with TIER in SMALL|MEDIUM|LARGE (8, 16, 24 GB of
// VRAM) and HOST in none|ram|ssd|ram_ssd (see host_preset).
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <map>
#include <memory>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#include <nlohmann/json.hpp>

#include "llm_alloc/allocators.hpp"
#include "llm_alloc/batched_simulator.hpp"
#include "llm_alloc/domain.hpp"
#include "llm_alloc/metrics.hpp"
#include "llm_alloc/tiered.hpp"

using namespace llm_alloc;
using json = nlohmann::json;

namespace {

struct NodeType {
    Size tier = Size::LARGE;
    std::string host = "none";
    int count = 1;
};

Size parse_tier(const std::string& s) {
    if (s == "SMALL") return Size::SMALL;
    if (s == "MEDIUM") return Size::MEDIUM;
    if (s == "LARGE") return Size::LARGE;
    throw std::invalid_argument("tier must be SMALL, MEDIUM or LARGE: " + s);
}

std::vector<std::string> split(const std::string& text, char sep) {
    std::vector<std::string> out;
    std::stringstream ss(text);
    for (std::string part; std::getline(ss, part, sep);)
        if (!part.empty()) out.push_back(part);
    return out;
}

std::vector<NodeType> parse_nodes(const std::string& text) {
    std::vector<NodeType> nodes;
    for (const std::string& item : split(text, ',')) {
        const auto f = split(item, ':');
        if (f.size() < 2 || f.size() > 3) throw std::invalid_argument("node must be TIER:HOST[:COUNT]: " + item);
        NodeType n;
        n.tier = parse_tier(f[0]);
        n.host = f[1];
        host_preset(n.host, n.tier);  // validates the name
        if (f.size() == 3) n.count = std::stoi(f[2]);
        nodes.push_back(n);
    }
    return nodes;
}

std::vector<GPU> build_fleet(const std::vector<NodeType>& nodes) {
    std::vector<GPU> gpus;
    int id = 0;
    for (const NodeType& n : nodes) {
        for (int i = 0; i < n.count; ++i) {
            // Every node is a whole machine: even "none" (all weights in VRAM) draws host power.
            gpus.emplace_back(id++, n.tier, host_preset(n.host, n.tier));
        }
    }
    return gpus;
}

// Purchase prices in USD: assumptions, overridable on the command line.
struct Prices {
    double gpu_small = 300.0, gpu_medium = 550.0, gpu_large = 800.0;  // used 3070 Ti, in between, 3090
    double host_base = 500.0;   // CPU, board, PSU, case
    double ram_per_gb = 3.0;
    double ssd_per_gb = 0.08;
    double base_ram_gb = 16.0;  // every host has this much anyway
};

double node_cost(const GPU& g, const Prices& p) {
    double gpu = g.vram == Size::SMALL ? p.gpu_small : g.vram == Size::MEDIUM ? p.gpu_medium : p.gpu_large;
    double ram = p.base_ram_gb, ssd = 0.0;
    if (g.host) {
        ram += g.host->ram_gb;
        ssd += g.host->ssd_gb;
    }
    return gpu + p.host_base + ram * p.ram_per_gb + ssd * p.ssd_per_gb;
}

LLM find_model(const std::string& name) {
    for (const std::string& m : moe_model_names())
        if (m == name) return moe_model_preset(name);
    for (const LLM& m : default_llm_pool())
        if (m.name == name) return m;
    throw std::invalid_argument("unknown model: " + name);
}

[[noreturn]] void usage() {
    std::printf(
        "Usage: llm_tiered curves|fleet|calibrate [options]\n"
        "  calibrate: --measurements PATH --model NAME [--relative] fits bandwidths to measure_moe.py output\n"
        "  --placement hot|layer, --vram-fraction F, --spill-ssd   fix where the experts sit\n"
        "  --model NAME          curves: MoE preset (%s)\n"
        "  --pool A,B            fleet: models (MoE presets or SmallLM, MediumLM, LargeLM)\n"
        "  --nodes SPEC          TIER:HOST[:COUNT],...  (HOST: none, ram, ssd, ram_ssd)\n"
        "  --rate R              fleet: mean arrival rate, requests/s\n"
        "  --n-prompts N         fleet: requests per stream (default 600)\n"
        "  --streams K           fleet: independent streams (default 3)\n"
        "  --target S            fleet: response-time target, s (default 5)\n"
        "  --allocator NAME      fleet: agf (default), earliest, least_loaded, energy_aware\n"
        "  --zipf S              expert-routing skew (default: preset)\n"
        "  --bw-vram/--bw-ram/--bw-ssd GBPS, --ram-gb GB, --overlap F   override host numbers\n"
        "  --json PATH           write the results\n",
        "qwen3-30b-a3b, gpt-oss-20b, gpt-oss-120b");
    std::exit(2);
}

struct Overrides {
    std::optional<double> zipf, bw_vram, bw_ram, bw_ssd, ram_gb, overlap, vram_fraction;
    std::optional<ExpertPlacement> placement;
    bool spill_ssd = false;
};

void apply(const Overrides& o, LLM& llm, std::vector<GPU>& gpus) {
    if (o.zipf && llm.moe) llm.moe->zipf_s = *o.zipf;
    for (GPU& g : gpus) {
        if (!g.host) continue;
        HostSpec h = *g.host;
        if (o.bw_vram) h.bw_vram_gbps = *o.bw_vram;
        if (o.bw_ram) h.bw_ram_gbps = *o.bw_ram;
        if (o.bw_ssd) h.bw_ssd_gbps = *o.bw_ssd;
        if (o.ram_gb && h.ram_gb > 0.0) h.ram_gb = *o.ram_gb;  // only nodes that have a RAM tier
        if (o.overlap) h.overlap = *o.overlap;
        if (o.placement) h.placement = *o.placement;
        if (o.vram_fraction) h.vram_fraction = *o.vram_fraction;
        if (o.spill_ssd) h.spill_to_ssd = true;
        g.host = std::make_shared<const HostSpec>(h);
    }
}

json run_curves(const LLM& model, const std::vector<NodeType>& nodes, const Overrides& o) {
    json out = json::array();
    for (const NodeType& n : nodes) {
        std::vector<GPU> one = build_fleet({NodeType{n.tier, n.host, 1}});
        LLM llm = model;
        apply(o, llm, one);
        const GPU& gpu = one.front();
        json node = {{"tier", size_name(n.tier)}, {"host", n.host}, {"model", llm.name}};
        if (!llm.fits_on(gpu)) {
            node["fits"] = false;
            std::printf("%-6s %-8s %s: does not fit\n", size_name(n.tier), n.host.c_str(), llm.name.c_str());
            out.push_back(node);
            continue;
        }
        const Placement pl = place_moe(llm, gpu);
        node["fits"] = true;
        node["f_vram"] = pl.f_vram; node["f_ram"] = pl.f_ram; node["f_ssd"] = pl.f_ssd; node["slots"] = pl.slots;
        std::printf("\n%s GPU, host=%s, model=%s: experts in VRAM %.0f%% / RAM %.0f%% / SSD %.0f%%, %d KV slots, "
                    "idle %.0f W, wake %.1f s\n",
                    size_name(n.tier), n.host.c_str(), llm.name.c_str(), 100 * pl.f_vram, 100 * pl.f_ram,
                    100 * pl.f_ssd, pl.slots, gpu.idle_power(), gpu.wake_up_latency());
        std::printf("  batch  step_ms   tok/s(total)  tok/s(per seq)  J/token   ms in vram/ram/ssd\n");
        node["curve"] = json::array();
        for (int b : {1, 2, 4, 8, 16, 32, 64}) {
            if (b > pl.slots) break;
            const StepTimes t = tiered_step_times(llm, gpu, b);
            const double power = tiered_step_power(llm, gpu, b, pl.slots);
            const double tps = b / t.total;
            std::printf("  %5d  %7.2f  %12.1f  %14.1f  %7.3f   %.2f / %.2f / %.2f\n", b, 1e3 * t.total, tps,
                        1.0 / t.total, power / tps, 1e3 * t.vram, 1e3 * t.ram, 1e3 * t.ssd);
            node["curve"].push_back({{"batch", b}, {"step_s", t.total}, {"tokens_per_s", tps},
                                     {"joules_per_token", power / tps}, {"power_w", power},
                                     {"vram_s", t.vram}, {"ram_s", t.ram}, {"ssd_s", t.ssd}});
        }
        out.push_back(node);
    }
    return out;
}

struct FleetOptions {
    std::vector<NodeType> nodes;
    std::vector<std::string> pool;
    double rate = 4.0;
    int n_prompts = 600;
    int streams = 3;
    double target_s = 5.0;
    std::string allocator = "agf";
    Prices prices;
    Overrides over;
};

json run_fleet(const FleetOptions& opt) {
    std::vector<LLM> pool;
    for (const std::string& name : opt.pool) pool.push_back(find_model(name));
    std::vector<GPU> fleet = build_fleet(opt.nodes);
    for (LLM& m : pool) apply(opt.over, m, fleet);

    double cost = 0.0;
    for (const GPU& g : fleet) cost += node_cost(g, opt.prices);

    json result = {{"pool", opt.pool}, {"rate_per_s", opt.rate}, {"allocator", opt.allocator},
                   {"target_s", opt.target_s}, {"n_gpus", fleet.size()}, {"fleet_cost_usd", cost}};
    json nodes = json::array();
    for (const GPU& g : fleet) {
        json node = {{"id", g.id}, {"tier", size_name(g.vram)}, {"idle_w", g.idle_power()},
                     {"sleep_w", g.sleep_power()}, {"wake_s", g.wake_up_latency()}, {"cost_usd", node_cost(g, opt.prices)}};
        for (const LLM& m : pool) {
            if (!m.fits_on(g)) continue;
            json entry = {{"model", m.name}, {"slots", g.kv_cache_slots(m)}};
            if (m.moe) {
                const Placement pl = place_moe(m, g);
                entry["f_vram"] = pl.f_vram; entry["f_ram"] = pl.f_ram; entry["f_ssd"] = pl.f_ssd;
            }
            node["serves"].push_back(entry);
        }
        nodes.push_back(node);
    }
    result["nodes"] = nodes;

    double sum_lat = 0, sum_p95 = 0, sum_energy_req = 0, sum_power = 0, sum_miss = 0, sum_quality = 0, sum_tput = 0;
    int dropped = 0;
    std::map<std::string, double> share;
    json per_stream = json::array();
    for (int s = 0; s < opt.streams; ++s) {
        PromptGenerator gen(0.5, 0.2, 1.0 / opt.rate, 256, 10041u + s);
        std::vector<Prompt> prompts = gen.generate(opt.n_prompts);
        std::unique_ptr<Allocator> alloc;
        if (opt.allocator == "agf") alloc = std::make_unique<ActiveGpuFirstAllocator>(opt.target_s);
        else if (opt.allocator == "earliest") alloc = std::make_unique<EarliestCompletionAllocator>();
        else if (opt.allocator == "least_loaded") alloc = std::make_unique<LeastLoadedAllocator>(true);
        else if (opt.allocator == "energy_aware") alloc = std::make_unique<EnergyAwareAllocator>(0.7);
        else throw std::invalid_argument("unknown allocator " + opt.allocator);

        BatchedConfig cfg;
        std::vector<GPU> gpus = fleet;
        BatchedSimulator sim(gpus, pool, cfg);
        const auto jobs = sim.run(*alloc, prompts, false);
        if (jobs.empty()) continue;
        std::vector<double> lat;
        double end = 0.0, quality = 0.0, miss = 0.0;
        for (const JobResult& j : jobs) {
            lat.push_back(j.latency);
            end = std::max(end, j.end_time);
            quality += j.quality;
            miss += j.latency > opt.target_s;
            share[j.llm.name] += 1.0 / (jobs.size() * opt.streams);
        }
        std::sort(lat.begin(), lat.end());
        const double n = jobs.size();
        const double p95 = lat[std::min(lat.size() - 1, static_cast<size_t>(0.95 * lat.size()))];
        double mean = 0.0;
        for (double l : lat) mean += l;
        mean /= n;
        const double energy = sim.active_energy + sim.idle_energy + sim.sleep_energy + sim.wake_energy;
        sum_lat += mean; sum_p95 += p95; sum_energy_req += energy / n; sum_power += energy / end;
        sum_miss += miss / n; sum_quality += quality / n; sum_tput += n / end;
        dropped += sim.dropped;
        per_stream.push_back({{"mean_latency_s", mean}, {"p95_latency_s", p95}, {"energy_per_request_j", energy / n},
                              {"mean_power_w", energy / end}, {"miss_rate", miss / n}, {"quality", quality / n},
                              {"energy_split_j", {{"active", sim.active_energy}, {"idle", sim.idle_energy},
                                                  {"sleep", sim.sleep_energy}, {"wake", sim.wake_energy}}}});
    }
    const double k = opt.streams;
    result["mean_latency_s"] = sum_lat / k;
    result["p95_latency_s"] = sum_p95 / k;
    result["energy_per_request_j"] = sum_energy_req / k;
    result["mean_power_w"] = sum_power / k;
    result["miss_rate"] = sum_miss / k;
    result["quality"] = sum_quality / k;
    result["throughput_req_per_s"] = sum_tput / k;
    result["dropped"] = dropped;
    result["model_share"] = share;
    result["streams"] = per_stream;
    return result;
}

// ---------------------------------------------------------------------------
// Calibration against measurements (tools/tiered/measure_moe.py)
// ---------------------------------------------------------------------------
struct Observation {
    std::string label;
    Size tier = Size::LARGE;
    double f_cpu = 0.0;       // share of expert bytes kept in host memory (Layer placement)
    double ssd_limit_gb = 0.0;
    int batch = 1;
    double step_s = 0.0;
};

std::vector<Observation> load_observations(const std::string& path, const LLM& model) {
    std::ifstream in(path);
    if (!in) throw std::runtime_error("cannot read " + path);
    const json records = json::parse(in);
    std::vector<Observation> obs;
    for (const json& r : records) {
        if (r.value("bench_returncode", 1) != 0) continue;
        Observation o;
        o.label = r["label"].get<std::string>();
        o.tier = o.label == "3090" ? Size::LARGE : Size::SMALL;
        o.f_cpu = static_cast<double>(r["n_cpu_moe"].get<int>()) / model.moe->n_layers;
        o.ssd_limit_gb = r.value("ssd_limit_gb", 0.0);
        o.batch = 1;
        o.step_s = 1.0 / r["tg_tokens_per_s"].get<double>();
        obs.push_back(o);
        if (r.value("batched_returncode", 1) != 0 || !r.contains("batched_raw")) continue;
        std::stringstream lines(r["batched_raw"].get<std::string>());
        for (std::string line; std::getline(lines, line);) {
            if (line.empty() || line[0] != '|') continue;
            std::vector<std::string> cells;
            std::stringstream ls(line);
            for (std::string cell; std::getline(ls, cell, '|');) cells.push_back(cell);
            if (cells.size() < 9) continue;
            try {
                const int b = std::stoi(cells[3]);
                const double s_tg = std::stod(cells[8]);
                if (b <= 1 || s_tg <= 0) continue;  // B = 1 comes from llama-bench
                Observation ob = o;
                ob.batch = b;
                ob.step_s = b / s_tg;
                obs.push_back(ob);
            } catch (const std::exception&) {}
        }
    }
    return obs;
}

struct Params {
    double bw_vram_large = 450, bw_vram_small = 290, bw_ram = 25, bw_ssd = 2, slowdown = 0.12, zipf = 0.5;
    double overhead = 1.5;  // GB of the memory limit not available to the page cache
    double vram_scale = 1.0, ram_scale = 1.0;  // model-specific kernel efficiency (--relative)
};

double predict_step(const Observation& o, const LLM& model_in, const Params& p) {
    MoESpec moe = *model_in.moe;
    moe.zipf_s = p.zipf;
    moe.vram_scale = p.vram_scale;
    moe.ram_scale = p.ram_scale;
    HostSpec h = host_preset("ram", o.tier);
    h.batch_slowdown = p.slowdown;
    h.bw_vram_gbps = o.tier == Size::LARGE ? p.bw_vram_large : p.bw_vram_small;
    h.bw_ram_gbps = p.bw_ram;
    h.bw_ssd_gbps = p.bw_ssd;
    h.placement = ExpertPlacement::Layer;
    // Experts of the first n_cpu_moe layers sit in host memory. With a memory
    // limit, the page cache keeps a share of them (limit minus process overhead
    // over their size, a uniform-reuse approximation); the rest is read from SSD.
    double f_ram = o.f_cpu, f_ssd = 0.0;
    if (o.ssd_limit_gb > 0.0 && o.f_cpu > 0.0) {
        const double cpu_gb = o.f_cpu * moe.expert_gb();
        const double hit = std::clamp((o.ssd_limit_gb - p.overhead) / cpu_gb, 0.0, 1.0);
        f_ssd = (1.0 - hit) * o.f_cpu;
        f_ram = hit * o.f_cpu;
    }
    return tiered_step_times_at(moe, h, 1.0 - o.f_cpu, f_ram, f_ssd, o.batch).total;
}

double calib_cost(const std::vector<Observation>& obs, const LLM& model, const Params& p) {
    double cost = 0.0;
    for (const Observation& o : obs) {
        const double d = std::log(predict_step(o, model, p)) - std::log(o.step_s);
        cost += d * d;
    }
    return cost / std::max<size_t>(1, obs.size());
}

// Coordinate search: multiplicative steps for bandwidths, additive for the rest.
double fit(const std::vector<Observation>& obs, const LLM& model, Params& p, const std::vector<std::string>& names) {
    auto slot = [&](const std::string& n, Params& q) -> double* {
        if (n == "bw_vram_large") return &q.bw_vram_large;
        if (n == "bw_vram_small") return &q.bw_vram_small;
        if (n == "bw_ram") return &q.bw_ram;
        if (n == "bw_ssd") return &q.bw_ssd;
        if (n == "vram_scale") return &q.vram_scale;
        if (n == "ram_scale") return &q.ram_scale;
        if (n == "slowdown") return &q.slowdown;
        if (n == "zipf") return &q.zipf;
        return &q.overhead;
    };
    double best = calib_cost(obs, model, p);
    for (int sweep = 0; sweep < 8; ++sweep) {
        const double span = std::pow(1.6, 5 - sweep);
        for (const std::string& name : names) {
            const bool additive = name == "slowdown" || name == "zipf" || name == "overhead";
            const double base = *slot(name, p);
            for (int k = -20; k <= 20; ++k) {
                Params trial = p;
                double* target = slot(name, trial);
                if (additive) *target = std::max(0.0, base + (name == "overhead" ? 0.5 : 0.05) * k * span / 2.0);
                else *target = base * std::pow(span, k / 20.0);
                const double c = calib_cost(obs, model, trial);
                if (c < best) { best = c; *slot(name, p) = *target; }
            }
        }
    }
    return best;
}

json run_calibrate(const std::string& path, const LLM& model, bool relative) {
    const std::vector<Observation> all = load_observations(path, model);
    if (all.empty()) throw std::runtime_error("no usable measurements in " + path);
    std::vector<Observation> plain, limited;
    for (const Observation& o : all) (o.ssd_limit_gb > 0.0 ? limited : plain).push_back(o);
    Params p;
    std::vector<std::string> names{"bw_vram_large", "slowdown", "zipf"};
    bool small = false, ram = false;
    for (const Observation& o : plain) { small |= o.tier == Size::SMALL; ram |= o.f_cpu > 0.0; }
    if (relative) {
        // A new model on the calibrated node: keep the node's bandwidths, fit the model's
        // kernel efficiency on the GPU and CPU and its routing skew.
        p.bw_vram_large = host_preset("ram", Size::LARGE).bw_vram_gbps;
        p.bw_vram_small = host_preset("ram", Size::SMALL).bw_vram_gbps;
        p.bw_ram = host_preset("ram", Size::LARGE).bw_ram_gbps;
        p.bw_ssd = host_preset("ram", Size::LARGE).bw_ssd_gbps;
        p.slowdown = host_preset("ram", Size::LARGE).batch_slowdown;
        p.zipf = model.moe->zipf_s;
        names = {"vram_scale", "ram_scale", "zipf"};
    } else {
        if (small) names.push_back("bw_vram_small");
        if (ram) names.push_back("bw_ram");
    }
    // Stage 1: VRAM / RAM tiers and batch behaviour from runs without a memory limit.
    double stage1 = plain.empty() ? 0.0 : fit(plain, model, p, names);
    // Stage 2: SSD speed (absolute mode) and page-cache overhead from the memory-limited runs.
    double stage2 = 0.0;
    if (!limited.empty()) stage2 = fit(limited, model, p, relative ? std::vector<std::string>{"overhead"}
                                                                 : std::vector<std::string>{"bw_ssd", "overhead"});
    json out = {{"model", model.name}, {"rms_log_error_ram_vram", std::sqrt(stage1)}, {"rms_log_error_ssd", std::sqrt(stage2)},
                {"params", {{"bw_vram_large_gbps", p.bw_vram_large}, {"bw_vram_small_gbps", p.bw_vram_small},
                            {"bw_ram_gbps", p.bw_ram}, {"bw_ssd_gbps", p.bw_ssd},
                            {"batch_slowdown", p.slowdown}, {"zipf_s", p.zipf}, {"cache_overhead_gb", p.overhead},
                            {"vram_scale", p.vram_scale}, {"ram_scale", p.ram_scale}}}};
    out["points"] = json::array();
    std::printf("%-7s %6s %6s %5s %10s %10s %7s\n", "gpu", "f_cpu", "ssdlim", "B", "meas tok/s", "pred tok/s", "err%");
    for (const Observation& o : all) {
        const double pred = predict_step(o, model, p);
        std::printf("%-7s %6.2f %6.1f %5d %10.1f %10.1f %+6.1f\n", o.label.c_str(), o.f_cpu, o.ssd_limit_gb, o.batch,
                    o.batch / o.step_s, o.batch / pred, 100.0 * (pred / o.step_s - 1.0));
        out["points"].push_back({{"gpu", o.label}, {"f_cpu", o.f_cpu}, {"ssd_limit_gb", o.ssd_limit_gb}, {"batch", o.batch},
                                 {"measured_tokens_per_s", o.batch / o.step_s}, {"predicted_tokens_per_s", o.batch / pred}});
    }
    std::printf("RMS log error: VRAM/RAM runs %.3f, SSD runs %.3f\n"
                "bw_vram 3090 %.0f / 3070Ti %.0f GB/s, bw_ram %.1f, bw_ssd %.2f, batch_slowdown %.3f, zipf_s %.2f, "
                "cache overhead %.1f GB, vram_scale %.2f, ram_scale %.2f\n", std::sqrt(stage1), std::sqrt(stage2),
                p.bw_vram_large, p.bw_vram_small, p.bw_ram, p.bw_ssd, p.slowdown, p.zipf, p.overhead,
                p.vram_scale, p.ram_scale);
    return out;
}

}  // namespace

int main(int argc, char** argv) {
    if (argc < 2) usage();
    const std::string mode = argv[1];
    std::string model = "qwen3-30b-a3b", nodes_text = "LARGE:none,LARGE:ram,SMALL:ram,SMALL:ssd,SMALL:ram_ssd";
    std::string json_path, measurements;
    bool relative = false;
    FleetOptions fleet;
    fleet.pool = {"qwen3-30b-a3b"};
    try {
        for (int i = 2; i < argc; ++i) {
            const std::string a = argv[i];
            auto next = [&]() -> std::string {
                if (i + 1 >= argc) usage();
                return argv[++i];
            };
            if (a == "--model") model = next();
            else if (a == "--pool") fleet.pool = split(next(), ',');
            else if (a == "--nodes") nodes_text = next();
            else if (a == "--rate") fleet.rate = std::stod(next());
            else if (a == "--n-prompts") fleet.n_prompts = std::stoi(next());
            else if (a == "--streams") fleet.streams = std::stoi(next());
            else if (a == "--target") fleet.target_s = std::stod(next());
            else if (a == "--allocator") fleet.allocator = next();
            else if (a == "--zipf") fleet.over.zipf = std::stod(next());
            else if (a == "--bw-vram") fleet.over.bw_vram = std::stod(next());
            else if (a == "--bw-ram") fleet.over.bw_ram = std::stod(next());
            else if (a == "--bw-ssd") fleet.over.bw_ssd = std::stod(next());
            else if (a == "--ram-gb") fleet.over.ram_gb = std::stod(next());
            else if (a == "--overlap") fleet.over.overlap = std::stod(next());
            else if (a == "--json") json_path = next();
            else if (a == "--measurements") measurements = next();
            else if (a == "--relative") relative = true;
            else if (a == "--placement") fleet.over.placement = next() == "hot" ? ExpertPlacement::Hot : ExpertPlacement::Layer;
            else if (a == "--vram-fraction") fleet.over.vram_fraction = std::stod(next());
            else if (a == "--spill-ssd") fleet.over.spill_ssd = true;
            else usage();
        }
        fleet.nodes = parse_nodes(nodes_text);
        json out;
        if (mode == "curves") {
            out = run_curves(find_model(model), fleet.nodes, fleet.over);
        } else if (mode == "calibrate") {
            if (measurements.empty()) usage();
            out = run_calibrate(measurements, find_model(model), relative);
        } else if (mode == "fleet") {
            out = run_fleet(fleet);
            std::printf("fleet %s | pool %s | %.2f req/s | cost $%.0f\n"
                        "  latency mean %.2f s, p95 %.2f s, miss(>%.1fs) %.1f%%, quality %.3f\n"
                        "  energy %.1f J/request, mean power %.0f W, throughput %.2f req/s, dropped %d\n",
                        nodes_text.c_str(), out["pool"].dump().c_str(), fleet.rate, out["fleet_cost_usd"].get<double>(),
                        out["mean_latency_s"].get<double>(), out["p95_latency_s"].get<double>(), fleet.target_s,
                        100 * out["miss_rate"].get<double>(), out["quality"].get<double>(),
                        out["energy_per_request_j"].get<double>(), out["mean_power_w"].get<double>(),
                        out["throughput_req_per_s"].get<double>(), out["dropped"].get<int>());
        } else {
            usage();
        }
        if (!json_path.empty()) std::ofstream(json_path) << out.dump(2) << "\n";
    } catch (const std::exception& e) {
        std::fprintf(stderr, "llm_tiered: %s\n", e.what());
        return 1;
    }
    return 0;
}
