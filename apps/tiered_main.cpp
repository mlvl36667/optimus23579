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
            if (n.host == "none") gpus.emplace_back(id++, n.tier);
            else gpus.emplace_back(id++, n.tier, host_preset(n.host, n.tier));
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
        "Usage: llm_tiered curves|fleet [options]\n"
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
    std::optional<double> zipf, bw_vram, bw_ram, bw_ssd, ram_gb, overlap;
};

void apply(const Overrides& o, LLM& llm, std::vector<GPU>& gpus) {
    if (o.zipf && llm.moe) llm.moe->zipf_s = *o.zipf;
    for (GPU& g : gpus) {
        if (!g.host) continue;
        HostSpec h = *g.host;
        if (o.bw_vram) h.bw_vram_gbps = *o.bw_vram;
        if (o.bw_ram) h.bw_ram_gbps = *o.bw_ram;
        if (o.bw_ssd) h.bw_ssd_gbps = *o.bw_ssd;
        if (o.ram_gb) h.ram_gb = *o.ram_gb;
        if (o.overlap) h.overlap = *o.overlap;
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

}  // namespace

int main(int argc, char** argv) {
    if (argc < 2) usage();
    const std::string mode = argv[1];
    std::string model = "qwen3-30b-a3b", nodes_text = "LARGE:none,LARGE:ram,SMALL:ram,SMALL:ssd,SMALL:ram_ssd";
    std::string json_path;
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
            else usage();
        }
        fleet.nodes = parse_nodes(nodes_text);
        json out;
        if (mode == "curves") {
            out = run_curves(find_model(model), fleet.nodes, fleet.over);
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
