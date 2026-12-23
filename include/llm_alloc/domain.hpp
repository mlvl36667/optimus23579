// Domain models: GPU, LLM, Prompt — plus pool/generator helpers.
#pragma once

#include <cstdint>
#include <memory>
#include <optional>
#include <random>
#include <string>
#include <vector>

namespace llm_alloc {

// ---------------------------------------------------------------------------
// Size tier (shared by GPU VRAM and LLM requirements)
// Integer value is used for compatibility checks (LLM <= GPU).
// ---------------------------------------------------------------------------
enum class Size : int {
    SMALL = 1,
    MEDIUM = 2,
    LARGE = 3,
};

inline int size_value(Size s) { return static_cast<int>(s); }
// Sensitivity knobs for the stylised (not measured) physics parameters.
// Defaults reproduce the calibrated model exactly; benchmark_main sets them
// from --wake-scale, --sleep-timeout and --batch-slowdown.
struct PhysicsOverrides {
    double wake_scale = 1.0;      // multiplies wake-up latency and wake-up energy
    double sleep_timeout = 5.0;   // idle seconds before a GPU is put to sleep
    double batch_slowdown = 0.12; // step time grows as 1 + c * sqrt(batch - 1)
};
PhysicsOverrides& physics();

inline double decode_vram_factor(Size gpu_tier, Size model_size) {
    return 1.0 + 0.15 * (size_value(gpu_tier) - size_value(model_size));
}
const char* size_name(Size s);

// ---------------------------------------------------------------------------
// Tiered memory (VRAM + host RAM + SSD).  Everything below is optional: a GPU
// without a HostSpec and an LLM without a MoESpec follow the original model
// exactly (tier-sized VRAM, the whole model resident in VRAM).
// ---------------------------------------------------------------------------

// Nominal VRAM capacity of a GPU tier in GB (3070 Ti 8, interpolated 16, 3090 24).
double tier_vram_gb(Size s);

// Weights of a mixture-of-experts model (a dense model is the n_experts = 1 case).
// Per decoded token and layer, `top_k` of `n_experts` experts are read, plus the
// shared weights (attention, embeddings, router, shared experts).
struct MoESpec {
    double total_gb = 0.0;       // all weights as stored (quantised)
    double shared_gb = 0.0;      // read for every token, kept in VRAM
    int n_experts = 1;           // experts per layer
    int top_k = 1;               // experts selected per token and layer
    int n_layers = 1;            // transformer layers (the unit of Layer placement)
    double zipf_s = 0.0;         // routing skew: P(rank r) ~ r^-s (0 = uniform)
    double kv_gb_per_seq = 0.2;  // KV cache of one sequence at the working context
    // Kernel efficiency of this model relative to the node's bandwidths (which are
    // calibrated on Qwen3-30B-A3B Q4_K_M): quantisation format and kernels change
    // how much of the memory bandwidth a decode step reaches on the GPU and the CPU.
    double vram_scale = 1.0;
    double ram_scale = 1.0;
    double expert_gb() const { return total_gb > shared_gb ? total_gb - shared_gb : 0.0; }
};

// How the experts of every layer are spread over the tiers.
//  Layer: whole layers go to one tier (llama.cpp --n-cpu-moe), so each tier
//         holds a share of every layer's experts regardless of popularity.
//  Hot:   the most popular experts sit nearest the GPU (needs routing statistics).
enum class ExpertPlacement { Layer, Hot };

// One node's memory hierarchy beyond the GPU's VRAM and its fixed placement:
// the shared weights and a KV reserve live in VRAM, the first tier of experts
// fills the rest of VRAM, the next fills host RAM, and the remainder is read
// from SSD. Bandwidths are the effective rates a decode step sees per tier.
struct HostSpec {
    ExpertPlacement placement = ExpertPlacement::Layer;
    double vram_fraction = -1.0;  // >= 0: fix the share of expert bytes in VRAM (else: as much as fits)
    bool spill_to_ssd = false;    // with vram_fraction: the rest is read from SSD instead of RAM
    double ram_gb = 0.0;          // host RAM available for expert weights
    double ssd_gb = 0.0;          // SSD capacity available for expert weights
    double bw_vram_gbps = 410.0;  // effective weight-read rate on the GPU
    double batch_slowdown = 0.025;  // GPU step time grows as 1 + c * sqrt(batch - 1)
    double bw_ram_gbps = 40.0;    // effective rate for experts served from host RAM
    double bw_ssd_gbps = 3.0;     // effective rate for experts served from SSD
    double kv_reserve_gb = 2.0;   // VRAM reserved for KV cache
    double overlap = 0.0;         // 0: tier times add up; 1: tiers fully overlap (max)
    double host_idle_w = 40.0;    // CPU, RAM, board and SSD while the node is awake
    double host_sleep_w = 15.0;   // the same while the GPU sleeps (RAM stays powered)
    double cpu_active_w = 60.0;   // extra CPU power while serving experts from RAM
    double ssd_active_w = 6.0;    // extra SSD power while reading
    double restore_gbps = 6.0;    // rate at which VRAM weights are restored on wake
};

// ---------------------------------------------------------------------------
// LLM — forward declared for GPU::kv_cache_slots
// ---------------------------------------------------------------------------
struct LLM;

// ---------------------------------------------------------------------------
// GPU — one GPU in the cluster
// ---------------------------------------------------------------------------
struct GPU {
    int id = 0;
    Size vram = Size::SMALL;

    // Runtime bookkeeping (mutable)
    double busy_until = 0.0;        // sim timestamp when current job finishes
    double total_busy_time = 0.0;   // accumulated busy time (for utilisation)
    int jobs_completed = 0;

    // Optional host memory hierarchy (RAM / SSD tiers). Null: VRAM only.
    std::shared_ptr<const HostSpec> host;

    GPU() = default;
    GPU(int id_, Size vram_) : id(id_), vram(vram_) {}
    GPU(int id_, Size vram_, HostSpec host_)
        : id(id_), vram(vram_), host(std::make_shared<const HostSpec>(std::move(host_))) {}

    double power_multiplier() const;  // larger GPU -> higher base power
    double idle_power() const;        // idle power draw (W)
    double sleep_power() const;       // sleep power draw (W)
    double wake_up_latency() const;   // seconds to wake from sleep
    double wake_up_energy() const;    // one-off energy (J) to wake
    double active_power() const;      // peak active power (W)

    // Max concurrent sequences (batch size) that fit in VRAM for the model.
    int kv_cache_slots(const LLM& llm) const;
};

// ---------------------------------------------------------------------------
// LLM — a model from the pool
// ---------------------------------------------------------------------------
struct LLM {
    std::string name;
    Size size = Size::SMALL;
    double capability = 0.0;       // 0-1 (higher = handles harder prompts)
    double base_speed = 0.0;       // tokens/sec on a matching GPU
    double energy_per_token = 0.0; // energy per token on a matching GPU
    // Set for tiered-memory models: speed, energy, fit and KV slots then come
    // from tiered.hpp instead of size / base_speed / energy_per_token.
    std::optional<MoESpec> moe;

    LLM() = default;
    LLM(std::string name_, Size size_, double capability_,
        double base_speed_, double energy_per_token_)
        : name(std::move(name_)), size(size_), capability(capability_),
          base_speed(base_speed_), energy_per_token(energy_per_token_) {}

    bool fits_on(const GPU& gpu) const;
};

std::vector<LLM> default_llm_pool();

// ---------------------------------------------------------------------------
// Prompt — an incoming inference request
// ---------------------------------------------------------------------------
struct Prompt {
    int id = 0;
    double arrival_time = 0.0;
    double difficulty = 0.0;       // 0.1 - 1.0 (Gaussian, clipped)
    int input_tokens = 0;
    int output_tokens = 0;         // filled after allocation
    int phase = -1;                // rate-schedule phase at arrival (-1: no schedule)
    double cycle_time = -1.0;      // position in the schedule's cycle, s (the "time of day")
    // assigned_gpu / assigned_llm are not needed by the simulators (they carry
    // the decision separately), so they are omitted here.
};

// ---------------------------------------------------------------------------
// Generators
// ---------------------------------------------------------------------------
std::vector<GPU> create_gpu_pool(int n_small = 2, int n_medium = 2, int n_large = 1);

// Optional bursty arrivals: a two-state Markov-modulated Poisson process
// (MMPP-2) with the same long-run mean rate as the plain Poisson stream.
// The burst state lasts Exp(mean_burst_s) and arrives at peak_factor times
// the mean rate; the quiet state fills the remaining (1 - burst_fraction) of
// the time at the rate that preserves the mean. Requires
// peak_factor * burst_fraction < 1.
struct BurstProfile {
    double peak_factor = 4.0;
    double burst_fraction = 0.2;
    double mean_burst_s = 2.0;
};

// Non-stationary load: a cyclic sequence of (rate in requests/s, duration in s)
// phases. Each generator starts at a random point of the cycle (drawn from its
// seed), so every training episode and evaluation stream sees a different
// stretch of the same day-like pattern. Bursts (MMPP-2) multiply the phase rate.
struct RateSchedule {
    std::vector<std::pair<double, double>> phases;
    struct Point { size_t phase; double rate; double left_s; };
    double period() const;
    double mean_rate() const;
    Point at(double t) const;  // t >= 0, wraps around the cycle
    // "25:20,100:10" = 25 requests/s for 20 s, then 100 requests/s for 10 s.
    static RateSchedule parse(const std::string& text);
};

// Process-wide workload options (like physics()): when a schedule is set, every
// PromptGenerator follows it and mean_interarrival is ignored.
struct WorkloadOptions {
    std::optional<RateSchedule> schedule;
    // Fleet and load are scaled together by this factor (--fleet-scale). Rate
    // thresholds that were set for the five-GPU fleet (meta-controller state
    // bins, burst detector floor) compare rate / fleet_scale.
    double fleet_scale = 1.0;
    // Host memory hierarchy attached to every GPU of a tier by create_gpu_pool
    // (index size_value(tier) - 1); unset: plain VRAM-only GPUs.
    std::optional<HostSpec> tier_hosts[3];
    // When set (evaluation under a perturbed load, --eval-perturb), arrivals
    // follow this schedule, while the position in the cycle (cycle_time, phase)
    // and so every forecast and switch plan still follow `schedule`. Both have
    // the same period.
    std::optional<RateSchedule> arrival_schedule;
};
WorkloadOptions& workload();

// Generate prompts with Gaussian difficulty and Poisson (exponential) arrival,
// or MMPP-2 arrival when a burst profile is given.
class PromptGenerator {
public:
    PromptGenerator(double mean_difficulty = 0.5,
                    double std_difficulty = 0.2,
                    double mean_interarrival = 1.0,
                    int mean_input_tokens = 256,
                    std::optional<uint64_t> rng_seed = std::nullopt,
                    std::optional<BurstProfile> bursts = std::nullopt);

    std::vector<Prompt> generate(int n = 1);

private:
    double mean_difficulty_;
    double std_difficulty_;
    double mean_interarrival_;
    int mean_input_tokens_;
    std::mt19937_64 rng_;
    int next_id_ = 0;
    double clock_ = 0.0;
    std::optional<BurstProfile> bursts_;
    bool in_burst_ = false;
    std::optional<RateSchedule> schedule_;
    std::optional<RateSchedule> arrivals_;  // rates of the arrivals (schedule_ unless perturbed)
    double schedule_offset_ = 0.0;
    double state_left_s_ = 0.0;

    double next_interarrival(std::exponential_distribution<double>& poisson);
};

}  // namespace llm_alloc
