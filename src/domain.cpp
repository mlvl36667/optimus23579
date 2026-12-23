#include "llm_alloc/domain.hpp"
#include "llm_alloc/tiered.hpp"

#include <algorithm>
#include <cmath>
#include <sstream>
#include <string>
#include <stdexcept>

namespace llm_alloc {

PhysicsOverrides& physics() {
    static PhysicsOverrides overrides;
    return overrides;
}

const char* size_name(Size s) {
    switch (s) {
        case Size::SMALL: return "SMALL";
        case Size::MEDIUM: return "MEDIUM";
        case Size::LARGE: return "LARGE";
    }
    return "?";
}

// ---------------------------------------------------------------------------
// GPU energy/latency properties (keyed by VRAM tier)
//
// CALIBRATION (see tools/measure_gpu.py, tools/gpu_measurements.json):
//   SMALL  <- NVIDIA RTX 3070 Ti (8 GB)  : idle 74 W, active 249 W, 43 TFLOP/s
//   LARGE  <- NVIDIA RTX 3090   (24 GB)  : idle 128 W, active 349 W, 64 TFLOP/s
//   MEDIUM <- interpolated between the two (no physical card for this tier)
// Values marked "measured" come from nvidia-smi power sampling under a
// sustained FP16 GEMM load on this host; values marked "estimated" (sleep
// power, wake-up latency/energy, KV-cache slots) could not be measured with
// this setup and remain stylised.
// ---------------------------------------------------------------------------
double GPU::power_multiplier() const {
    // Ratio of measured active board power to the SMALL tier (249 W):
    //   3070 Ti 249/249 = 1.00 ; 3090 349/249 = 1.40 ; MEDIUM interpolated.
    switch (vram) {
        case Size::SMALL: return 1.0;
        case Size::MEDIUM: return 1.2;
        case Size::LARGE: return 1.4;
    }
    return 1.0;
}

double GPU::idle_power() const {
    // measured (p50 idle, nvidia-smi); MEDIUM interpolated. A node with a
    // host memory hierarchy also draws its CPU, RAM and SSD baseline.
    const double host_w = host ? host->host_idle_w : 0.0;
    switch (vram) {
        case Size::SMALL: return 74.0 + host_w;   // RTX 3070 Ti
        case Size::MEDIUM: return 100.0 + host_w; // interpolated
        case Size::LARGE: return 128.0 + host_w;  // RTX 3090
    }
    return 74.0 + host_w;
}

double GPU::sleep_power() const {
    // estimated (not measured): a suspended GPU with VRAM cleared draws little.
    // The host keeps its RAM powered (the weights stay there) while the GPU sleeps.
    const double host_w = host ? host->host_sleep_w : 0.0;
    switch (vram) {
        case Size::SMALL: return 2.0 + host_w;
        case Size::MEDIUM: return 4.0 + host_w;
        case Size::LARGE: return 8.0 + host_w;
    }
    return 2.0 + host_w;
}

double GPU::wake_up_latency() const {
    if (host) return tiered_wake_latency(*this);
    const double scale = physics().wake_scale;
    // estimated (not measured): time to resume + reload weights into VRAM.
    switch (vram) {
        case Size::SMALL: return scale * 2.0;
        case Size::MEDIUM: return scale * 5.0;
        case Size::LARGE: return scale * 12.0;
    }
    return scale * 2.0;
}

double GPU::wake_up_energy() const {
    if (host) return tiered_wake_energy(*this);
    const double scale = physics().wake_scale;
    // estimated (not measured): one-off energy to wake + reload.
    switch (vram) {
        case Size::SMALL: return scale * 150.0;
        case Size::MEDIUM: return scale * 600.0;
        case Size::LARGE: return scale * 2000.0;
    }
    return scale * 150.0;
}

double GPU::active_power() const {
    // measured (peak board power under sustained GEMM); MEDIUM interpolated.
    switch (vram) {
        case Size::SMALL: return 249.0;  // RTX 3070 Ti
        case Size::MEDIUM: return 300.0; // interpolated
        case Size::LARGE: return 349.0;  // RTX 3090
    }
    return 249.0;
}

int GPU::kv_cache_slots(const LLM& llm) const {
    if (llm.moe) return place_moe(llm, *this).slots;
    int total_slots = 0;
    switch (vram) {
        case Size::SMALL: total_slots = 8; break;
        case Size::MEDIUM: total_slots = 32; break;
        case Size::LARGE: total_slots = 96; break;
    }
    int model_footprint = 0;
    switch (llm.size) {
        case Size::SMALL: model_footprint = 1; break;
        case Size::MEDIUM: model_footprint = 4; break;
        case Size::LARGE: model_footprint = 12; break;
    }
    return std::max(1, total_slots - model_footprint);
}

// ---------------------------------------------------------------------------
// Default model pool
//
// CALIBRATION (see tools/measure_ollama.py, tools/ollama_measurements.json):
// decode speed and energy-per-token are measured from three real Llama models
// run through Ollama on the RTX 3090 (LARGE tier), decode-only timing:
//   SMALL  <- llama3.2:1b 389.9 tok/s   0.653 J/tok (on 3090)
//   MEDIUM <- llama3.2:3b   235 tok/s   1.441 J/tok (on 3090)
//   LARGE  <- llama3.1:8b   129 tok/s   2.701 J/tok (on 3090)
// SmallLM's base_speed removes the LARGE-tier factor so applying that factor
// in the simulator reproduces the measured single-stream rate. The other
// models retain their existing speed parameters. energy_per_token is divided by
// the measurement card's power_multiplier (3090 = LARGE = 1.4), because
// compute_energy() multiplies energy_per_token * base_speed * power_multiplier:
// storing J/tok-per-unit-multiplier lets the right tier reproduce the measured
// J/tok when a model runs on its matching card.
//   energy_per_token = measured_J_per_tok / 1.4
// capability is NOT measured here (it models answer quality vs difficulty, not
// decode physics) and remains a stylised estimate.
// ---------------------------------------------------------------------------
std::vector<LLM> default_llm_pool() {
    return {
        //   name        size          capability  base_speed  energy_per_token
        LLM("SmallLM",  Size::SMALL,  0.35,
            389.9 / decode_vram_factor(Size::LARGE, Size::SMALL), 0.467),  // llama3.2:1b
        LLM("MediumLM", Size::MEDIUM, 0.65,       235.0,      1.029),   // llama3.2:3b
        LLM("LargeLM",  Size::LARGE,  0.95,       129.0,      1.929),   // llama3.1:8b
    };
}

// ---------------------------------------------------------------------------
// GPU pool
// ---------------------------------------------------------------------------
std::vector<GPU> create_gpu_pool(int n_small, int n_medium, int n_large) {
    std::vector<GPU> gpus;
    int idx = 0;
    struct Tier { int count; Size size; };
    for (const Tier& t : {Tier{n_small, Size::SMALL},
                          Tier{n_medium, Size::MEDIUM},
                          Tier{n_large, Size::LARGE}}) {
        for (int i = 0; i < t.count; ++i) {
            const auto& host = workload().tier_hosts[size_value(t.size) - 1];
            if (host) gpus.emplace_back(idx++, t.size, *host);
            else gpus.emplace_back(idx++, t.size);
        }
    }
    return gpus;
}

// ---------------------------------------------------------------------------
// PromptGenerator
// ---------------------------------------------------------------------------
PromptGenerator::PromptGenerator(double mean_difficulty, double std_difficulty,
                                 double mean_interarrival, int mean_input_tokens,
                                 std::optional<uint64_t> rng_seed,
                                 std::optional<BurstProfile> bursts)
    : mean_difficulty_(mean_difficulty),
      std_difficulty_(std_difficulty),
      mean_interarrival_(mean_interarrival),
      mean_input_tokens_(mean_input_tokens),
      bursts_(bursts) {
    if (rng_seed.has_value()) {
        rng_.seed(*rng_seed);
    } else {
        std::random_device rd;
        rng_.seed((static_cast<uint64_t>(rd()) << 32) ^ rd());
    }
    if (bursts_) {
        const auto& b = *bursts_;
        if (!(b.peak_factor > 1.0) || !(b.burst_fraction > 0.0) || !(b.mean_burst_s > 0.0) ||
            !(b.peak_factor * b.burst_fraction < 1.0))
            throw std::invalid_argument("BurstProfile needs peak_factor > 1, burst_fraction > 0, "
                                        "mean_burst_s > 0 and peak_factor * burst_fraction < 1");
        // Start in the stationary distribution of the two-state chain.
        in_burst_ = std::bernoulli_distribution(b.burst_fraction)(rng_);
        const double mean_quiet_s = b.mean_burst_s * (1.0 - b.burst_fraction) / b.burst_fraction;
        state_left_s_ = std::exponential_distribution<double>(
            1.0 / (in_burst_ ? b.mean_burst_s : mean_quiet_s))(rng_);
    }
    schedule_ = workload().schedule;
    arrivals_ = workload().arrival_schedule ? workload().arrival_schedule : schedule_;
    if (schedule_)
        schedule_offset_ = std::uniform_real_distribution<double>(0.0, schedule_->period())(rng_);
}

WorkloadOptions& workload() {
    static WorkloadOptions options;
    return options;
}

double RateSchedule::period() const {
    double total = 0.0;
    for (const auto& phase : phases) total += phase.second;
    return total;
}

double RateSchedule::mean_rate() const {
    double requests = 0.0;
    for (const auto& phase : phases) requests += phase.first * phase.second;
    return requests / period();
}

RateSchedule::Point RateSchedule::at(double t) const {
    double position = std::fmod(std::max(0.0, t), period());
    for (size_t i = 0; i < phases.size(); ++i) {
        if (position < phases[i].second || i + 1 == phases.size())
            return {i, phases[i].first, std::max(1e-9, phases[i].second - position)};
        position -= phases[i].second;
    }
    throw std::logic_error("RateSchedule without phases");
}

RateSchedule RateSchedule::parse(const std::string& text) {
    RateSchedule schedule;
    std::stringstream items(text);
    std::string item;
    while (std::getline(items, item, ',')) {
        const auto colon = item.find(':');
        if (colon == std::string::npos) throw std::invalid_argument("rate schedule item needs RATE:SECONDS");
        size_t used_rate = 0, used_seconds = 0;
        const double rate = std::stod(item.substr(0, colon), &used_rate);
        const double seconds = std::stod(item.substr(colon + 1), &used_seconds);
        if (used_rate != colon || used_seconds != item.size() - colon - 1 || !(rate > 0.0) || !(seconds > 0.0) ||
            !std::isfinite(rate) || !std::isfinite(seconds))
            throw std::invalid_argument("rate schedule needs positive RATE:SECONDS items");
        schedule.phases.emplace_back(rate, seconds);
    }
    if (schedule.phases.empty()) throw std::invalid_argument("empty rate schedule");
    return schedule;
}

double PromptGenerator::next_interarrival(std::exponential_distribution<double>& poisson) {
    if (schedule_) {
        // Piecewise-constant rate (schedule phase x burst state); exponential
        // gaps are memoryless, so redraw at every phase or burst boundary.
        double elapsed = 0.0;
        for (;;) {
            const auto point = arrivals_->at(clock_ + elapsed + schedule_offset_);
            double rate = point.rate, horizon = point.left_s;
            if (bursts_) {
                const auto& b = *bursts_;
                rate *= in_burst_ ? b.peak_factor
                                  : (1.0 - b.peak_factor * b.burst_fraction) / (1.0 - b.burst_fraction);
                horizon = std::min(horizon, state_left_s_);
            }
            const double dt = std::exponential_distribution<double>(rate)(rng_);
            if (dt < horizon) {
                if (bursts_) state_left_s_ -= dt;
                return elapsed + dt;
            }
            elapsed += horizon;
            if (bursts_) {
                state_left_s_ -= horizon;
                if (state_left_s_ <= 1e-12) {
                    const auto& b = *bursts_;
                    in_burst_ = !in_burst_;
                    const double mean_quiet_s = b.mean_burst_s * (1.0 - b.burst_fraction) / b.burst_fraction;
                    state_left_s_ = std::exponential_distribution<double>(
                        1.0 / (in_burst_ ? b.mean_burst_s : mean_quiet_s))(rng_);
                }
            }
        }
    }
    if (!bursts_) return poisson(rng_);
    const auto& b = *bursts_;
    const double mean_rate = 1.0 / mean_interarrival_;
    const double burst_rate = b.peak_factor * mean_rate;
    const double quiet_rate = mean_rate * (1.0 - b.peak_factor * b.burst_fraction) / (1.0 - b.burst_fraction);
    const double mean_quiet_s = b.mean_burst_s * (1.0 - b.burst_fraction) / b.burst_fraction;
    double elapsed = 0.0;
    for (;;) {
        const double rate = in_burst_ ? burst_rate : quiet_rate;
        const double dt = std::exponential_distribution<double>(rate)(rng_);
        if (dt < state_left_s_) {
            state_left_s_ -= dt;
            return elapsed + dt;
        }
        // No arrival before the state switches; exponential gaps are memoryless.
        elapsed += state_left_s_;
        in_burst_ = !in_burst_;
        state_left_s_ = std::exponential_distribution<double>(
            1.0 / (in_burst_ ? b.mean_burst_s : mean_quiet_s))(rng_);
    }
}

std::vector<Prompt> PromptGenerator::generate(int n) {
    std::vector<Prompt> prompts;
    prompts.reserve(static_cast<size_t>(std::max(0, n)));

    std::normal_distribution<double> diff_dist(mean_difficulty_, std_difficulty_);
    std::exponential_distribution<double> interarrival_dist(1.0 / mean_interarrival_);
    std::normal_distribution<double> token_dist(static_cast<double>(mean_input_tokens_),
                                                mean_input_tokens_ * 0.3);

    for (int i = 0; i < n; ++i) {
        // Difficulty: Gaussian clipped to [0.1, 1.0]
        double diff = diff_dist(rng_);
        diff = std::max(0.1, std::min(1.0, diff));

        // Inter-arrival: exponential (Poisson process) or MMPP-2 bursts
        double dt = next_interarrival(interarrival_dist);
        clock_ += dt;

        int tokens = std::max(16, static_cast<int>(token_dist(rng_)));

        Prompt p;
        p.id = next_id_++;
        p.arrival_time = clock_;
        // round to 4 decimals (matches Python round(diff, 4))
        p.difficulty = std::round(diff * 10000.0) / 10000.0;
        p.input_tokens = tokens;
        if (schedule_) {
            p.phase = static_cast<int>(schedule_->at(clock_ + schedule_offset_).phase);
            p.cycle_time = std::fmod(clock_ + schedule_offset_, schedule_->period());
        }
        prompts.push_back(p);
    }
    return prompts;
}

}  // namespace llm_alloc
