#include "llm_alloc/tiered.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace llm_alloc {

double tier_vram_gb(Size s) {
    switch (s) {
        case Size::SMALL: return 8.0;    // RTX 3070 Ti
        case Size::MEDIUM: return 16.0;  // interpolated tier
        case Size::LARGE: return 24.0;   // RTX 3090
    }
    return 8.0;
}

namespace {

// A node without a HostSpec has no host tiers; its bandwidth is the tier's preset.
const HostSpec& host_or_default(const GPU& gpu) {
    static const HostSpec kNone[3] = {host_preset("none", Size::SMALL), host_preset("none", Size::MEDIUM),
                                      host_preset("none", Size::LARGE)};
    return gpu.host ? *gpu.host : kNone[size_value(gpu.vram) - 1];
}

const MoESpec& spec_of(const LLM& llm) {
    if (!llm.moe) throw std::logic_error("tiered physics needs an LLM with a MoESpec");
    return *llm.moe;
}

constexpr int kMaxSlots = 96;

}  // namespace

std::vector<double> expert_probabilities(int n_experts, int top_k, double zipf_s) {
    if (n_experts < 1 || top_k < 1 || top_k > n_experts)
        throw std::invalid_argument("need 1 <= top_k <= n_experts");
    std::vector<double> w(n_experts);
    for (int r = 0; r < n_experts; ++r) w[r] = std::pow(static_cast<double>(r + 1), -zipf_s);
    std::vector<double> p(n_experts, 0.0);
    std::vector<char> capped(n_experts, 0);
    for (int iter = 0; iter <= n_experts; ++iter) {
        int n_capped = 0;
        double sum_free = 0.0;
        for (int r = 0; r < n_experts; ++r) {
            if (capped[r]) ++n_capped; else sum_free += w[r];
        }
        const double remaining = top_k - n_capped;
        bool changed = false;
        for (int r = 0; r < n_experts; ++r) {
            p[r] = capped[r] ? 1.0 : remaining * w[r] / sum_free;
            if (!capped[r] && p[r] > 1.0) { capped[r] = 1; changed = true; }
        }
        if (!changed) break;
    }
    return p;
}

double distinct_experts(const std::vector<double>& probs, double from, double to, int batch) {
    const double b = std::max(1, batch);
    double sum = 0.0;
    const int n = static_cast<int>(probs.size());
    for (int r = 0; r < n; ++r) {
        const double lo = std::max(from, static_cast<double>(r));
        const double hi = std::min(to, static_cast<double>(r + 1));
        if (hi <= lo) continue;
        const double touched = 1.0 - std::pow(1.0 - std::min(1.0, probs[r]), b);
        sum += (hi - lo) * touched;
    }
    return sum;
}

Placement place_moe(const LLM& llm, const GPU& gpu) {
    const MoESpec& m = spec_of(llm);
    const double vram = tier_vram_gb(gpu.vram);
    const double kv = std::max(m.kv_gb_per_seq, 1e-6);
    Placement p;
    if (!gpu.host) {
        // No host tiers: the whole model must sit in VRAM next to at least one KV slot.
        if (m.total_gb + kv > vram) return p;
        p.fits = true;
        p.f_vram = 1.0;
        p.slots = std::clamp(static_cast<int>(std::floor((vram - m.total_gb) / kv)), 1, kMaxSlots);
        return p;
    }
    const HostSpec& h = *gpu.host;
    const double kv_reserve = std::max(h.kv_reserve_gb, kv);
    const double free_vram = vram - m.shared_gb - kv_reserve;
    if (free_vram < 0.0) return p;
    p.slots = std::clamp(static_cast<int>(std::floor(h.kv_reserve_gb / kv)), 1, kMaxSlots);
    const double experts = m.expert_gb();
    if (experts <= 0.0) {
        p.fits = true;
        p.f_vram = 1.0;
        return p;
    }
    double in_vram = std::min(experts, free_vram);
    double in_ram, in_ssd;
    if (h.vram_fraction >= 0.0) {
        in_vram = std::min(in_vram, experts * std::min(1.0, h.vram_fraction));
        if (in_vram + 1e-9 < experts * std::min(1.0, h.vram_fraction)) return p;  // does not fit
        const double rest = experts - in_vram;
        in_ram = h.spill_to_ssd ? 0.0 : rest;
        in_ssd = rest - in_ram;
        if (in_ram > h.ram_gb + 1e-9) return p;
    } else {
        const double rest = experts - in_vram;
        in_ram = std::min(rest, std::max(0.0, h.ram_gb));
        in_ssd = rest - in_ram;
    }
    if (in_ssd > h.ssd_gb + 1e-9) return p;
    p.fits = true;
    p.f_vram = in_vram / experts;
    p.f_ram = in_ram / experts;
    p.f_ssd = in_ssd / experts;
    return p;
}

bool LLM::fits_on(const GPU& gpu) const {
    if (moe) return place_moe(*this, gpu).fits;
    return size_value(size) <= size_value(gpu.vram);
}

StepTimes tiered_step_times_at(const MoESpec& m, const HostSpec& h, double f_vram, double f_ram,
                               double f_ssd, int batch) {
    const int b = std::max(1, batch);
    StepTimes t;
    const int n = m.n_experts;
    const double per_expert_gb = m.expert_gb() / n;
    double u_v = 0.0, u_r = 0.0, u_s = 0.0;
    if (m.expert_gb() > 0.0) {
        const std::vector<double> probs = expert_probabilities(n, m.top_k, m.zipf_s);
        if (h.placement == ExpertPlacement::Hot) {
            const double a = n * f_vram;
            const double c = n * (f_vram + f_ram);
            u_v = distinct_experts(probs, 0.0, a, b);
            u_r = distinct_experts(probs, a, c, b);
            u_s = distinct_experts(probs, c, static_cast<double>(n), b);
        } else {
            const double all = distinct_experts(probs, 0.0, static_cast<double>(n), b);
            u_v = f_vram * all;
            u_r = f_ram * all;
            u_s = f_ssd * all;
        }
    }
    const double penalty = 1.0 + h.batch_slowdown * std::sqrt(static_cast<double>(b - 1));
    t.vram = (m.shared_gb + per_expert_gb * u_v) / (h.bw_vram_gbps * m.vram_scale) * penalty;
    t.ram = per_expert_gb * u_r / (h.bw_ram_gbps * m.ram_scale);
    t.ssd = per_expert_gb * u_s / h.bw_ssd_gbps;
    const double sum = t.vram + t.ram + t.ssd;
    const double longest = std::max({t.vram, t.ram, t.ssd});
    t.total = (1.0 - h.overlap) * sum + h.overlap * longest;
    return t;
}

StepTimes tiered_step_times(const LLM& llm, const GPU& gpu, int batch) {
    const MoESpec& m = spec_of(llm);
    const Placement pl = place_moe(llm, gpu);
    if (!pl.fits) throw std::logic_error("model does not fit on this node: " + llm.name);
    return tiered_step_times_at(m, host_or_default(gpu), pl.f_vram, pl.f_ram, pl.f_ssd, batch);
}

double tiered_step_seconds(const LLM& llm, const GPU& gpu, int batch) {
    return tiered_step_times(llm, gpu, batch).total;
}

double tiered_step_power(const LLM& llm, const GPU& gpu, int batch, int max_batch) {
    const HostSpec& h = host_or_default(gpu);
    const StepTimes t = tiered_step_times(llm, gpu, batch);
    const double sum = t.vram + t.ram + t.ssd;
    const double gpu_share = sum > 0.0 ? t.vram / sum : 1.0;
    const double ram_share = sum > 0.0 ? t.ram / sum : 0.0;
    const double ssd_share = sum > 0.0 ? t.ssd / sum : 0.0;
    const double utilisation = std::min(1.0, static_cast<double>(std::max(1, batch)) / std::max(1, max_batch));
    const double gpu_idle_only = gpu.idle_power() - (gpu.host ? gpu.host->host_idle_w : 0.0);
    const double gpu_dynamic = (gpu.active_power() - gpu_idle_only) * utilisation * gpu_share;
    return gpu.idle_power() + gpu_dynamic + h.cpu_active_w * ram_share + h.ssd_active_w * ssd_share;
}

double tiered_wake_latency(const GPU& gpu) {
    const HostSpec& h = host_or_default(gpu);
    const double restore_gb = std::max(0.0, tier_vram_gb(gpu.vram) - h.kv_reserve_gb);
    return physics().wake_scale * (1.0 + restore_gb / h.restore_gbps);
}

double tiered_wake_energy(const GPU& gpu) {
    const HostSpec& h = host_or_default(gpu);
    return tiered_wake_latency(gpu) * (0.5 * gpu.active_power() + h.host_idle_w + h.ssd_active_w);
}

// ---------------------------------------------------------------------------
// Presets (estimates; calibrate with tools/tiered/)
// ---------------------------------------------------------------------------
std::vector<std::string> moe_model_names() {
    return {"qwen3-30b-a3b", "gpt-oss-20b", "gpt-oss-120b"};
}

LLM moe_model_preset(const std::string& name) {
    MoESpec m;
    double capability = 0.0;
    if (name == "qwen3-30b-a3b") {
        // Q4_K_M GGUF 18.6 GB; 48 layers x 128 experts, 8 active, 3.3B active parameters.
        m.total_gb = 18.6; m.shared_gb = 1.1; m.n_experts = 128; m.top_k = 8; m.n_layers = 48;
        m.zipf_s = 1.06; m.kv_gb_per_seq = 0.05; capability = 0.80;  // zipf_s fitted; KV: 512-token context x 98 KB
    } else if (name == "gpt-oss-20b") {
        // MXFP4 GGUF 12.1 GB; 24 layers x 32 experts, 4 active, 3.6B active parameters.
        m.total_gb = 12.1; m.shared_gb = 1.3; m.n_experts = 32; m.top_k = 4; m.n_layers = 24;
        m.zipf_s = 1.07; m.kv_gb_per_seq = 0.025; capability = 0.75;
        m.vram_scale = 2.17; m.ram_scale = 1.07;  // not measured: same format and kernels as gpt-oss-120b
    } else if (name == "gpt-oss-120b") {
        // MXFP4 GGUF 63 GB; 36 layers x 128 experts, 4 active, 5.1B active parameters.
        m.total_gb = 63.0; m.shared_gb = 3.2; m.n_experts = 128; m.top_k = 4; m.n_layers = 36;
        m.zipf_s = 1.07; m.kv_gb_per_seq = 0.04; capability = 0.95;
        m.vram_scale = 2.17; m.ram_scale = 1.07;  // fitted on the measured runs (llm_tiered calibrate --relative)
    } else {
        throw std::invalid_argument("unknown MoE model preset: " + name);
    }
    LLM llm(name, Size::LARGE, capability, 1.0, 0.0);
    llm.moe = m;
    // Legacy fields (used by heuristics that rank models by nominal speed): a
    // reference node = LARGE GPU with 96 GB RAM.
    HostSpec ref = host_preset("ram", Size::LARGE);
    ref.ram_gb = 96.0;
    GPU gpu(0, Size::LARGE, ref);
    if (place_moe(llm, gpu).fits) {
        llm.base_speed = 1.0 / tiered_step_seconds(llm, gpu, 1);
        llm.energy_per_token = tiered_step_power(llm, gpu, 1, 1) / (llm.base_speed * gpu.power_multiplier());
    }
    return llm;
}

HostSpec host_preset(const std::string& name, Size tier) {
    HostSpec h;
    // Calibrated on the measurement host (tools/tiered/qwen3_30b_a3b_measurements.json,
    // llm_tiered calibrate): Ryzen 9 3900X with dual-channel DDR4, an NVMe SSD, an RTX 3090
    // on PCIe 4.0 x16 and an RTX 3070 Ti on PCIe 4.0 x4. The 3070 Ti was only measured
    // with most experts in host memory, so its figure also absorbs the per-layer CPU-GPU
    // hand-over over the narrow link; MEDIUM is the geometric mean of the two.
    switch (tier) {
        case Size::SMALL: h.bw_vram_gbps = 101.0; break;
        case Size::MEDIUM: h.bw_vram_gbps = 203.0; break;
        case Size::LARGE: h.bw_vram_gbps = 410.0; break;
    }
    h.bw_ram_gbps = 25.0;
    h.bw_ssd_gbps = 3.35;
    if (name == "none" || name == "vram") {
        h.ram_gb = 0.0; h.ssd_gb = 0.0;
    } else if (name == "ram") {
        h.ram_gb = 96.0; h.ssd_gb = 0.0;
    } else if (name == "ssd") {
        h.ram_gb = 0.0; h.ssd_gb = 1000.0;
    } else if (name == "ram_ssd") {
        h.ram_gb = 32.0; h.ssd_gb = 1000.0;
    } else {
        throw std::invalid_argument("unknown host preset: " + name);
    }
    return h;
}

}  // namespace llm_alloc
