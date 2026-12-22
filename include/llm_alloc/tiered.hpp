// Tiered-memory serving physics: a model whose weights live in VRAM, host RAM
// and on SSD, with mixture-of-experts expert offload.
#pragma once

#include <string>
#include <vector>

#include "llm_alloc/domain.hpp"

namespace llm_alloc {

// Where a model's weights sit on one node (fixed by the node's configuration).
struct Placement {
    bool fits = false;
    double f_vram = 0.0;   // share of the expert bytes in VRAM, RAM and on SSD
    double f_ram = 0.0;
    double f_ssd = 0.0;
    int slots = 1;         // concurrent sequences the VRAM KV reserve holds
};

// Placement of `llm` (which must have a MoESpec) on `gpu`.
Placement place_moe(const LLM& llm, const GPU& gpu);

// Per-token routing probabilities of the experts of one layer, hottest first:
// P(rank r) ~ r^-s scaled to sum to top_k, no probability above 1.
std::vector<double> expert_probabilities(int n_experts, int top_k, double zipf_s);

// Expected number of distinct experts per layer, summed over the experts
// ranked in [from, to) (fractional ends allowed), that a batch of `batch`
// tokens touches in one decode step: sum of 1 - (1 - p_r)^batch.
double distinct_experts(const std::vector<double>& probs, double from, double to, int batch);

// Time of one decode step for a batch, split by tier (seconds).
struct StepTimes {
    double vram = 0.0, ram = 0.0, ssd = 0.0, total = 0.0;
};
StepTimes tiered_step_times(const LLM& llm, const GPU& gpu, int batch);
// The same for an explicit split of the expert bytes over the tiers.
StepTimes tiered_step_times_at(const MoESpec& moe, const HostSpec& host, double f_vram, double f_ram,
                               double f_ssd, int batch);
double tiered_step_seconds(const LLM& llm, const GPU& gpu, int batch);

// Power during a decode step (W): GPU and host baseline, GPU dynamic power in
// proportion to batch fill and to the share of the step the GPU works, plus
// CPU and SSD power while they serve experts.
double tiered_step_power(const LLM& llm, const GPU& gpu, int batch, int max_batch);

// Seconds and joules to bring a sleeping node back (restore VRAM-resident weights).
double tiered_wake_latency(const GPU& gpu);
double tiered_wake_energy(const GPU& gpu);

// Reference MoE models and node types used by the tiered experiments. The
// numbers are estimates until calibrated (see tools/tiered/).
LLM moe_model_preset(const std::string& name);       // "qwen3-30b-a3b", "gpt-oss-120b", ...
HostSpec host_preset(const std::string& name, Size gpu_tier);  // "ram", "ssd", "ram_ssd", "none"
std::vector<std::string> moe_model_names();

}  // namespace llm_alloc
