#include "test_harness.hpp"

#include <cmath>
#include <numeric>
#include <vector>

#include "llm_alloc/allocators.hpp"
#include "llm_alloc/batched_simulator.hpp"
#include "llm_alloc/domain.hpp"
#include "llm_alloc/simulator.hpp"
#include "llm_alloc/tiered.hpp"

using namespace llm_alloc;

namespace {
GPU node(Size tier, const char* host) {
    if (std::string(host) == "none") return GPU(0, tier);
    return GPU(0, tier, host_preset(host, tier));
}
}  // namespace

TEST(tiered_expert_probabilities_sum_to_top_k) {
    for (double s : {0.0, 0.5, 1.5, 3.0}) {
        const auto p = expert_probabilities(128, 8, s);
        CHECK_CLOSE(std::accumulate(p.begin(), p.end(), 0.0), 8.0, 1e-9);
        for (size_t r = 0; r < p.size(); ++r) {
            CHECK(p[r] <= 1.0 + 1e-12);
            if (r > 0) CHECK(p[r] <= p[r - 1] + 1e-12);
        }
    }
    const auto uniform = expert_probabilities(32, 4, 0.0);
    CHECK_CLOSE(uniform.front(), 4.0 / 32.0, 1e-12);
    CHECK_CLOSE(uniform.back(), 4.0 / 32.0, 1e-12);
}

TEST(tiered_distinct_experts_grow_and_saturate) {
    const auto p = expert_probabilities(128, 8, 0.5);
    CHECK_CLOSE(distinct_experts(p, 0, 128, 1), 8.0, 1e-9);  // one token touches top_k experts
    double last = 0.0;
    for (int b : {1, 2, 4, 8, 16, 64, 1024}) {
        const double d = distinct_experts(p, 0, 128, b);
        CHECK(d > last);
        CHECK(d <= 128.0 + 1e-9);
        last = d;
    }
    CHECK(last > 127.0);
    // Fractional ends split an expert's contribution.
    CHECK_CLOSE(distinct_experts(p, 0, 10.5, 4) + distinct_experts(p, 10.5, 128, 4),
                distinct_experts(p, 0, 128, 4), 1e-9);
}

TEST(tiered_leaves_dense_nodes_unchanged) {
    GPU small_gpu(0, Size::SMALL), large_gpu(1, Size::LARGE);
    CHECK_CLOSE(small_gpu.idle_power(), 74.0, 1e-12);
    CHECK_CLOSE(large_gpu.sleep_power(), 8.0, 1e-12);
    CHECK_CLOSE(small_gpu.wake_up_latency(), 2.0, 1e-12);
    CHECK_CLOSE(large_gpu.wake_up_energy(), 2000.0, 1e-12);
    LLM dense("L", Size::LARGE, 0.9, 25, 0.04);
    CHECK(!dense.fits_on(small_gpu));
    CHECK(dense.fits_on(large_gpu));
    CHECK(large_gpu.kv_cache_slots(dense) == 96 - 12);
}

TEST(tiered_placement_follows_node_memory) {
    const LLM qwen = moe_model_preset("qwen3-30b-a3b");
    // The 3090 holds the 18.6 GB model entirely; the 3070 Ti alone cannot.
    const GPU big = node(Size::LARGE, "none");
    CHECK(qwen.fits_on(big));
    CHECK_CLOSE(place_moe(qwen, big).f_vram, 1.0, 1e-12);
    CHECK(!qwen.fits_on(node(Size::SMALL, "none")));
    // With host RAM the small card holds the shared weights and the hottest experts.
    const Placement ram = place_moe(qwen, node(Size::SMALL, "ram"));
    CHECK(ram.fits);
    CHECK(ram.f_vram > 0.0 && ram.f_vram < 0.5);
    CHECK_CLOSE(ram.f_vram + ram.f_ram + ram.f_ssd, 1.0, 1e-9);
    CHECK(ram.slots >= 20);
    CHECK(ram.f_ssd == 0.0);
    // With only an SSD the rest of the experts come from disk.
    const Placement ssd = place_moe(qwen, node(Size::SMALL, "ssd"));
    CHECK(ssd.fits && ssd.f_ram == 0.0 && ssd.f_ssd > 0.5);
    // A 63 GB model does not fit a 24 GB card with 16 GB RAM only, but does with 96 GB.
    const LLM big_model = moe_model_preset("gpt-oss-120b");
    CHECK(!big_model.fits_on(node(Size::LARGE, "none")));
    CHECK(big_model.fits_on(node(Size::LARGE, "ram")));
    CHECK(big_model.fits_on(node(Size::SMALL, "ram_ssd")));
}

TEST(tiered_slower_tiers_slow_the_decode_step) {
    const LLM qwen = moe_model_preset("qwen3-30b-a3b");
    const double vram = tiered_step_seconds(qwen, node(Size::LARGE, "none"), 1);
    const double ram = tiered_step_seconds(qwen, node(Size::SMALL, "ram"), 1);
    const double ssd = tiered_step_seconds(qwen, node(Size::SMALL, "ssd"), 1);
    CHECK(vram < ram);
    CHECK(ram < ssd);
    // The step time is the sum of its tier times (overlap = 0).
    const LLM huge = moe_model_preset("gpt-oss-120b");
    const StepTimes t = tiered_step_times(huge, node(Size::SMALL, "ram_ssd"), 4);
    CHECK_CLOSE(t.total, t.vram + t.ram + t.ssd, 1e-12);
    CHECK(t.ssd > 0.0 && t.ram > 0.0 && t.vram > 0.0);
}

TEST(tiered_batching_amortises_dense_offload_more_than_moe_offload) {
    // A dense model streamed from host RAM reads the same bytes at any batch
    // size; a MoE batch spreads over more experts, so offloaded bytes grow with it.
    const GPU g = node(Size::SMALL, "ram");
    LLM moe = moe_model_preset("qwen3-30b-a3b");
    LLM dense = moe;
    dense.name = "dense-18gb";
    dense.moe->n_experts = 1;
    dense.moe->top_k = 1;
    CHECK(dense.fits_on(g));
    auto gain = [&](const LLM& m, int b) {
        return (b / tiered_step_seconds(m, g, b)) / (1.0 / tiered_step_seconds(m, g, 1));
    };
    CHECK(gain(dense, 4) > 2.5);
    CHECK(gain(moe, 4) > 1.0);
    CHECK(gain(dense, 4) > gain(moe, 4));
    // Every batch size costs at most the whole model read once per step.
    const GPU ssd = node(Size::SMALL, "ssd");
    CHECK(tiered_step_seconds(moe, ssd, 64) < 1.2 * (moe.moe->total_gb / ssd.host->bw_ssd_gbps));
}

TEST(tiered_overlap_takes_the_slowest_tier) {
    const LLM qwen = moe_model_preset("qwen3-30b-a3b");
    HostSpec h = host_preset("ram_ssd", Size::SMALL);
    h.overlap = 1.0;
    const GPU g(0, Size::SMALL, h);
    const StepTimes t = tiered_step_times(qwen, g, 1);
    CHECK_CLOSE(t.total, std::max({t.vram, t.ram, t.ssd}), 1e-12);
}

TEST(tiered_power_and_wake_include_the_host) {
    const LLM qwen = moe_model_preset("qwen3-30b-a3b");
    const GPU dense_node(0, Size::SMALL);
    const GPU ssd = node(Size::SMALL, "ssd");
    CHECK_CLOSE(ssd.idle_power(), dense_node.idle_power() + ssd.host->host_idle_w, 1e-12);
    CHECK_CLOSE(ssd.sleep_power(), dense_node.sleep_power() + ssd.host->host_sleep_w, 1e-12);
    CHECK(tiered_step_power(qwen, ssd, 1, 4) > ssd.idle_power());
    CHECK(ssd.wake_up_latency() > 0.0 && ssd.wake_up_energy() > 0.0);
}

TEST(tiered_batched_simulation_serves_moe_on_offload_nodes) {
    const std::vector<LLM> pool{moe_model_preset("qwen3-30b-a3b")};
    std::vector<GPU> gpus;
    gpus.emplace_back(0, Size::LARGE);
    gpus.emplace_back(1, Size::SMALL, host_preset("ram", Size::SMALL));
    gpus.emplace_back(2, Size::SMALL, host_preset("ssd", Size::SMALL));
    PromptGenerator gen(0.5, 0.2, 0.5, 256, 7);
    const auto prompts = gen.generate(40);
    ActiveGpuFirstAllocator alloc(10.0);
    BatchedSimulator sim(gpus, pool);
    const auto jobs = sim.run(alloc, prompts, false);
    CHECK(jobs.size() == prompts.size());
    CHECK_CLOSE(sim.accounting_error, 0.0, 1e-7);
    for (const auto& j : jobs) {
        CHECK(j.llm.fits_on(j.gpu));
        CHECK(j.latency > 0.0 && j.energy > 0.0);
    }
}
