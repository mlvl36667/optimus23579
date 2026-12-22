#include "test_harness.hpp"

#include <algorithm>
#include <cmath>
#include <memory>
#include <sstream>

#include "llm_alloc/allocators.hpp"
#include "llm_alloc/batched_simulator.hpp"
#include "llm_alloc/domain.hpp"
#include "llm_alloc/learning.hpp"
#include "llm_alloc/metrics.hpp"
#include "llm_alloc/mpc.hpp"
#include "llm_alloc/simulator.hpp"
#include "llm_alloc/shadow_price.hpp"

using namespace llm_alloc;

TEST(small_model_reproduces_the_measured_single_stream_rate_on_large_gpu) {
    const auto model = default_llm_pool().front();
    const GPU small(0, Size::SMALL);
    const GPU large(1, Size::LARGE);
    CHECK_CLOSE(batch_tokens_per_sec(model, large, 1), 389.9, 1e-9);
    CHECK_CLOSE(batch_tokens_per_sec(model, small, 1), 389.9 / 1.3, 1e-9);
}

TEST(earliest_completion_accounts_for_existing_queue_and_wake_delay) {
    EarliestCompletionAllocator allocator;
    const std::vector<LLM> pool{default_llm_pool().front()};
    auto fleet = create_gpu_pool(2, 1, 0);
    const Prompt prompt{0, 0.0, 0.5, 256};
    EnvObservation env;
    auto& busy = env.gpus[0];
    busy.power_state = "active";
    busy.active_remaining_tokens.assign(fleet[0].kv_cache_slots(pool.front()), 1000.0);
    env.gpus[1].power_state = "idle";
    env.gpus[2].power_state = "sleep";
    CHECK(allocator.allocate(prompt, fleet, pool, 0.0, &env)->gpu->id == 1);
    env.gpus[2].power_state = "waking";
    env.gpus[2].wake_ready_at = 0.0;
    CHECK(allocator.allocate(prompt, fleet, pool, 0.0, &env)->gpu->id == 2);
}

TEST(active_gpu_first_reuses_live_batch_then_wakes_for_a_full_queue) {
    ActiveGpuFirstAllocator allocator(3.0);
    auto gpus = create_gpu_pool(2, 0, 0);
    const std::vector<LLM> pool{default_llm_pool().front()};
    Prompt prompt{0, 0.0, 0.5, 256};

    EnvObservation env;
    auto& busy = env.gpus[gpus[0].id];
    busy.power_state = "active";
    busy.active_count = 1;
    busy.active_remaining_tokens = {100.0};
    auto& alternate = env.gpus[gpus[1].id];
    alternate.power_state = "idle";
    CHECK(allocator.allocate(prompt, gpus, pool, 0.0, &env)->gpu == &gpus[0]);

    const int capacity = gpus[0].kv_cache_slots(pool.front());
    busy.active_count = capacity;
    busy.active_remaining_tokens.assign(capacity, 500.0);
    busy.waiting_count = capacity;
    busy.waiting_tokens.assign(capacity, 500);
    alternate.power_state = "sleep";
    CHECK(allocator.allocate(prompt, gpus, pool, 0.0, &env)->gpu == &gpus[1]);

    ActiveGpuFirstAllocator strict(1.0);
    busy.active_remaining_tokens.clear();
    busy.active_count = 0;
    busy.waiting_tokens = {500, 500};
    busy.waiting_count = 2;
    alternate.power_state = "waking";
    alternate.wake_ready_at = 0.1;
    CHECK(strict.allocate(prompt, gpus, pool, 0.0, &env)->gpu == &gpus[0]);
}

TEST(active_gpu_first_consolidates_in_the_batched_engine) {
    const std::vector<LLM> pool{default_llm_pool().front()};
    const auto gpus = create_gpu_pool(2, 0, 0);
    const std::vector<Prompt> prompts{{0, 0.0, 0.5, 1024}, {1, 0.1, 0.5, 1024}};
    ActiveGpuFirstAllocator active(3.0);
    LeastLoadedAllocator least_loaded(true);
    BatchedSimulator packed(gpus, pool);
    BatchedSimulator spread(gpus, pool);
    const auto active_results = packed.run(active, prompts);
    const auto least_results = spread.run(least_loaded, prompts);
    CHECK(active_results.size() == 2);
    CHECK(least_results.size() == 2);
    CHECK(active_results[0].gpu.id == active_results[1].gpu.id);
    CHECK(least_results[0].gpu.id != least_results[1].gpu.id);
}

TEST(dqn_deadline_mask_filters_sleepers_and_keeps_fastest_fallback) {
    const std::vector<LLM> pool{default_llm_pool().front()};
    auto gpus = create_gpu_pool(2, 1, 0);
    const Prompt prompt{0, 0.0, 0.5, 256};
    const FixedModelDqnRouting routing{pool.front(), 3.0};
    DQNAllocator dqn(1.0, 1.0, 0.01, 0.95, 1e-3, 2, 100, 5, 8, 0.0, 42, routing);

    EnvObservation env;
    env.gpus[0].power_state = "waking";
    env.gpus[0].wake_ready_at = 4.5;
    env.gpus[1].power_state = "active";
    env.gpus[1].active_remaining_tokens = {75.0};
    env.gpus[2].power_state = "sleep";

    const auto mask = dqn.arrival_state(prompt, gpus, 0.0, &env)->dqn_action_mask;
    CHECK(mask.sum().item<int>() == 3);
    CHECK(!mask[2].item<bool>());  // wake_sleeping
    CHECK(!mask[4].item<bool>());  // gpu_medium
    CHECK(dqn.allocate(prompt, gpus, pool, 0.0, &env)->gpu->id == 1);
    dqn.evaluation_mode = true;
    CHECK(dqn.allocate(prompt, gpus, pool, 0.0, &env)->gpu->id == 1);

    env.gpus[1].power_state = "waking";
    env.gpus[1].wake_ready_at = 4.0;
    env.gpus[1].active_remaining_tokens.clear();
    const auto fallback = dqn.arrival_state(prompt, gpus, 0.0, &env)->dqn_action_mask;
    CHECK(fallback.sum().item<int>() == 1);
    CHECK(fallback[0].item<bool>());
    CHECK(dqn.allocate(prompt, gpus, pool, 0.0, &env)->gpu->id == 1);
}

TEST(dqn_hybrid_adds_active_gpu_first_action) {
    const std::vector<LLM> pool{default_llm_pool().front()};
    auto gpus = create_gpu_pool(2, 1, 0);
    const Prompt prompt{0, 0.0, 0.5, 256};
    FixedModelDqnRouting routing{pool.front(), 3.0};
    routing.require_free_slot = true;
    routing.hybrid_active_first = true;
    DQNAllocator dqn(1.0, 1.0, 0.01, 0.95, 1e-3, 2, 100, 5, 8, 0.0, 42, routing);

    EnvObservation env;
    env.gpus[0].power_state = "active";  // busy small GPU with free KV slots
    env.gpus[0].active_count = 1;
    env.gpus[0].active_remaining_tokens = {40.0};
    env.gpus[1].power_state = "idle";
    env.gpus[2].power_state = "idle";

    // The heuristic consolidates onto the busy GPU; earliest finish would not.
    const auto choice = active_gpu_first_choice(prompt, gpus, pool.front(), 0.0, env, 3.0);
    CHECK(choice.has_value());
    CHECK(choice->index == 0);
    const auto mask = dqn.arrival_state(prompt, gpus, 0.0, &env)->dqn_action_mask;
    CHECK(mask.size(0) == 7);
    CHECK(mask[6].item<bool>());
    CHECK(dqn.allocate(prompt, gpus, pool, 0.0, &env).has_value());

    // A full GPU is excluded by the slot mask, so the rule moves on.
    env.gpus[0].active_count = gpus[0].kv_cache_slots(pool.front());
    env.gpus[0].active_remaining_tokens.assign(env.gpus[0].active_count, 40.0);
    const auto moved = active_gpu_first_choice(prompt, gpus, pool.front(), 0.0, env, 3.0);
    CHECK(moved.has_value() && moved->index != 0);
    CHECK(dqn.arrival_state(prompt, gpus, 0.0, &env)->dqn_action_mask[6].item<bool>());
}

TEST(joint_dqn_masks_models_and_trains) {
    const auto pool = default_llm_pool();  // Small, Medium, Large
    FixedModelDqnRouting routing{pool.front(), 3.0};
    routing.require_free_slot = true;
    routing.hybrid_active_first = true;
    routing.joint_models = pool;
    DQNAllocator dqn(0.3, 0.995, 0.01, 0.95, 1e-3, 2, 100, 5, 8, 0.0, 42, routing);
    auto gpus = create_gpu_pool(1, 1, 1);
    const Prompt prompt{0, 0.0, 0.5, 256};
    EnvObservation env;
    for (int id = 0; id < 3; ++id) env.gpus[id].power_state = "idle";
    const auto mask = dqn.arrival_state(prompt, gpus, 0.0, &env)->dqn_action_mask;
    CHECK(mask.size(0) == 21);  // 3 models x 6 GPU groups + 3 hybrid actions
    // The large model fits only the large GPU: its small-GPU group is masked.
    CHECK(!mask[2 * 6 + 3].item<bool>());
    CHECK(mask[2 * 6 + 5].item<bool>());
    CHECK(mask[0].item<bool>() && mask[6].item<bool>());

    PromptGenerator gen(0.5, 0.2, 0.2, 256, 42);
    auto requests = gen.generate(30);
    BatchedSimulator sim(gpus, pool);
    const auto results = sim.run(dqn, requests, true);
    CHECK(results.size() == requests.size());
    CHECK(dqn.replay_size() == requests.size());
    for (const auto& job : results) CHECK(job.llm.fits_on(job.gpu));
}

TEST(dqn_extensions_train_on_joint_routing) {
    const auto pool = default_llm_pool();
    auto gpus = create_gpu_pool(1, 1, 1);
    PromptGenerator gen(0.5, 0.2, 0.05, 256, 42);
    const auto requests = gen.generate(60);
    for (int variant = 0; variant < 3; ++variant) {
        FixedModelDqnRouting routing{pool.front(), 3.0};
        routing.require_free_slot = true;
        routing.hybrid_active_first = true;
        routing.joint_models = pool;
        DQNAllocator dqn(0.3, 0.995, 0.01, 0.95, 1e-3, 8, 200, 5, 16, 0.641, 42, routing);
        DqnExtensions ext;
        ext.dueling = true;
        ext.prioritized = variant != 1;
        ext.n_step = variant == 0 ? 1 : 3;
        ext.quantiles = variant == 2 ? 8 : 0;
        dqn.set_extensions(ext);
        BatchedSimulator sim(gpus, pool);
        CHECK(sim.run(dqn, requests, true).size() == requests.size());
        // One stored transition per decision, n-step queue flushed at the end.
        CHECK(dqn.replay_size() == requests.size());
        dqn.reset_for_episode();
        dqn.evaluation_mode = true;
        BatchedSimulator eval(gpus, pool);
        CHECK(eval.run(dqn, requests, false).size() == requests.size());
    }
}

TEST(dqn_teacher_mode_reproduces_heuristic_and_learns) {
    const auto pool = default_llm_pool();
    auto gpus = create_gpu_pool(1, 1, 1);
    PromptGenerator gen(0.5, 0.2, 0.05, 256, 7);
    const auto requests = gen.generate(60);
    FixedModelDqnRouting routing{pool.front(), 3.0};
    routing.require_free_slot = true;
    routing.hybrid_active_first = true;
    routing.joint_models = pool;
    DQNAllocator dqn(0.3, 0.995, 0.01, 0.95, 1e-3, 8, 200, 5, 16, 0.641, 42, routing);
    DqnExtensions ext;
    ext.n_step = 3;
    ext.cql_alpha = 1.0;
    dqn.set_extensions(ext);
    ModelRuleAllocator teacher(ModelRule::adequate, GpuRule::active_first, 3.0, 0.6);
    dqn.set_teacher(&teacher);
    BatchedSimulator taught(gpus, pool);
    const auto with_teacher = taught.run(dqn, requests, true);
    BatchedSimulator alone(gpus, pool);
    const auto heuristic = alone.run(teacher, requests, false);
    // The teacher acts, so placements and quality match the heuristic exactly.
    CHECK(with_teacher.size() == heuristic.size());
    double q_teacher = 0.0, q_heuristic = 0.0;
    for (const auto& job : with_teacher) q_teacher += job.quality;
    for (const auto& job : heuristic) q_heuristic += job.quality;
    CHECK(std::abs(q_teacher - q_heuristic) < 1e-9);
    CHECK(dqn.teacher_matched() > 0);
    CHECK(dqn.teacher_matched() + dqn.teacher_unmatched() == requests.size());
    CHECK(dqn.replay_size() == dqn.teacher_matched());
}

TEST(latency_prediction_waits_for_other_model_to_drain) {
    const auto pool = default_llm_pool();
    const GPU gpu(0, Size::LARGE);
    const Prompt prompt{0, 0.0, 0.5, 256};
    GPUObservation same;
    same.power_state = "active";
    same.loaded_llm_size = Size::SMALL;
    same.active_count = 1;
    same.active_remaining_tokens = {200.0};
    GPUObservation other = same;
    other.loaded_llm_size = Size::LARGE;
    // Joining SmallLM's batch is immediate; switching from LargeLM must wait.
    CHECK(predict_fixed_model_latency(prompt, gpu, pool[0], 0.0, other) >
          predict_fixed_model_latency(prompt, gpu, pool[0], 0.0, same) + 1.0);
}

TEST(quality_rule_picks_smallest_adequate_model) {
    const auto pool = default_llm_pool();
    auto gpus = create_gpu_pool(1, 1, 1);
    EnvObservation env;
    for (int id = 0; id < 3; ++id) env.gpus[id].power_state = "idle";
    ModelRuleAllocator rule(ModelRule::adequate, GpuRule::active_first, 3.0, 0.6);
    CHECK(rule.allocate(Prompt{0, 0.0, 0.3, 256}, gpus, pool, 0.0, &env)->llm.size == Size::SMALL);
    CHECK(rule.allocate(Prompt{1, 0.0, 0.8, 256}, gpus, pool, 0.0, &env)->llm.size == Size::MEDIUM);
    CHECK(rule.allocate(Prompt{2, 0.0, 1.0, 256}, gpus, pool, 0.0, &env)->llm.size == Size::LARGE);
    CHECK(ModelRuleAllocator(ModelRule::middle, GpuRule::earliest, 3.0, 0.6).name() == "medium_earliest");
}

TEST(speed_aware_least_loaded_wakes_sleeping_gpu_when_it_is_least_loaded) {
    const std::vector<LLM> pool{default_llm_pool().front()};
    auto gpus = create_gpu_pool(1, 0, 1);
    EnvObservation env;
    env.gpus[0].power_state = "active";
    env.gpus[0].active_count = 4;
    env.gpus[1].power_state = "sleep";
    SpeedAwareLeastLoadedAllocator alloc;
    CHECK(alloc.allocate(Prompt{0, 0.0, 0.3, 256}, gpus, pool, 0.0, &env)->gpu->id == 1);
    env.gpus[0].active_count = 0;  // an empty small GPU vs an empty, much faster large one
    CHECK(alloc.allocate(Prompt{1, 0.0, 0.3, 256}, gpus, pool, 0.0, &env)->gpu->id == 1);
}

TEST(physics_overrides_scale_wake_and_batch_slowdown) {
    const GPU gpu(0, Size::MEDIUM);
    const LLM model = default_llm_pool().front();
    const double wake = gpu.wake_up_latency(), step = decode_step_duration(model, gpu, 5);
    physics().wake_scale = 2.0;
    physics().batch_slowdown = 0.24;
    CHECK(std::abs(gpu.wake_up_latency() - 2.0 * wake) < 1e-12);
    CHECK(decode_step_duration(model, gpu, 5) > step);
    physics() = PhysicsOverrides{};
    CHECK(gpu.wake_up_latency() == wake && decode_step_duration(model, gpu, 5) == step);
}

TEST(dqn_masked_training_handles_successors_and_terminal_drain) {
    const std::vector<LLM> pool{default_llm_pool().front()};
    const auto gpus = create_gpu_pool(1, 1, 1);
    DQNAllocator dqn(0.3, 0.995, 0.01, 0.95, 1e-3, 2, 100, 5, 8, 0.0, 42,
                     FixedModelDqnRouting{pool.front(), 3.0});
    PromptGenerator gen(0.5, 0.2, 0.2, 256, 42);
    auto requests = gen.generate(20);
    BatchedSimulator training(gpus, pool);
    CHECK(training.run(dqn, requests, true).size() == requests.size());
    CHECK(dqn.replay_size() == requests.size());
    CHECK(training.arrival_transitions.back().terminal);
    dqn.reset_for_episode();
    dqn.evaluation_mode = true;
    BatchedSimulator evaluation(gpus, pool);
    const auto results = evaluation.run(dqn, requests);
    CHECK(results.size() == requests.size());
    for (const auto& job : results) CHECK(job.latency <= 3.0);
}

TEST(batched_deadline_miss_penalty_is_charged_once_on_completion) {
    RewardWeights weights;
    weights.energy = weights.latency = weights.quality_loss = 0.0;
    weights.deadline_s = 0.12;
    weights.deadline_miss_penalty = 100.0;
    const std::vector<LLM> pool{default_llm_pool().front()};
    const std::vector<Prompt> prompts{{0, 0.0, 0.5, 16}, {1, 0.2, 0.5, 1024}};
    BatchedSimulator sim(create_gpu_pool(1, 0, 0), pool, BatchedConfig{weights});
    AlwaysSmallAllocator allocator;
    const auto results = sim.run(allocator, prompts);
    CHECK(results.size() == 2);
    CHECK_CLOSE(results[0].reward, 0.0, 1e-9);
    CHECK_CLOSE(results[1].reward, -100.0, 1e-9);
    CHECK_CLOSE(sim.arrival_transitions.front().service_cost, 0.0, 1e-9);
    CHECK_CLOSE(sim.arrival_transitions.back().service_cost, 100.0, 1e-9);
}

TEST(decision_credit_charges_the_deadline_penalty_to_the_routing_decision) {
    // Request 1 is late; request 2 arrives while it runs. With the interval
    // reward the penalty lands on whichever decision precedes the completion;
    // with decision credit it lands on request 1's own decision.
    RewardWeights weights;
    weights.energy = weights.latency = weights.quality_loss = 0.0;
    weights.deadline_s = 0.12;
    weights.deadline_miss_penalty = 100.0;
    const std::vector<LLM> pool{default_llm_pool().front()};
    const std::vector<Prompt> prompts{{0, 0.0, 0.5, 16}, {1, 0.2, 0.5, 1024}, {2, 0.3, 0.5, 16}};
    AlwaysSmallAllocator allocator;
    BatchedSimulator interval(create_gpu_pool(1, 0, 0), pool, BatchedConfig{weights});
    interval.run(allocator, prompts);
    CHECK(interval.arrival_transitions.size() == 3);
    CHECK_CLOSE(interval.arrival_transitions[1].service_cost, 0.0, 1e-9);
    CHECK_CLOSE(interval.arrival_transitions[2].service_cost, 100.0, 1e-9);

    BatchedConfig cfg{weights};
    cfg.credit.decision_service = true;
    BatchedSimulator credited(create_gpu_pool(1, 0, 0), pool, cfg);
    credited.run(allocator, prompts);
    CHECK(credited.arrival_transitions.size() == 3);
    double total = 0.0;
    for (const auto& tr : credited.arrival_transitions) total += tr.service_cost;
    CHECK_CLOSE(total, 100.0, 1e-9);
    // Decision 1's transition is delivered when request 1 finishes, before the
    // terminal transition of decision 2 (emitted only after the drain).
    CHECK_CLOSE(credited.arrival_transitions[0].service_cost, 0.0, 1e-9);
    CHECK_CLOSE(credited.arrival_transitions[1].service_cost, 100.0, 1e-9);
    CHECK(!credited.arrival_transitions[1].terminal);
    CHECK_CLOSE(credited.arrival_transitions[2].service_cost, 0.0, 1e-9);
    CHECK(credited.arrival_transitions[2].terminal);
}

TEST(request_energy_credit_preserves_total_energy_and_trains_dqn) {
    const std::vector<LLM> pool{default_llm_pool().front()};
    const auto gpus = create_gpu_pool(1, 1, 1);
    PromptGenerator gen(0.5, 0.2, 0.05, 256, 7);
    const auto requests = gen.generate(40);
    AlwaysSmallAllocator allocator;
    BatchedSimulator plain(gpus, pool);
    plain.run(allocator, requests);
    BatchedConfig cfg;
    cfg.credit.request_energy = cfg.credit.decision_service = true;
    BatchedSimulator credited(gpus, pool, cfg);
    credited.run(allocator, requests);
    double e_plain = 0.0, e_credited = 0.0, s_plain = 0.0, s_credited = 0.0;
    for (const auto& tr : plain.arrival_transitions) { e_plain += tr.energy; s_plain += tr.service_cost; }
    for (const auto& tr : credited.arrival_transitions) { e_credited += tr.energy; s_credited += tr.service_cost; }
    CHECK(credited.arrival_transitions.size() == requests.size());
    CHECK_CLOSE(e_credited, e_plain, 1e-6 * e_plain);
    CHECK_CLOSE(s_credited, s_plain, 1e-6 * s_plain);

    DQNAllocator dqn(0.3, 0.995, 0.01, 0.95, 1e-3, 2, 100, 5, 8, 0.0, 42,
                     FixedModelDqnRouting{pool.front(), 3.0});
    BatchedSimulator training(gpus, pool, cfg);
    CHECK(training.run(dqn, requests, true).size() == requests.size());
    CHECK(dqn.replay_size() == requests.size());
    CHECK(std::count_if(training.arrival_transitions.begin(), training.arrival_transitions.end(),
                        [](const ArrivalTransitionMetrics& tr) { return tr.terminal; }) == 1);
}

TEST(dqn_gpu_features_expose_time_until_sleep) {
    const std::vector<LLM> pool{default_llm_pool().front()};
    auto gpus = create_gpu_pool(1, 1, 0);
    DQNAllocator dqn(0.3, 0.995, 0.01, 0.95, 1e-3, 2, 100, 5, 8, 0.0, 42,
                     FixedModelDqnRouting{pool.front(), 3.0});
    dqn.set_gpu_features(true);
    EnvObservation env;
    env.time = 10.0;
    GPUObservation idle;
    idle.gpu_id = gpus[0].id; idle.vram = gpus[0].vram; idle.power_state = "idle";
    idle.capacity = 8; idle.idle_since = 10.0 - 0.4 * physics().sleep_timeout;
    GPUObservation busy;
    busy.gpu_id = gpus[1].id; busy.vram = gpus[1].vram; busy.power_state = "active";
    busy.capacity = 32; busy.active_count = 8; busy.waiting_count = 8;
    env.gpus.emplace(idle.gpu_id, idle);
    env.gpus.emplace(busy.gpu_id, busy);
    Prompt prompt{0, 10.0, 0.5, 64};
    const auto vec = dqn.state_vector(prompt, gpus, 10.0, &env);
    CHECK(vec.size(0) == 18 + 8);
    auto v = vec.accessor<float, 1>();
    CHECK_CLOSE(v[18], 0.0, 1e-6);   // idle GPU: empty
    CHECK_CLOSE(v[21], 0.6, 1e-5);   // 60 % of the timeout left
    CHECK_CLOSE(v[22], 0.5, 1e-6);   // busy GPU: 16 of 32 slots
    CHECK_CLOSE(v[25], 1.0, 1e-6);   // busy: sleep clock not running

    // Trains end to end with the wider state.
    PromptGenerator gen(0.5, 0.2, 0.05, 256, 3);
    BatchedSimulator sim(gpus, pool);
    CHECK(sim.run(dqn, gen.generate(30), true).size() == 30);
    CHECK(dqn.state_dim() == 26);
}

TEST(dqn_agf_exploration_reproduces_active_gpu_first) {
    // With epsilon 1 and explore_agf 1 every training decision follows AGF,
    // so the fleet's energy matches the heuristic's on the same stream.
    const std::vector<LLM> pool{default_llm_pool().front()};
    const auto gpus = create_gpu_pool(2, 2, 1);
    PromptGenerator gen(0.5, 0.2, 0.02, 256, 11);
    const auto requests = gen.generate(200);
    ActiveGpuFirstAllocator agf(3.0);
    BatchedSimulator reference(gpus, pool);
    const auto expected = reference.run(agf, requests);
    DQNAllocator dqn(1.0, 1.0, 1.0, 0.95, 1e-3, 2, 100, 5, 8, 0.0, 42,
                     FixedModelDqnRouting{pool.front(), 3.0, true, true});
    dqn.set_explore_agf(1.0);
    BatchedSimulator guided(gpus, pool);
    const auto got = guided.run(dqn, requests, true);
    CHECK(got.size() == expected.size());
    double e_expected = 0.0, e_got = 0.0;
    for (const auto& r : expected) e_expected += r.energy;
    for (const auto& r : got) e_got += r.energy;
    CHECK_CLOSE(e_got, e_expected, 1e-9 * e_expected);
}

TEST(rate_schedule_parses_and_wraps) {
    const auto schedule = RateSchedule::parse("25:20,100:10");
    CHECK(schedule.phases.size() == 2);
    CHECK_CLOSE(schedule.period(), 30.0, 1e-12);
    CHECK_CLOSE(schedule.mean_rate(), 50.0, 1e-12);
    CHECK(schedule.at(5.0).phase == 0 && std::abs(schedule.at(5.0).left_s - 15.0) < 1e-9);
    CHECK(schedule.at(25.0).phase == 1 && schedule.at(25.0).rate == 100.0);
    CHECK(schedule.at(35.0).phase == 0);  // wraps around
    bool rejected = false;
    try { (void)RateSchedule::parse("25:0"); } catch (const std::invalid_argument&) { rejected = true; }
    CHECK(rejected);
}

TEST(scheduled_generator_follows_phase_rates_from_a_seeded_offset) {
    workload().schedule = RateSchedule::parse("20:30,200:30");
    PromptGenerator a(0.5, 0.2, 1.0, 256, 1), b(0.5, 0.2, 1.0, 256, 2);
    const auto prompts = a.generate(66000);  // about 600 s, 10 cycles
    const auto other = b.generate(50);
    workload().schedule.reset();
    std::vector<double> count(2);
    for (const auto& p : prompts) { CHECK(p.phase == 0 || p.phase == 1); count[static_cast<size_t>(p.phase)] += 1; }
    const double seconds = prompts.back().arrival_time;
    // Each phase covers half the time: observed rates within 3 %.
    CHECK(std::abs(count[0] / (seconds / 2) - 20.0) < 0.6);
    CHECK(std::abs(count[1] / (seconds / 2) - 200.0) < 6.0);
    CHECK(prompts.front().arrival_time != other.front().arrival_time);  // different offsets
}

TEST(scheduled_bursts_keep_the_mean_rate) {
    // Bursts multiply the phase rate without changing its mean. MMPP rates
    // scatter by +-15 % over 2000 s (as without a schedule), so average seeds.
    workload().schedule = RateSchedule::parse("50:20,100:20");
    double bursty_sum = 0.0;
    for (uint64_t seed = 1; seed <= 6; ++seed) {
        PromptGenerator gen(0.5, 0.2, 1.0, 256, seed, BurstProfile{8.0, 0.1, 2.0});
        const auto prompts = gen.generate(150000);
        bursty_sum += prompts.size() / prompts.back().arrival_time;
    }
    PromptGenerator smooth(0.5, 0.2, 1.0, 256, 1);
    const auto prompts = smooth.generate(150000);
    workload().schedule.reset();
    CHECK(std::abs(bursty_sum / 6.0 - 75.0) < 7.5);
    CHECK(std::abs(prompts.size() / prompts.back().arrival_time - 75.0) < 1.0);
}

TEST(adaptive_rule_matches_agf_when_calm_and_never_misses_more_under_bursts) {
    const std::vector<LLM> pool{default_llm_pool().front()};
    const auto gpus = create_gpu_pool(2, 2, 1);
    ActiveGpuFirstAllocator agf(3.0);
    ModelRuleAllocator adaptive(ModelRule::smallest, GpuRule::adaptive, 3.0, 0.0);
    CHECK(adaptive.name() == "small_adaptive");
    // Calm: every AGF placement is fast, so the two rules coincide.
    PromptGenerator calm_gen(0.5, 0.2, 0.5, 256, 3);
    const auto calm = calm_gen.generate(100);
    BatchedSimulator s1(gpus, pool), s2(gpus, pool);
    const auto r1 = s1.run(agf, calm), r2 = s2.run(adaptive, calm);
    double e1 = 0.0, e2 = 0.0;
    for (const auto& r : r1) e1 += r.energy;
    for (const auto& r : r2) e2 += r.energy;
    CHECK_CLOSE(e2, e1, 1e-9 * e1);
    // Bursts: spreading over the awake GPUs never adds misses.
    PromptGenerator burst_gen(0.5, 0.2, 0.005, 256, 4, BurstProfile{8.0, 0.1, 2.0});
    const auto bursty = burst_gen.generate(12000);
    BatchedSimulator s3(gpus, pool), s4(gpus, pool);
    const auto late = [](const std::vector<JobResult>& rs) {
        return std::count_if(rs.begin(), rs.end(), [](const JobResult& r) { return r.latency > 3.0; });
    };
    const auto l_agf = late(s3.run(agf, bursty)), l_adaptive = late(s4.run(adaptive, bursty));
    CHECK(l_agf > 0);
    CHECK(l_adaptive <= l_agf);
    BurstDetector detector;
    bool spread = false;
    for (const auto& p : bursty) spread = detector.spreading(p.arrival_time) || spread;
    CHECK(spread);
}

TEST(finite_horizon_distinguishes_identical_fleets_at_different_stages) {
    QLearningAllocator learner;
    learner.set_finite_horizon(3);
    CHECK(learner.state_space_size() == 180);
    auto gpus = create_gpu_pool(1, 1, 1);
    Prompt prompt;
    prompt.difficulty = 0.5;
    EnvObservation observation;
    observation.remaining_arrivals = 3;
    auto early = learner.arrival_state(prompt, gpus, 0.0, &observation);
    observation.remaining_arrivals = 1;
    auto late = learner.arrival_state(prompt, gpus, 0.0, &observation);
    CHECK(early->q_state != late->q_state);
    CHECK(std::get<1>(early->q_state) == 8);
    CHECK(std::get<1>(late->q_state) == 0);
    bool rejected = false;
    try { learner.observe_arrival_transition(early, -1.0, late, false, 0.0); }
    catch (const std::logic_error&) { rejected = true; }
    CHECK(rejected);
}

TEST(finite_horizon_simulator_handles_simultaneous_arrivals_and_final_drain) {
    QLearningAllocator learner(0.1, 1.0, 0.2, 0.998, 0.01, 5, 4, 3, 0.0, 42);
    learner.set_finite_horizon(3);
    std::vector<Prompt> prompts(3);
    for (int index = 0; index < 3; ++index) {
        prompts[index].id = index;
        prompts[index].difficulty = 0.5;
        prompts[index].input_tokens = 64;
    }
    BatchedSimulator simulator(create_gpu_pool(1, 1, 1), default_llm_pool());
    auto results = simulator.run(learner, prompts, true);
    CHECK(results.size() == 3);
    CHECK(simulator.arrival_transitions.size() == 3);
    CHECK(simulator.arrival_transitions.back().terminal);
    CHECK_CLOSE(simulator.arrival_transitions[0].elapsed, 0.0, 1e-12);
    std::ostringstream diagnostics;
    learner.write_visits(diagnostics);
    CHECK(diagnostics.str().find("q_value,remaining_arrivals\n") != std::string::npos);
    learner.reset_for_episode();
    learner.evaluation_mode = true;
    BatchedSimulator evaluation(create_gpu_pool(1, 1, 1), default_llm_pool());
    CHECK(evaluation.run(learner, prompts, false).size() == 3);
}

TEST(shadow_price_rises_on_violation_and_projects_at_zero) {
    EnergyShadowPrice price(100.0, 0.1, 0.01);
    price.update(1200.0, 10);
    CHECK_CLOSE(price.price(), 0.3, 1e-12);
    price.update(900.0, 10);
    CHECK_CLOSE(price.price(), 0.2, 1e-12);
    price.update(0.0, 10);
    CHECK_CLOSE(price.price(), 0.0, 1e-12);
    price.update(1000.0, 10);
    CHECK_CLOSE(price.price(), 0.0, 1e-12);
}

TEST(shadow_price_uses_arrivals_not_episode_length) {
    EnergyShadowPrice first(100.0, 0.1, 0.001);
    EnergyShadowPrice second(100.0, 0.1, 0.001);
    first.update(1200.0, 10);
    second.update(2400.0, 20);
    CHECK_CLOSE(first.price(), second.price(), 1e-12);
    bool rejected = false;
    try { first.update(0.0, 0); } catch (const std::invalid_argument&) { rejected = true; }
    CHECK(rejected);
}

TEST(q_reward_stats_separate_terminal_updates_and_use_sample_variance) {
    QLearningAllocator learner(0.25, 0.5);
    auto decision = std::make_shared<DecisionSnapshot>();
    decision->q_state = {0, 0, 0};
    decision->q_action = {Size::SMALL, "gpu_small"};
    learner.observe_arrival_transition(decision, -2.0, nullptr, true, 1.0);
    learner.observe_arrival_transition(decision, -4.0, nullptr, true, 1.0);
    CHECK_CLOSE(learner.q_value(decision->q_state, decision->q_action), -1.375, 1e-12);
    auto successor = std::make_shared<DecisionSnapshot>();
    learner.observe_arrival_transition(decision, -8.0, successor, false, 1.0);
    std::ostringstream output;
    learner.write_reward_stats(output);
    std::istringstream lines(output.str());
    std::string line;
    std::getline(lines, line);
    int groups = 0;
    while (std::getline(lines, line)) {
        std::vector<std::string> fields;
        std::istringstream row(line);
        std::string field;
        while (std::getline(row, field, ',')) fields.push_back(field);
        CHECK(fields.size() == 18);
        if (fields[5] == "1") {
            CHECK(fields[8] == "2");
            CHECK_CLOSE(std::stod(fields[9]), -3.0, 1e-12);
            CHECK_CLOSE(std::stod(fields[10]), std::sqrt(2.0), 1e-12);
            CHECK_CLOSE(std::stod(fields[11]), -4.0, 1e-12);
            CHECK_CLOSE(std::stod(fields[12]), -2.0, 1e-12);
        } else {
            CHECK(fields[8] == "1");
            CHECK_CLOSE(std::stod(fields[9]), -8.0, 1e-12);
        }
        ++groups;
    }
    CHECK(groups == 2);
    learner.evaluation_mode = true;
    learner.observe_arrival_transition(decision, -100.0, nullptr, true, 1.0);
    std::ostringstream frozen;
    learner.write_reward_stats(frozen);
    CHECK(output.str() == frozen.str());
}

TEST(q_bootstrap_and_terminal_targets_match_hand_calculation) {
    QLearningAllocator learner(1.0, 0.5);
    auto pool = default_llm_pool();
    auto gpus = create_gpu_pool(1, 1, 1);
    Prompt prompt;
    learner.allocate(prompt, gpus, pool, 0.0, nullptr);
    auto successor = std::make_shared<DecisionSnapshot>();
    successor->q_state = {4, 3, 2};
    for (const auto& action : build_actions(pool)) {
        successor->q_action = action;
        learner.observe_arrival_transition(successor, -4.0, nullptr, true, 1.0);
    }
    auto decision = std::make_shared<DecisionSnapshot>();
    decision->q_state = {0, 0, 0};
    decision->q_action = {Size::SMALL, "gpu_small"};
    std::ostringstream trace;
    learner.set_td_trace(&trace);
    learner.observe_arrival_transition(decision, -2.0, successor, false, 1.0);
    CHECK_CLOSE(learner.q_value(decision->q_state, decision->q_action), -4.0, 1e-12);
    learner.observe_arrival_transition(decision, -3.0, successor, true, 1.0);
    CHECK_CLOSE(learner.q_value(decision->q_state, decision->q_action), -3.0, 1e-12);
    auto before = trace.str();
    CHECK(std::count(before.begin(), before.end(), '\n') == 3);
    learner.evaluation_mode = true;
    learner.observe_arrival_transition(decision, -100.0, nullptr, true, 1.0);
    CHECK(trace.str() == before);
    CHECK_CLOSE(learner.q_value(decision->q_state, decision->q_action), -3.0, 1e-12);
    learner.set_td_trace(nullptr);
}

TEST(q_learns_known_cheapest_gpu_in_controlled_one_step_environment) {
    QLearningAllocator learner(0.2, 0.0, 1.0, 1.0, 1.0, 5, 4, 3, 0.0, 42);
    auto full_pool = default_llm_pool();
    std::vector<LLM> pool{full_pool.front()};
    auto gpus = create_gpu_pool(1, 1, 1);
    Prompt prompt;
    prompt.difficulty = 0.5;
    std::map<Size, int> choices;
    for (int episode = 0; episode < 1000; ++episode) {
        learner.reset_for_episode();
        auto decision = learner.allocate(prompt, gpus, pool, 0.0, nullptr);
        CHECK(decision.has_value());
        ++choices[decision->gpu->vram];
        double cost = decision->gpu->vram == Size::SMALL ? 1.0 :
                      decision->gpu->vram == Size::MEDIUM ? 5.0 : 9.0;
        learner.observe_arrival_transition(learner.pop_last_decision(), -cost, nullptr, true, 1.0);
    }
    CHECK(choices[Size::SMALL] > 0);
    CHECK(choices[Size::MEDIUM] > 0);
    CHECK(choices[Size::LARGE] > 0);
    learner.evaluation_mode = true;
    for (int trial = 0; trial < 20; ++trial) {
        auto decision = learner.allocate(prompt, gpus, pool, 0.0, nullptr);
        CHECK(decision.has_value());
        CHECK(decision->gpu->vram == Size::SMALL);
    }
}

TEST(q_batched_state_tracks_real_work_and_detects_low_fill) {
    QLearningAllocator learner;
    auto gpus = create_gpu_pool(2, 2, 1);
    Prompt prompt;
    prompt.difficulty = 0.5;
    EnvObservation observation;
    for (const auto& gpu : gpus) {
        GPUObservation state;
        state.gpu_id = gpu.id;
        state.capacity = 96;
        observation.gpus.emplace(gpu.id, state);
    }
    auto state = [&]() { return learner.arrival_state(prompt, gpus, 10.0, &observation)->q_state; };
    auto empty = state();
    CHECK(std::get<1>(empty) == 0);
    CHECK(std::get<2>(empty) == 0);
    observation.gpus.begin()->second.active_count = 1;
    auto light = state();
    CHECK(std::get<1>(light) == 1);
    CHECK(std::get<2>(light) == 1);
    observation.gpus.begin()->second.active_count = 96;
    CHECK(std::get<2>(state()) == 2);
    observation.gpus.begin()->second.active_count = 0;
    observation.gpus.begin()->second.waiting_count = 1;
    CHECK(std::get<1>(state()) == 3);
    CHECK(std::get<2>(state()) == 0);
    observation.gpus.begin()->second.waiting_count = 0;
    for (auto& gpu : gpus) gpu.busy_until = 1000.0;
    CHECK(state() == empty);
    auto legacy = learner.arrival_state(prompt, gpus, 10.0, nullptr)->q_state;
    CHECK(std::get<1>(legacy) == 3);
}

TEST(q_coverage_is_complete_and_frozen_during_evaluation) {
    QLearningAllocator learner;
    auto pool = default_llm_pool();
    auto gpus = create_gpu_pool(1, 1, 1);
    PromptGenerator generator(0.5, 0.2, 0.3, 128, 42);
    auto prompts = generator.generate(12);
    BatchedSimulator training(gpus, pool);
    training.run(learner, prompts, true);
    std::ostringstream before;
    learner.write_visits(before);
    auto csv = before.str();
    CHECK(std::count(csv.begin(), csv.end(), '\n') == 1081);
    learner.reset_for_episode();
    learner.evaluation_mode = true;
    BatchedSimulator evaluation(gpus, pool);
    evaluation.run(learner, prompts, false);
    std::ostringstream after;
    learner.write_visits(after);
    CHECK(before.str() == after.str());
}

TEST(consolidate_small_ignores_load_and_uses_stable_lowest_tier) {
    auto pool = default_llm_pool();
    std::reverse(pool.begin(), pool.end());
    std::vector<GPU> gpus = {GPU(5, Size::LARGE), GPU(3, Size::SMALL), GPU(1, Size::SMALL)};
    gpus.back().busy_until = 1000.0;
    ConsolidateSmallAllocator allocator;
    Prompt prompt;
    auto decision = allocator.allocate(prompt, gpus, pool, 0.0, nullptr);
    CHECK(decision.has_value());
    CHECK(decision->gpu->id == 1);
    CHECK(decision->llm.size == Size::SMALL);
    std::vector<GPU> fallback = {GPU(5, Size::LARGE), GPU(3, Size::MEDIUM)};
    decision = allocator.allocate(prompt, fallback, pool, 0.0, nullptr);
    CHECK(decision.has_value());
    CHECK(decision->gpu->id == 3);
    std::vector<GPU> empty;
    CHECK(!allocator.allocate(prompt, empty, pool, 0.0, nullptr).has_value());
}

TEST(arrival_transition_uses_next_prompt_state) {
    class RecordingLearner : public QLearningAllocator {
    public:
        int transitions = 0;
        int terminals = 0;
        int next_difficulty_bin = -1;
        void observe_arrival_transition(const std::shared_ptr<DecisionSnapshot>& decision,
            double reward, const std::shared_ptr<DecisionSnapshot>& successor,
            bool done, double elapsed) override {
            ++transitions;
            if (done) ++terminals;
            else {
                CHECK(successor != nullptr);
                next_difficulty_bin = std::get<0>(successor->q_state);
            }
            QLearningAllocator::observe_arrival_transition(decision, reward, successor, done, elapsed);
        }
    };
    RecordingLearner learner;
    Prompt easy;
    easy.difficulty = 0.1;
    easy.input_tokens = 128;
    Prompt hard = easy;
    hard.id = 1;
    hard.arrival_time = 0.1;
    hard.difficulty = 1.0;
    BatchedSimulator simulator(create_gpu_pool(1, 1, 1), default_llm_pool());
    simulator.run(learner, {easy, hard}, true);
    CHECK(learner.transitions == 2);
    CHECK(learner.terminals == 1);
    CHECK(learner.next_difficulty_bin == 4);
}

TEST(arrival_rewards_cover_idle_wake_and_terminal_drain) {
    auto pool = default_llm_pool();
    BatchedConfig config{RewardWeights::profile("energy")};
    config.sleep_timeout = 0.1;
    BatchedSimulator simulator(create_gpu_pool(1, 1, 1), pool, config);
    Prompt first;
    first.input_tokens = 64;
    first.difficulty = 0.4;
    first.arrival_time = 1.0;
    Prompt second = first;
    second.id = 1;
    second.arrival_time = 20.0;
    Prompt third = second;
    third.id = 2;
    AlwaysSmallAllocator allocator(42);
    auto results = simulator.run(allocator, {first, second, third});
    CHECK(results.size() == 3);
    CHECK(simulator.arrival_transitions.size() == 3);
    CHECK(simulator.arrival_transitions.back().terminal);
    CHECK(simulator.arrival_transitions.back().elapsed > 0.0);
    CHECK_CLOSE(simulator.arrival_transitions[1].elapsed, 0.0, 1e-9);
    CHECK(simulator.sleep_energy > 0.0);
    CHECK(simulator.wake_energy > 0.0);
    double interval_energy = 0.0, interval_reward = 0.0;
    for (const auto& transition : simulator.arrival_transitions) {
        interval_energy += transition.energy;
        interval_reward += transition.reward;
    }
    double job_energy = 0.0, job_reward = 0.0;
    for (const auto& result : results) {
        job_energy += result.energy;
        job_reward += result.reward;
    }
    double physical = simulator.active_energy + simulator.idle_energy +
                      simulator.sleep_energy + simulator.wake_energy;
    CHECK_CLOSE(interval_energy, physical, 1e-7);
    CHECK_CLOSE(job_energy, physical, 1e-7);
    CHECK_CLOSE(interval_reward, job_reward, 1e-7);
    CHECK_CLOSE(simulator.total_idle_energy, 0.0, 1e-7);
}

TEST(energy_integrates_changing_batches_without_double_charging) {
    auto pool = default_llm_pool();
    GPU gpu(0, Size::SMALL);
    BatchedConfig config;
    config.power_management = false;
    Prompt short_prompt;
    short_prompt.id = 0;
    short_prompt.input_tokens = 16;
    short_prompt.difficulty = 0.4;
    Prompt long_prompt = short_prompt;
    long_prompt.id = 1;
    long_prompt.input_tokens = 1024;
    BatchedSimulator simulator({gpu}, pool, config);
    AlwaysSmallAllocator allocator(42);
    auto results = simulator.run(allocator, {short_prompt, long_prompt});
    CHECK(results.size() == 2);
    double total = 0.0;
    double short_end = 0.0, long_end = 0.0;
    for (const auto& result : results) {
        total += result.energy;
        if (result.prompt.id == 0) short_end = result.end_time;
        else long_end = result.end_time;
    }
    int capacity = gpu.kv_cache_slots(pool[0]);
    double expected = short_end * step_power(gpu, 2, capacity) +
                      (long_end - short_end) * step_power(gpu, 1, capacity);
    CHECK_CLOSE(total, expected, 1e-7);
    CHECK_CLOSE(simulator.total_idle_energy, 0.0, 1e-7);
    CHECK_CLOSE(simulator.accounting_error, 0.0, 1e-7);
}

TEST(frozen_dqn_evaluation_is_repeatable_and_preserves_replay) {
    auto pool = default_llm_pool();
    auto gpus = create_gpu_pool(1, 1, 1);
    PromptGenerator generator(0.5, 0.2, 0.3, 128, 42);
    auto prompts = generator.generate(12);
    DQNAllocator allocator(1.0, 0.995, 0.01, 0.95, 1e-3, 8, 200, 50, 64, 0.0, 42);
    BatchedSimulator training(gpus, pool);
    training.run(allocator, prompts, true);
    auto replay_before = allocator.replay_size();
    CHECK(replay_before == prompts.size());
    auto epsilon_before = allocator.epsilon();
    allocator.reset_for_episode();
    allocator.evaluation_mode = true;
    BatchedSimulator first(gpus, pool), second(gpus, pool);
    auto first_results = first.run(allocator, prompts, false);
    allocator.reset_for_episode();
    auto second_results = second.run(allocator, prompts, false);
    CHECK(first_results.size() == second_results.size());
    for (size_t index = 0; index < first_results.size(); ++index) {
        CHECK(first_results[index].gpu.id == second_results[index].gpu.id);
        CHECK(first_results[index].llm.name == second_results[index].llm.name);
        CHECK_CLOSE(first_results[index].reward, second_results[index].reward, 1e-9);
    }
    CHECK(allocator.replay_size() == replay_before);
    CHECK_CLOSE(allocator.epsilon(), epsilon_before, 1e-12);
}

// --------------- domain: KV-cache --------------------------------------
TEST(kv_bigger_gpu_more_slots) {
    auto pool = default_llm_pool();
    const LLM& small_llm = pool[0];
    int s = GPU(0, Size::SMALL).kv_cache_slots(small_llm);
    int m = GPU(1, Size::MEDIUM).kv_cache_slots(small_llm);
    int l = GPU(2, Size::LARGE).kv_cache_slots(small_llm);
    CHECK(s < m && m < l);
}

TEST(kv_bigger_model_fewer_slots) {
    GPU g(0, Size::LARGE);
    auto pool = default_llm_pool();
    CHECK(g.kv_cache_slots(pool[0]) > g.kv_cache_slots(pool[2]));
}

TEST(kv_slots_at_least_one) {
    GPU g(0, Size::SMALL);
    for (const auto& llm : default_llm_pool()) {
        if (llm.fits_on(g)) CHECK(g.kv_cache_slots(llm) >= 1);
    }
}

// --------------- throughput physics ------------------------------------
TEST(tp_throughput_increases_with_batch) {
    auto pool = default_llm_pool();
    GPU g(0, Size::LARGE);
    const LLM& llm = pool[2];
    double prev = 0.0;
    for (int b : {1, 2, 4, 8, 16, 32}) {
        double tps = batch_tokens_per_sec(llm, g, b);
        CHECK(tps > prev);
        prev = tps;
    }
}

TEST(tp_throughput_sublinear) {
    auto pool = default_llm_pool();
    GPU g(0, Size::LARGE);
    const LLM& llm = pool[2];
    double t8 = batch_tokens_per_sec(llm, g, 8);
    double t16 = batch_tokens_per_sec(llm, g, 16);
    CHECK(t16 < 2 * t8);
}

TEST(tp_energy_per_token_drops_with_batch) {
    auto pool = default_llm_pool();
    GPU g(0, Size::LARGE);
    const LLM& llm = pool[2];
    int cap = g.kv_cache_slots(llm);
    double dt = 0.05;
    auto e_per_token = [&](int b) {
        double power = step_power(g, b, cap);
        double step = decode_step_duration(llm, g, b);
        double tokens_tick = (dt / step) * b;
        return (power * dt) / tokens_tick;
    };
    CHECK(e_per_token(8) < e_per_token(1));
    CHECK(e_per_token(32) < e_per_token(8));
}

TEST(tp_step_power_bounds) {
    GPU g(0, Size::LARGE);
    int cap = g.kv_cache_slots(default_llm_pool()[2]);
    CHECK(step_power(g, 0, cap) == g.idle_power());
    CHECK(step_power(g, cap, cap) <= g.active_power() + 1e-6);
}

// --------------- simulator behaviour -----------------------------------
TEST(bsim_runs_and_completes_all) {
    auto gpus = create_gpu_pool(2, 2, 1);
    auto pool = default_llm_pool();
    BatchedSimulator sim(gpus, pool, BatchedConfig());
    PromptGenerator gen(0.5, 0.2, 0.3, 256, 42);
    auto prompts = gen.generate(80);
    LeastLoadedAllocator a;
    auto results = sim.run(a, prompts);
    CHECK((int)results.size() + sim.dropped == 80);
    for (const auto& r : results) {
        CHECK(r.latency >= 0);
        CHECK(r.energy >= 0);
        CHECK(r.quality >= 0 && r.quality <= 1);
    }
}

TEST(bsim_continuous_admission_batches) {
    GPU gpu(0, Size::LARGE);
    auto full = default_llm_pool();
    std::vector<LLM> pool = {full[2]};  // only LargeLM
    BatchedSimulator sim({gpu}, pool, BatchedConfig());
    std::vector<Prompt> prompts;
    for (int i = 0; i < 10; ++i) {
        Prompt p; p.id = i; p.arrival_time = 0.0; p.difficulty = 0.9; p.input_tokens = 128;
        prompts.push_back(p);
    }
    LeastLoadedAllocator a;
    auto results = sim.run(a, prompts);
    CHECK(results.size() == 10);
    double makespan = 0.0;
    for (const auto& r : results) makespan = std::max(makespan, r.end_time);
    int solo_tokens = compute_output_tokens(prompts[0], pool[0]);
    double solo_time = solo_tokens / pool[0].base_speed;
    CHECK(makespan < 10 * solo_time);
}

TEST(bsim_dropped_when_no_compatible_gpu) {
    auto gpus = create_gpu_pool(2, 0, 0);  // only small GPUs
    auto pool = default_llm_pool();
    BatchedSimulator sim(gpus, pool, BatchedConfig());
    Prompt hard; hard.difficulty = 0.95; hard.input_tokens = 128;
    DifficultyAllocator a(1);
    auto results = sim.run(a, {hard});
    CHECK(sim.dropped == 1);
    CHECK(results.empty());
}

TEST(bsim_metrics_compatible) {
    auto gpus = create_gpu_pool(2, 2, 1);
    auto pool = default_llm_pool();
    BatchedConfig cfg{RewardWeights::profile("energy")};
    BatchedSimulator sim(gpus, pool, cfg);
    PromptGenerator gen(0.5, 0.2, 0.3, 256, 7);
    auto prompts = gen.generate(60);
    LeastLoadedAllocator a;
    auto results = sim.run(a, prompts);
    auto m = aggregate("least_loaded", results, sim.total_idle_energy, sim.dropped);
    CHECK(m.n_jobs == (int)results.size());
    CHECK(m.system_energy >= m.total_energy);
    CHECK(m.mean_quality > 0);
}

TEST(bsim_batching_more_efficient_than_spread) {
    auto pool = default_llm_pool();
    BatchedConfig cfg{RewardWeights::profile("energy")};

    auto gpus1 = create_gpu_pool(1, 1, 1);
    BatchedSimulator sim1(gpus1, pool, cfg);
    std::vector<Prompt> bursty;
    for (int i = 0; i < 40; ++i) {
        Prompt p; p.id = i; p.arrival_time = i * 0.02; p.difficulty = 0.5; p.input_tokens = 128;
        bursty.push_back(p);
    }
    LeastLoadedAllocator a1;
    auto res1 = sim1.run(a1, bursty);

    auto gpus2 = create_gpu_pool(1, 1, 1);
    BatchedSimulator sim2(gpus2, pool, cfg);
    std::vector<Prompt> spread;
    for (int i = 0; i < 40; ++i) {
        Prompt p; p.id = i; p.arrival_time = i * 20.0; p.difficulty = 0.5; p.input_tokens = 128;
        spread.push_back(p);
    }
    LeastLoadedAllocator a2;
    auto res2 = sim2.run(a2, spread);

    double e_bursty = 0.0, e_spread = 0.0;
    for (const auto& r : res1) e_bursty += r.energy;
    for (const auto& r : res2) e_spread += r.energy;
    e_bursty /= std::max<size_t>(1, res1.size());
    e_spread /= std::max<size_t>(1, res2.size());
    CHECK(e_bursty < e_spread);
}

TEST(bsim_online_update_populates_q) {
    auto gpus = create_gpu_pool(2, 2, 1);
    auto pool = default_llm_pool();
    BatchedSimulator sim(gpus, pool, BatchedConfig());
    PromptGenerator gen(0.5, 0.2, 0.3, 256, 42);
    auto prompts = gen.generate(40);
    QLearningAllocator a(0.1, 0.95, 0.2, 0.998, 0.01, 5, 4, 3, 0.0, 42);
    sim.run(a, prompts, true);
    CHECK(a.q_size() > 0);
}

// --------------- power management --------------------------------------
TEST(pm_sleep_power_below_idle) {
    for (Size s : {Size::SMALL, Size::MEDIUM, Size::LARGE}) {
        GPU g(0, s);
        CHECK(g.sleep_power() < g.idle_power());
    }
}

TEST(pm_unused_gpus_sleep_and_save_energy) {
    auto pool = default_llm_pool();
    std::vector<Prompt> prompts;
    for (int i = 0; i < 60; ++i) {
        Prompt p; p.id = i; p.arrival_time = i * 0.3; p.difficulty = 0.4; p.input_tokens = 150;
        prompts.push_back(p);
    }
    auto gpus_pm = create_gpu_pool(4, 4, 2);
    BatchedConfig cfg_pm; cfg_pm.power_management = true; cfg_pm.sleep_timeout = 3.0;
    BatchedSimulator sim_pm(gpus_pm, pool, cfg_pm);
    LeastLoadedAllocator a1;
    auto res_pm = sim_pm.run(a1, prompts);
    double e_pm = sim_pm.total_idle_energy;
    for (const auto& r : res_pm) e_pm += r.energy;

    auto gpus_no = create_gpu_pool(4, 4, 2);
    BatchedConfig cfg_no; cfg_no.power_management = false;
    BatchedSimulator sim_no(gpus_no, pool, cfg_no);
    LeastLoadedAllocator a2;
    auto res_no = sim_no.run(a2, prompts);
    double e_no = sim_no.total_idle_energy;
    for (const auto& r : res_no) e_no += r.energy;

    CHECK(e_pm < e_no);
}

TEST(pm_wake_up_adds_latency) {
    GPU gpu(0, Size::LARGE);
    auto full = default_llm_pool();
    std::vector<LLM> pool = {full[2]};
    BatchedConfig cfg; cfg.power_management = true; cfg.sleep_timeout = 1.0;
    BatchedSimulator sim({gpu}, pool, cfg);
    std::vector<Prompt> prompts;
    { Prompt p; p.id = 0; p.arrival_time = 0.0; p.difficulty = 0.9; p.input_tokens = 64; prompts.push_back(p); }
    { Prompt p; p.id = 1; p.arrival_time = 50.0; p.difficulty = 0.9; p.input_tokens = 64; prompts.push_back(p); }
    LeastLoadedAllocator a;
    auto results = sim.run(a, prompts);
    CHECK(results.size() == 2);
    const JobResult* second = nullptr;
    for (const auto& r : results) if (r.prompt.id == 1) second = &r;
    CHECK(second != nullptr);
    CHECK(second->latency >= gpu.wake_up_latency() * 0.5);
}

// --------------- objective correctness ---------------------------------
TEST(obj_quality_objective_rewards_quality) {
    auto pool = default_llm_pool();
    BatchedConfig cfg{RewardWeights::profile("quality")};
    cfg.power_management = true; cfg.sleep_timeout = 5.0;
    std::vector<Prompt> prompts;
    for (int i = 0; i < 150; ++i) {
        Prompt p; p.id = i; p.arrival_time = i * 0.3; p.difficulty = 0.5; p.input_tokens = 200;
        prompts.push_back(p);
    }
    auto eval = [&](std::unique_ptr<Allocator> a) {
        auto gpus = create_gpu_pool(4, 4, 2);
        BatchedSimulator sim(gpus, pool, cfg);
        auto res = sim.run(*a, prompts);
        return aggregate(a->name(), res, sim.total_idle_energy, sim.dropped);
    };
    auto large = eval(std::make_unique<AlwaysLargeAllocator>(1));
    auto small = eval(std::make_unique<AlwaysSmallAllocator>(1));
    CHECK(large.mean_quality > small.mean_quality);
    CHECK(large.mean_reward > small.mean_reward);
}

// --------------- wake_sleeping action ----------------------------------
static EnvObservation mk_env(const std::vector<GPU>& gpus,
                             const std::vector<int>& sleeping_ids) {
    EnvObservation env;
    env.time = 0.0;
    for (const auto& g : gpus) {
        GPUObservation o;
        o.gpu_id = g.id;
        o.vram = g.vram;
        bool asleep = std::find(sleeping_ids.begin(), sleeping_ids.end(), g.id) != sleeping_ids.end();
        o.power_state = asleep ? "sleep" : "idle";
        o.active_count = 0;
        o.capacity = g.kv_cache_slots(default_llm_pool()[0]);
        o.waiting_count = 0;
        env.gpus.emplace(g.id, o);
    }
    return env;
}

TEST(ws_registered_in_action_space) {
    bool found = std::find(kGpuStrategies.begin(), kGpuStrategies.end(),
                           "wake_sleeping") != kGpuStrategies.end();
    CHECK(found);
    CHECK(build_actions(default_llm_pool()).size() == 18);
}

TEST(ws_picks_sleeping_gpu) {
    auto gpus = create_gpu_pool(2, 2, 1);
    auto pool = default_llm_pool();
    const LLM& small = pool[0];
    auto env = mk_env(gpus, {1});
    GPU* picked = pick_gpu(gpus, small, "wake_sleeping", &env);
    CHECK(picked != nullptr);
    CHECK(picked->id == 1);
}

TEST(ws_fallback_least_loaded_when_none_sleeping) {
    auto gpus = create_gpu_pool(2, 2, 1);
    auto pool = default_llm_pool();
    const LLM& small = pool[0];
    for (auto& g : gpus) g.busy_until = 100.0;
    gpus[0].busy_until = 1.0;
    auto env = mk_env(gpus, {});
    GPU* picked = pick_gpu(gpus, small, "wake_sleeping", &env);
    CHECK(picked != nullptr && picked->id == gpus[0].id);
}

TEST(ws_fallback_without_env_state) {
    auto gpus = create_gpu_pool(2, 2, 1);
    auto pool = default_llm_pool();
    const LLM& small = pool[0];
    for (auto& g : gpus) g.busy_until = 100.0;
    gpus[2].busy_until = 1.0;
    GPU* picked = pick_gpu(gpus, small, "wake_sleeping", nullptr);
    CHECK(picked != nullptr && picked->id == gpus[2].id);
}

// --------------- tier targeting ----------------------------------------
TEST(tier_targets_requested_tier) {
    auto gpus = create_gpu_pool(2, 2, 1);
    auto pool = default_llm_pool();
    const LLM& small = pool[0];
    GPU* ps = pick_gpu(gpus, small, "gpu_small", nullptr);
    GPU* pm = pick_gpu(gpus, small, "gpu_medium", nullptr);
    GPU* pl = pick_gpu(gpus, small, "gpu_large", nullptr);
    CHECK(ps && ps->vram == Size::SMALL);
    CHECK(pm && pm->vram == Size::MEDIUM);
    CHECK(pl && pl->vram == Size::LARGE);
}

TEST(tier_graceful_fallback_incompatible) {
    auto gpus = create_gpu_pool(2, 2, 1);
    auto pool = default_llm_pool();
    const LLM& large = pool[2];
    GPU* picked = pick_gpu(gpus, large, "gpu_small", nullptr);
    CHECK(picked != nullptr);
    CHECK(picked->vram == Size::LARGE);  // fallback respects fits_on
}

TEST(tier_action_to_decision_valid_for_all) {
    auto gpus = create_gpu_pool(2, 2, 1);
    auto pool = default_llm_pool();
    for (const auto& action : build_actions(pool)) {
        auto d = action_to_decision(action, gpus, pool, nullptr);
        CHECK(d.has_value());
        CHECK(d->llm.fits_on(*d->gpu));
    }
}

// --------------- SMDP sojourn discount ---------------------------------
TEST(smdp_effective_gamma_default_fixed) {
    QLearningAllocator ql(0.1, 0.9, 0.2, 0.998, 0.01, 5, 4, 3, 0.0, 0);
    CHECK_CLOSE(ql.effective_gamma(0.5), 0.9, 1e-12);
    CHECK_CLOSE(ql.effective_gamma(10.0), 0.9, 1e-12);
    CHECK_CLOSE(ql.effective_gamma(std::nullopt), 0.9, 1e-12);
}

TEST(smdp_effective_gamma_sojourn_dependent) {
    QLearningAllocator ql(0.1, 0.95, 0.2, 0.998, 0.01, 5, 4, 3, 0.2, 0);
    CHECK_CLOSE(ql.effective_gamma(1.0), std::exp(-0.2), 1e-9);
    CHECK_CLOSE(ql.effective_gamma(5.0), std::exp(-1.0), 1e-9);
    CHECK(ql.effective_gamma(5.0) < ql.effective_gamma(1.0));
    CHECK_CLOSE(ql.effective_gamma(std::nullopt), 0.95, 1e-12);
}

TEST(smdp_qlearning_trains_with_beta_d) {
    auto pool = default_llm_pool();
    auto gpus = create_gpu_pool(2, 2, 1);
    PromptGenerator gen(0.5, 0.2, 1.0, 256, 4);
    auto prompts = gen.generate(40);
    QLearningAllocator ql(0.1, 0.95, 0.2, 0.998, 0.01, 5, 4, 3, 0.1, 4);
    BatchedSimulator sim(gpus, pool, BatchedConfig());
    sim.run(ql, prompts, true);
    CHECK(ql.q_size() > 0);
}

TEST(smdp_dqn_effective_gamma_and_training) {
    DQNAllocator dqn(0.3, 0.995, 0.01, 0.95, 1e-3, 8, 200, 50, 64, 0.2, 0);
    CHECK_CLOSE(dqn.effective_gamma(2.0), std::exp(-0.4), 1e-6);
    CHECK_CLOSE(dqn.effective_gamma(std::nullopt), 0.95, 1e-12);
    auto pool = default_llm_pool();
    auto gpus = create_gpu_pool(2, 2, 1);
    PromptGenerator gen(0.5, 0.2, 1.0, 256, 5);
    auto prompts = gen.generate(60);
    BatchedSimulator sim(gpus, pool, BatchedConfig());
    sim.run(dqn, prompts, true);
    CHECK(dqn.replay_size() > 0);
}

// --------------- learner integration -----------------------------------
TEST(integ_qlearning_learns_on_batched) {
    auto pool = default_llm_pool();
    auto gpus = create_gpu_pool(2, 2, 1);
    PromptGenerator gen(0.5, 0.2, 1.0, 256, 11);
    auto prompts = gen.generate(60);
    QLearningAllocator a(0.1, 0.95, 0.2, 0.998, 0.01, 5, 4, 3, 0.0, 42);
    BatchedSimulator sim(gpus, pool, BatchedConfig());
    sim.run(a, prompts, true);
    CHECK(a.q_size() > 0);
}

TEST(integ_dqn_learns_on_batched) {
    auto pool = default_llm_pool();
    auto gpus = create_gpu_pool(2, 2, 1);
    PromptGenerator gen(0.5, 0.2, 1.0, 256, 11);
    auto prompts = gen.generate(80);
    DQNAllocator a(0.3, 0.995, 0.01, 0.95, 1e-3, 16, 500, 50, 64, 0.0, 42);
    BatchedSimulator sim(gpus, pool, BatchedConfig());
    sim.run(a, prompts, true);
    CHECK(a.replay_size() > 0);
}

// --------------- backward compat ---------------------------------------
TEST(compat_heuristic_online_update_noop) {
    auto pool = default_llm_pool();
    auto gpus = create_gpu_pool(1, 1, 1);
    PromptGenerator gen(0.5, 0.2, 1.0, 256, 3);
    auto prompts = gen.generate(15);
    BatchedSimulator sim(gpus, pool, BatchedConfig());
    DifficultyAllocator a(1);
    auto results = sim.run(a, prompts, true);
    CHECK(!results.empty());
}

TEST(meta_switch_state_bins_cover_rates_and_awake_share) {
    CHECK(MetaSwitchAllocator::state_index(0.0, 0.0, 0.0) == 0);
    CHECK(MetaSwitchAllocator::state_index(1000.0, 1000.0, 1.0) == MetaSwitchAllocator::kStates - 1);
    CHECK(MetaSwitchAllocator::state_index(10.0, 10.0, 0.5) != MetaSwitchAllocator::state_index(100.0, 10.0, 0.5));
    CHECK(MetaSwitchAllocator::state_index(10.0, 10.0, 0.2) != MetaSwitchAllocator::state_index(10.0, 10.0, 0.9));
}

TEST(meta_switch_with_one_arm_reproduces_that_heuristic) {
    const std::vector<LLM> pool{default_llm_pool().front()};
    const auto gpus = create_gpu_pool(2, 2, 1);
    PromptGenerator gen(0.5, 0.2, 0.05, 256, 7);
    const auto prompts = gen.generate(400);
    ActiveGpuFirstAllocator agf(3.0);
    MetaSwitchAllocator meta([] {
        std::vector<std::unique_ptr<Allocator>> arms;
        arms.push_back(std::make_unique<ActiveGpuFirstAllocator>(3.0));
        return arms;
    }, MetaSwitchOptions{}, 1);
    meta.reset_for_episode();
    BatchedSimulator s1(gpus, pool), s2(gpus, pool);
    const auto r1 = s1.run(agf, prompts), r2 = s2.run(meta, prompts, true);
    CHECK(r1.size() == r2.size());
    double e1 = 0.0, e2 = 0.0;
    for (const auto& r : r1) e1 += r.energy;
    for (const auto& r : r2) e2 += r.energy;
    CHECK_CLOSE(e2, e1, 1e-9 * e1);
    CHECK_CLOSE(meta.arm_usage().at(0), 1.0, 1e-12);
}

namespace {
// Routes with AGF and, at every arrival, simulates ahead from the real state.
struct ForkProbe : Allocator {
    ActiveGpuFirstAllocator agf{3.0};
    std::vector<double> costs;
    bool repeatable = true;
    std::optional<AllocationDecision> allocate(const Prompt& p, std::vector<GPU>& gpus,
                                               const std::vector<LLM>& pool, double t,
                                               const EnvObservation* env) override {
        if (env && env->fork) {
            ActiveGpuFirstAllocator arm(3.0);
            const std::vector<Prompt> future{p};
            const double a = env->fork->rollout(arm, future, 5.0, 3.0);
            const double b = env->fork->rollout(arm, future, 5.0, 3.0);
            repeatable = repeatable && a == b;
            costs.push_back(a);
        }
        return agf.allocate(p, gpus, pool, t, env);
    }
    std::string name() const override { return "fork_probe"; }
    bool needs_queue_details() const override { return true; }
    bool needs_fork() const override { return true; }
};
}  // namespace

TEST(simulation_fork_rollouts_leave_the_real_run_unchanged) {
    const std::vector<LLM> pool{default_llm_pool().front()};
    const auto gpus = create_gpu_pool(2, 2, 1);
    PromptGenerator gen(0.5, 0.2, 0.05, 256, 7);
    const auto prompts = gen.generate(300);
    ActiveGpuFirstAllocator agf(3.0);
    ForkProbe probe;
    BatchedSimulator s1(gpus, pool), s2(gpus, pool);
    const auto r1 = s1.run(agf, prompts), r2 = s2.run(probe, prompts);
    CHECK(r1.size() == r2.size());
    for (size_t i = 0; i < r1.size(); ++i) {
        CHECK(r1[i].prompt.id == r2[i].prompt.id);
        CHECK(r1[i].latency == r2[i].latency);
        CHECK(r1[i].energy == r2[i].energy);
    }
    CHECK(s1.wake_energy == s2.wake_energy);
    CHECK(probe.costs.size() == prompts.size());
    CHECK(probe.repeatable);
    for (double c : probe.costs) CHECK(c > 0.0);  // at least idle energy over 8 s
}

TEST(mpc_with_one_arm_reproduces_that_heuristic) {
    const std::vector<LLM> pool{default_llm_pool().front()};
    const auto gpus = create_gpu_pool(2, 2, 1);
    PromptGenerator gen(0.5, 0.2, 0.05, 256, 7);
    const auto prompts = gen.generate(300);
    ActiveGpuFirstAllocator agf(3.0);
    MpcOptions options;
    options.forecast = "persistence";
    options.horizon_s = 4.0;
    MpcAllocator mpc([] {
        std::vector<std::unique_ptr<Allocator>> arms;
        arms.push_back(std::make_unique<ActiveGpuFirstAllocator>(3.0));
        return arms;
    }, options, 1);
    mpc.reset_for_episode();
    BatchedSimulator s1(gpus, pool), s2(gpus, pool);
    const auto r1 = s1.run(agf, prompts), r2 = s2.run(mpc, prompts);
    CHECK(r1.size() == r2.size());
    double e1 = 0.0, e2 = 0.0;
    for (const auto& r : r1) e1 += r.energy;
    for (const auto& r : r2) e2 += r.energy;
    CHECK(e1 == e2);
    CHECK(mpc.switches() == 0);
    CHECK(mpc.arm_decisions().at(0) > 0);
}

TEST(mpc_robust_options_keep_a_single_arm_exact_and_reject_bad_values) {
    workload().schedule = RateSchedule::parse("10:20,60:10");
    const std::vector<LLM> pool{default_llm_pool().front()};
    PromptGenerator gen(0.5, 0.2, 1.0, 256, 5);
    const auto prompts = gen.generate(600);
    auto one_arm = [] {
        std::vector<std::unique_ptr<Allocator>> arms;
        arms.push_back(std::make_unique<ActiveGpuFirstAllocator>(3.0));
        return arms;
    };
    ActiveGpuFirstAllocator agf(3.0);
    BatchedSimulator s1(create_gpu_pool(2, 2, 1), pool);
    const auto r1 = s1.run(agf, prompts);
    double e1 = 0.0;
    for (const auto& r : r1) e1 += r.energy;
    for (const std::string forecast : {"schedule", "max"}) {
        MpcOptions options;
        options.forecast = forecast;
        options.horizon_s = 4.0;
        options.samples = 3;
        options.level_spread = 0.2;
        options.risk = "max";
        MpcAllocator mpc(one_arm, options, 1);
        mpc.reset_for_episode();
        BatchedSimulator s2(create_gpu_pool(2, 2, 1), pool);
        const auto r2 = s2.run(mpc, prompts);
        double e2 = 0.0;
        for (const auto& r : r2) e2 += r.energy;
        CHECK(r1.size() == r2.size());
        CHECK(e1 == e2);
    }
    workload().schedule.reset();
    auto rejects = [&](MpcOptions o) {
        try { MpcAllocator m(one_arm, o, 1); } catch (const std::invalid_argument&) { return true; }
        return false;
    };
    MpcOptions bad_spread; bad_spread.level_spread = 1.0;
    MpcOptions bad_risk; bad_risk.risk = "median";
    MpcOptions bad_forecast; bad_forecast.forecast = "oracle";
    CHECK(rejects(bad_spread));
    CHECK(rejects(bad_risk));
    CHECK(rejects(bad_forecast));
}

TEST(warm_floor_keeps_gpus_out_of_sleep_and_wakes_them_ahead) {
    // Sparse traffic: plain AGF lets idle GPUs sleep; a warm floor of 3 keeps
    // three GPUs up (more idle, less sleep energy) and wakes them at the start.
    struct Warm : ActiveGpuFirstAllocator {
        int k;
        explicit Warm(int floor) : ActiveGpuFirstAllocator(3.0), k(floor) {}
        int warm_floor() const override { return k; }
    };
    const std::vector<LLM> pool{default_llm_pool().front()};
    PromptGenerator gen(0.5, 0.2, 4.0, 256, 11);
    const auto prompts = gen.generate(60);  // about 4 minutes, one request per 4 s
    Warm none(0), three(3), all(5);
    BatchedSimulator a(create_gpu_pool(2, 2, 1), pool), b(create_gpu_pool(2, 2, 1), pool),
        c(create_gpu_pool(2, 2, 1), pool);
    ActiveGpuFirstAllocator plain(3.0);
    BatchedSimulator d(create_gpu_pool(2, 2, 1), pool);
    const auto ra = a.run(none, prompts), rb = b.run(three, prompts), rc = c.run(all, prompts),
        rd = d.run(plain, prompts);
    CHECK(ra.size() == rd.size());
    double ea = 0.0, ed = 0.0;
    for (const auto& r : ra) ea += r.energy;
    for (const auto& r : rd) ed += r.energy;
    CHECK(ea == ed);                          // floor 0 is the plain engine
    CHECK(b.sleep_energy < a.sleep_energy);   // fewer GPUs asleep
    CHECK(b.idle_energy > a.idle_energy);
    CHECK(c.sleep_energy < b.sleep_energy);
    CHECK(rb.size() == prompts.size() && rc.size() == prompts.size());
}

TEST(mpc_chooses_a_warm_reserve_when_offered) {
    workload().schedule = RateSchedule::parse("10:20,200:10");
    const std::vector<LLM> pool{default_llm_pool().front()};
    PromptGenerator gen(0.5, 0.2, 1.0, 256, 3);
    const auto prompts = gen.generate(2500);
    MpcOptions options;
    options.horizon_s = 10.0;
    options.samples = 1;
    options.warm_levels = {0, 5};
    auto arms = [] {
        std::vector<std::unique_ptr<Allocator>> a;
        a.push_back(std::make_unique<ActiveGpuFirstAllocator>(3.0));
        return a;
    };
    MpcAllocator mpc(arms, options, 2);
    mpc.reset_for_episode();
    RewardWeights w = RewardWeights::profile("energy");
    w.deadline_s = 3.0;
    w.deadline_miss_penalty = 108.0;
    BatchedSimulator sim(create_gpu_pool(2, 2, 1), pool, BatchedConfig{w});
    const auto results = sim.run(mpc, prompts);
    workload().schedule.reset();
    CHECK(results.size() + static_cast<size_t>(sim.dropped) == prompts.size());
    CHECK(mpc.warm_decisions().size() == 2);
    CHECK(mpc.warm_decisions().at(0) + mpc.warm_decisions().at(1) == mpc.arm_decisions().at(0));
    bool rejected = false;
    MpcOptions bad;
    bad.warm_levels = {};
    try { MpcAllocator m(arms, bad, 1); } catch (const std::invalid_argument&) { rejected = true; }
    CHECK(rejected);
}

TEST(fork_drain_charges_the_backlog_left_at_the_end) {
    // A burst on one GPU: without draining, requests still queued at the end
    // but not yet past their deadline cost nothing; draining charges them.
    const std::vector<LLM> pool{default_llm_pool().front()};
    PromptGenerator gen(0.5, 0.2, 0.005, 256, 9);
    const auto prompts = gen.generate(400);
    struct Probe : Allocator {
        ActiveGpuFirstAllocator agf{3.0};
        std::vector<Prompt> burst;
        double plain = -1.0, drained = -1.0, drained_twice = -1.0;
        std::optional<AllocationDecision> allocate(const Prompt& p, std::vector<GPU>& gpus,
                                                   const std::vector<LLM>& pool, double t,
                                                   const EnvObservation* env) override {
            if (plain < 0.0 && env && env->fork && p.id >= 100) {
                burst.assign(1, p);
                for (int i = 1; i < 300; ++i) { Prompt q = p; q.id = -i; q.arrival_time = p.arrival_time + 0.001 * i; burst.push_back(q); }
                ActiveGpuFirstAllocator a1(3.0), a2(3.0), a3(3.0);
                plain = env->fork->rollout(a1, burst, 0.5, 0.0);
                drained = env->fork->rollout(a2, burst, 0.5, 0.0, 120.0);
                drained_twice = env->fork->rollout(a3, burst, 0.5, 0.0, 120.0);
            }
            return agf.allocate(p, gpus, pool, t, env);
        }
        std::string name() const override { return "drain_probe"; }
        bool needs_fork() const override { return true; }
    } probe;
    RewardWeights w = RewardWeights::profile("energy");
    w.deadline_s = 3.0;
    w.deadline_miss_penalty = 108.0;
    BatchedSimulator sim(create_gpu_pool(1, 0, 0), pool, BatchedConfig{w});
    (void)sim.run(probe, prompts);
    CHECK(probe.plain > 0.0);
    CHECK(probe.drained > probe.plain + 108.0);  // at least one more charged miss
    CHECK(probe.drained == probe.drained_twice);
}

TEST(mpc_plans_with_the_schedule_and_picks_among_arms) {
    // Calm, then a long peak that one consolidated GPU cannot carry: with the
    // schedule forecast the planner must use both arms at some point.
    workload().schedule = RateSchedule::parse("10:20,200:10");
    const std::vector<LLM> pool{default_llm_pool().front()};
    PromptGenerator gen(0.5, 0.2, 1.0, 256, 3);
    const auto prompts = gen.generate(2500);
    MpcOptions options;
    options.horizon_s = 10.0;
    options.samples = 1;
    MpcAllocator mpc([] {
        std::vector<std::unique_ptr<Allocator>> arms;
        arms.push_back(std::make_unique<ActiveGpuFirstAllocator>(3.0));
        arms.push_back(std::make_unique<EarliestCompletionAllocator>());
        return arms;
    }, options, 2);
    mpc.reset_for_episode();
    RewardWeights w = RewardWeights::profile("energy");
    w.deadline_s = 3.0;
    w.deadline_miss_penalty = 108.0;
    BatchedSimulator sim(create_gpu_pool(2, 2, 1), pool, BatchedConfig{w});
    const auto results = sim.run(mpc, prompts);
    workload().schedule.reset();
    CHECK(results.size() + static_cast<size_t>(sim.dropped) == prompts.size());
    CHECK(mpc.arm_decisions().at(0) > 0);
    CHECK(mpc.arm_decisions().at(1) > 0);
    CHECK(mpc.switches() > 0);
}

TEST(meta_switch_learns_from_deferred_credit_and_prefers_the_cheaper_arm) {
    const std::vector<LLM> pool{default_llm_pool().front()};
    MetaSwitchOptions options;
    options.epsilon_decay = 0.85;
    options.min_alpha = 0.05;
    MetaSwitchAllocator meta([] {
        std::vector<std::unique_ptr<Allocator>> arms;
        arms.push_back(std::make_unique<LeastLoadedAllocator>(true));  // keeps every GPU awake
        arms.push_back(std::make_unique<ActiveGpuFirstAllocator>(3.0));
        return arms;
    }, options, 3);
    BatchedConfig config{RewardWeights::profile("energy")};
    config.credit.decision_service = config.credit.request_energy = true;
    for (int episode = 0; episode < 25; ++episode) {
        PromptGenerator gen(0.5, 0.2, 0.1, 256, 100 + episode);
        BatchedSimulator sim(create_gpu_pool(2, 2, 1), pool, config);
        meta.reset_for_episode();
        sim.run(meta, gen.generate(600), true);
        meta.end_episode();
    }
    const auto table = meta.table();
    uint64_t learned = 0;
    for (auto visits : table.visits) learned += visits;
    CHECK(learned > 25 * 20);  // ~30 segments per 60 s episode, all learned
    // With every GPU awake, keeping them busy (least loaded) is clearly worse.
    const int all_awake = MetaSwitchAllocator::state_index(10.0, 10.0, 1.0);
    CHECK(table.visits[2 * all_awake + 1] > 0);
    CHECK(meta.arm_names()[meta.greedy_arm(all_awake)] == "active_gpu_first");
    // Greedy evaluation costs at most what the better arm costs (+3%).
    const auto cost = [&](Allocator& allocator) {
        PromptGenerator gen(0.5, 0.2, 0.1, 256, 999);
        BatchedSimulator sim(create_gpu_pool(2, 2, 1), pool, config);
        double total = 0.0;
        for (const auto& r : sim.run(allocator, gen.generate(600), false)) total -= r.reward;
        return total;
    };
    meta.evaluation_mode = true;
    meta.reset_for_episode();
    LeastLoadedAllocator ll(true);
    ActiveGpuFirstAllocator agf(3.0);
    const double c_meta = cost(meta), c_ll = cost(ll), c_agf = cost(agf);
    CHECK(c_agf < c_ll);
    CHECK(c_meta <= 1.03 * std::min(c_agf, c_ll));
}

TEST(dqn_weights_round_trip_restores_the_policy) {
    FixedModelDqnRouting routing{default_llm_pool().front(), 3.0};
    DQNAllocator dqn(0.3, 0.995, 0.01, 0.95, 1e-3, 16, 500, 10, 16, 0.5, 5, routing);
    const std::vector<LLM> pool{default_llm_pool().front()};
    PromptGenerator gen(0.5, 0.2, 0.1, 256, 11);
    const auto prompts = gen.generate(150);
    BatchedSimulator first(create_gpu_pool(2, 2, 1), pool);
    dqn.reset_for_episode();
    first.run(dqn, prompts, true);
    const std::string saved = dqn.weights();
    BatchedSimulator second(create_gpu_pool(2, 2, 1), pool);
    dqn.reset_for_episode();
    second.run(dqn, prompts, true);
    CHECK(dqn.weights() != saved);
    dqn.set_weights(saved);
    CHECK(dqn.weights() == saved);
}

TEST(scheduled_switch_follows_the_cycle_time_of_each_prompt) {
    workload().schedule = RateSchedule::parse("20:10,80:10");
    PromptGenerator gen(0.5, 0.2, 1.0, 256, 5);
    const auto prompts = gen.generate(600);
    for (const auto& p : prompts) {
        CHECK(p.cycle_time >= 0.0 && p.cycle_time < 20.0);
        CHECK(static_cast<int>(workload().schedule->at(p.cycle_time).phase) == p.phase);
    }
    const std::vector<LLM> pool{default_llm_pool().front()};
    auto arms = [] {
        std::vector<std::unique_ptr<Allocator>> a;
        a.push_back(std::make_unique<ActiveGpuFirstAllocator>(3.0));
        a.push_back(std::make_unique<EarliestCompletionAllocator>());
        return a;
    };
    // An all-AGF schedule is exactly AGF.
    ScheduledSwitchAllocator same(arms, {0, 0}, 5.0);
    ActiveGpuFirstAllocator agf(3.0);
    BatchedSimulator s1(create_gpu_pool(2, 2, 1), pool), s2(create_gpu_pool(2, 2, 1), pool);
    double e1 = 0.0, e2 = 0.0;
    for (const auto& r : s1.run(agf, prompts)) e1 += r.energy;
    same.reset_for_episode();
    for (const auto& r : s2.run(same, prompts)) e2 += r.energy;
    workload().schedule.reset();
    CHECK_CLOSE(e2, e1, 1e-9 * e1);
    bool rejected = false;
    try { ScheduledSwitchAllocator bad(arms, {0, 2}, 0.0); } catch (const std::invalid_argument&) { rejected = true; }
    CHECK(rejected);
}

TEST(meta_forecast_error_changes_only_the_forecast_state) {
    workload().schedule = RateSchedule::parse("20:50,200:10");
    PromptGenerator gen(0.5, 0.2, 1.0, 256, 9);
    const auto prompts = gen.generate(1200);
    const std::vector<LLM> pool{default_llm_pool().front()};
    auto arms = [] {
        std::vector<std::unique_ptr<Allocator>> a;
        a.push_back(std::make_unique<ActiveGpuFirstAllocator>(3.0));
        a.push_back(std::make_unique<EarliestCompletionAllocator>());
        return a;
    };
    auto visited_states = [&](MetaSwitchOptions options) {
        options.forecast_s = 10.0;
        MetaSwitchAllocator meta(arms, options, 4);
        meta.reset_for_episode();
        BatchedSimulator sim(create_gpu_pool(2, 2, 1), pool);
        sim.run(meta, prompts, true);
        meta.end_episode();
        std::vector<uint64_t> per_state(MetaSwitchAllocator::kStates, 0);
        const auto table = meta.table();
        for (int s = 0; s < MetaSwitchAllocator::kStates; ++s)
            per_state[s] = table.visits[2 * s] + table.visits[2 * s + 1];
        return per_state;
    };
    const auto exact = visited_states({});
    MetaSwitchOptions shifted;
    shifted.forecast_shift_s = -15.0;
    MetaSwitchOptions noisy;
    noisy.forecast_noise = 0.5;
    const auto a = visited_states(shifted), b = visited_states(noisy);
    workload().schedule.reset();
    uint64_t n_exact = 0, n_a = 0, n_b = 0;
    for (int s = 0; s < MetaSwitchAllocator::kStates; ++s) n_exact += exact[s], n_a += a[s], n_b += b[s];
    CHECK(n_exact > 0 && n_a > 0 && n_b > 0);
    CHECK(a != exact);
    CHECK(b != exact);
}
