#include "llm_alloc/batched_simulator.hpp"
#include "llm_alloc/tiered.hpp"

#include <algorithm>
#include <cmath>
#include <optional>
#include <stdexcept>

namespace llm_alloc {

CreditOptions& credit_options() {
    static CreditOptions options;
    return options;
}

// ---------------------------------------------------------------------------
// Throughput / energy physics
// ---------------------------------------------------------------------------
double decode_step_duration(const LLM& llm, const GPU& gpu, int batch_size) {
    if (llm.moe) return tiered_step_seconds(llm, gpu, batch_size);
    double base_step = 1.0 / llm.base_speed;
    double vram_bonus = decode_vram_factor(gpu.vram, llm.size);
    double batch_penalty = 1.0 + physics().batch_slowdown * std::sqrt(static_cast<double>(std::max(1, batch_size) - 1));
    return base_step * batch_penalty / vram_bonus;
}

double batch_tokens_per_sec(const LLM& llm, const GPU& gpu, int batch_size) {
    if (batch_size <= 0) return 0.0;
    return batch_size / decode_step_duration(llm, gpu, batch_size);
}

double step_power(const LLM& llm, const GPU& gpu, int batch_size, int max_batch) {
    if (llm.moe) return tiered_step_power(llm, gpu, batch_size, max_batch);
    return step_power(gpu, batch_size, max_batch);
}

double step_power(const GPU& gpu, int batch_size, int max_batch) {
    if (batch_size <= 0) return gpu.idle_power();
    double utilisation = std::min(1.0, static_cast<double>(batch_size) / std::max(1, max_batch));
    double dynamic = (gpu.active_power() - gpu.idle_power()) * utilisation;
    return gpu.idle_power() + dynamic;
}

// ---------------------------------------------------------------------------
// Runtime structures (implementation detail)
// ---------------------------------------------------------------------------
namespace {

struct Sequence {
    Prompt prompt;
    LLM llm;
    int target_tokens = 0;
    double generated = 0.0;
    double admitted_time = 0.0;
    double overhead_energy = 0.0;
    double active_energy = 0.0;
    size_t arrival_index = 0;  // position in the arrival order (credit assignment)

    bool done() const { return generated >= target_tokens; }
};

struct GPUState {
    GPU* gpu = nullptr;
    std::optional<LLM> loaded_llm;
    std::vector<Sequence> active;
    std::vector<Sequence> waiting;
    long busy_ticks = 0;
    double energy = 0.0;

    // power management
    std::string power_state = "idle";
    double idle_since = 0.0;
    double wake_ready_at = 0.0;
    double wake_energy_pending = 0.0;

    int capacity() const {
        if (!loaded_llm.has_value()) return 0;
        return gpu->kv_cache_slots(*loaded_llm);
    }
};

// The fleet's physical state and one simulation tick, without the learning
// bookkeeping. Copyable: a copy owns its GPUs, so a planner can simulate
// ahead from any decision (rollout) without touching the real run.
class Engine final : public SimulationFork {
public:
    Engine(std::vector<GPU>& gpus, const std::vector<LLM>& llm_pool, const BatchedConfig& config)
        : gpus_(&gpus), llm_pool_(&llm_pool), cfg_(config) {
        for (GPU& g : gpus) {
            GPUState st;
            st.gpu = &g;
            states.emplace(g.id, std::move(st));
        }
    }

    Engine(const Engine& other)
        : SimulationFork(), owned_(*other.gpus_), gpus_(&owned_), llm_pool_(other.llm_pool_),
          cfg_(other.cfg_), states(other.states), t(other.t), active_energy(other.active_energy),
          idle_energy(other.idle_energy), sleep_energy(other.sleep_energy), wake_energy(other.wake_energy),
          warm_floor(other.warm_floor) {
        cfg_.record_wake_events = false;
        for (auto& kv : states) {
            auto it = std::find_if(owned_.begin(), owned_.end(), [&](const GPU& g) { return g.id == kv.first; });
            if (it == owned_.end()) throw std::logic_error("Engine copy: GPU missing");
            kv.second.gpu = &*it;
        }
    }
    Engine& operator=(const Engine&) = delete;

    double fleet_energy() const { return active_energy + idle_energy + sleep_energy + wake_energy; }
    double nonactive_energy() const { return idle_energy + sleep_energy + wake_energy; }

    bool all_empty() const {
        for (const auto& kv : states) {
            if (!kv.second.active.empty() || !kv.second.waiting.empty()) return false;
        }
        return true;
    }

    EnvObservation observe(bool queue_details) const {
        EnvObservation obs;
        obs.time = t;
        for (const auto& kv : states) {
            const GPUState& st = kv.second;
            GPUObservation go;
            go.gpu_id = kv.first;
            go.vram = st.gpu->vram;
            go.power_state = st.power_state;
            if (st.loaded_llm.has_value()) go.loaded_llm_size = st.loaded_llm->size;
            go.active_count = static_cast<int>(st.active.size());
            go.capacity = st.capacity();
            go.waiting_count = static_cast<int>(st.waiting.size());
            go.wake_ready_at = st.wake_ready_at;
            go.idle_since = st.idle_since;
            if (queue_details) {
                for (const Sequence& seq : st.active)
                    go.active_remaining_tokens.push_back(seq.target_tokens - seq.generated);
                for (const Sequence& seq : st.waiting)
                    go.waiting_tokens.push_back(seq.target_tokens);
            }
            obs.gpus.emplace(kv.first, std::move(go));
        }
        return obs;
    }

    // Queue a routed request on its GPU, waking the GPU if it sleeps.
    void place(const Prompt& prompt, const GPU& gpu, const LLM& llm, size_t arrival_index) {
        GPUState& st = states.at(gpu.id);
        Sequence seq;
        seq.prompt = prompt;
        seq.llm = llm;
        seq.target_tokens = compute_output_tokens(prompt, llm);
        seq.arrival_index = arrival_index;
        seq.admitted_time = t;
        st.waiting.push_back(std::move(seq));
        if (cfg_.power_management && st.power_state == "sleep") begin_wake(st);
    }

    // Steps 2-5 of a tick: wake-ups complete, admission, one decode step,
    // power states and the attribution of overhead energy.
    void physics_tick() {
        keep_warm();
        // 2) Transition waking GPUs to idle once cold start completes
        if (cfg_.power_management) {
            for (auto& kv : states) {
                GPUState& st = kv.second;
                if (st.power_state == "waking" && t >= st.wake_ready_at) {
                    st.power_state = "idle";
                    st.idle_since = t;
                }
            }
        }

        // 3) Admission control
        for (auto& kv : states) {
            GPUState& st = kv.second;
            if (cfg_.power_management && st.power_state == "waking") continue;
            admit(st);
        }

        // 4) Decode one step on every active GPU
        for (auto& kv : states) decode_step(kv.second);

        // 5) Power-state bookkeeping + non-active energy
        double overhead_before = idle_energy + sleep_energy;
        for (auto& kv : states) tick_power(kv.second);

        // 5b) Attribute this tick's overhead energy across in-flight sequences
        double overhead = idle_energy + sleep_energy - overhead_before;
        std::vector<Sequence*> in_flight;
        for (auto& kv : states) {
            for (Sequence& s : kv.second.active) in_flight.push_back(&s);
        }
        if (!in_flight.empty() && overhead > 0) {
            double share = overhead / in_flight.size();
            for (Sequence* s : in_flight) s->overhead_energy += share;
        }
    }

    // Remove finished sequences, calling on_done(sequence, gpu, end_time).
    template <class F>
    void finish(F&& on_done) {
        double end_time = t + cfg_.dt;
        for (auto& entry : states) {
            GPUState& st = entry.second;
            GPU& gpu = *st.gpu;
            for (auto it = st.active.begin(); it != st.active.end();) {
                if (it->done()) {
                    gpu.jobs_completed += 1;
                    on_done(*it, gpu, end_time);
                    it = st.active.erase(it);
                } else {
                    ++it;
                }
            }
        }
    }

    double service_cost(double latency, double quality) const {
        const auto& w = cfg_.reward_weights;
        return w.latency * latency + w.quality_loss * (1.0 - quality) +
            w.min_quality_penalty * std::max(0.0, w.min_quality - quality) +
            (w.deadline_s > 0.0 && latency > w.deadline_s ? w.deadline_miss_penalty : 0.0);
    }

    double rollout(Allocator& arm, const std::vector<Prompt>& future, double horizon_s,
                   double tail_s, double drain_s) const override {
        Engine sim(*this);
        const auto& w = cfg_.reward_weights;
        const double miss = w.deadline_s > 0.0 ? w.deadline_miss_penalty : 0.0;
        const bool queue_details = arm.needs_queue_details();
        const double arrivals_end = t + horizon_s, end = arrivals_end + tail_s;
        const double energy_start = sim.fleet_energy();
        double cost = 0.0;
        size_t next = 0;
        auto latency_cost = [&](double latency) {
            return w.latency * latency + (w.deadline_s > 0.0 && latency > w.deadline_s ? miss : 0.0);
        };
        while (sim.t < end - 1e-9 || (sim.t < end + drain_s - 1e-9 && !sim.all_empty())) {
            while (next < future.size() && future[next].arrival_time <= sim.t && sim.t < arrivals_end) {
                const Prompt& prompt = future[next++];
                EnvObservation env = sim.observe(queue_details);
                auto decision = arm.allocate(prompt, *sim.gpus_, *llm_pool_, sim.t, &env);
                if (!decision.has_value() || decision->gpu == nullptr ||
                    !decision->llm.fits_on(*decision->gpu)) {
                    cost += miss;
                    continue;
                }
                const double quality = compute_quality(prompt, decision->llm);
                cost += w.quality_loss * (1.0 - quality) +
                    w.min_quality_penalty * std::max(0.0, w.min_quality - quality);
                sim.place(prompt, *decision->gpu, decision->llm, 0);
            }
            sim.warm_floor = arm.warm_floor();
            sim.physics_tick();
            sim.finish([&](const Sequence& seq, GPU&, double end_time) {
                cost += latency_cost(end_time - seq.prompt.arrival_time);
            });
            sim.t += cfg_.dt;
        }
        const double stop = drain_s > 0.0 ? sim.t : end;
        for (const auto& kv : sim.states) {
            for (const auto* queue : {&kv.second.active, &kv.second.waiting})
                for (const Sequence& seq : *queue)
                    if (w.deadline_s > 0.0 && stop - seq.prompt.arrival_time > w.deadline_s) cost += miss;
        }
        return cost + w.energy * (sim.fleet_energy() - energy_start);
    }

    std::vector<GPU>& gpus() { return *gpus_; }

private:
    std::vector<GPU> owned_;           // a copy's own GPUs (empty in the real run)
    std::vector<GPU>* gpus_;
    const std::vector<LLM>* llm_pool_;
    BatchedConfig cfg_;

public:
    std::map<int, GPUState> states;
    double t = 0.0;
    double active_energy = 0.0, idle_energy = 0.0, sleep_energy = 0.0, wake_energy = 0.0;
    std::vector<WakeEvent> wake_events;
    int warm_floor = 0;  // keep at least this many GPUs out of sleep

private:
    int awake_count() const {
        int n = 0;
        for (const auto& kv : states) n += kv.second.power_state != "sleep";
        return n;
    }

    // Warm reserve: wake sleeping GPUs (largest memory first) until
    // warm_floor GPUs are out of sleep.
    void keep_warm() {
        if (!cfg_.power_management || warm_floor <= 0) return;
        int awake = awake_count();
        if (awake >= warm_floor) return;
        std::vector<GPUState*> asleep;
        for (auto& kv : states)
            if (kv.second.power_state == "sleep") asleep.push_back(&kv.second);
        std::stable_sort(asleep.begin(), asleep.end(),
                         [](const GPUState* a, const GPUState* b) { return a->gpu->vram > b->gpu->vram; });
        for (GPUState* st : asleep) {
            if (awake >= warm_floor) break;
            begin_wake(*st);
            ++awake;
        }
    }

    void begin_wake(GPUState& st) {
        st.power_state = "waking";
        st.wake_ready_at = t + st.gpu->wake_up_latency();
        st.loaded_llm.reset();
        st.energy += st.gpu->wake_up_energy();
        wake_energy += st.gpu->wake_up_energy();
        if (cfg_.record_wake_events)
            wake_events.push_back({st.gpu->id, t, st.wake_ready_at, st.gpu->wake_up_energy()});
    }

    // Admit waiting sequences into the active batch up to capacity.
    void admit(GPUState& st) {
        if (st.waiting.empty()) return;
        if (!st.loaded_llm.has_value() && st.active.empty()) {
            st.loaded_llm = st.waiting.front().llm;
        } else if (cfg_.allow_model_switch && st.active.empty()) {
            st.loaded_llm = st.waiting.front().llm;
        }
        int cap = st.capacity();
        size_t i = 0;
        while (i < st.waiting.size() && static_cast<int>(st.active.size()) < cap) {
            if (st.waiting[i].llm.name == st.loaded_llm->name) {
                st.active.push_back(std::move(st.waiting[i]));
                st.waiting.erase(st.waiting.begin() + i);
            } else {
                ++i;
            }
        }
    }

    void tick_power(GPUState& st) {
        if (!st.active.empty()) {
            st.power_state = "active";
            return;  // energy already charged by decode step
        }
        if (!cfg_.power_management) {
            st.energy += st.gpu->idle_power() * cfg_.dt;
            idle_energy += st.gpu->idle_power() * cfg_.dt;
            return;
        }
        if (st.power_state == "waking") {
            st.energy += st.gpu->idle_power() * cfg_.dt;
            idle_energy += st.gpu->idle_power() * cfg_.dt;
            return;
        }
        if (st.power_state == "sleep") {
            st.energy += st.gpu->sleep_power() * cfg_.dt;
            sleep_energy += st.gpu->sleep_power() * cfg_.dt;
            return;
        }
        if (st.power_state != "idle") {
            st.power_state = "idle";
            st.idle_since = t;
        }
        st.energy += st.gpu->idle_power() * cfg_.dt;
        idle_energy += st.gpu->idle_power() * cfg_.dt;
        if (t - st.idle_since >= cfg_.sleep_timeout && (warm_floor <= 0 || awake_count() > warm_floor)) {
            st.power_state = "sleep";
            st.loaded_llm.reset();
        }
    }

    // Run one decode step for a GPU's active batch.
    void decode_step(GPUState& st) {
        if (st.active.empty() || !st.loaded_llm.has_value()) return;
        int batch_size = static_cast<int>(st.active.size());
        int max_batch = st.capacity();
        const LLM& llm = *st.loaded_llm;
        GPU& gpu = *st.gpu;

        double step_dur = decode_step_duration(llm, gpu, batch_size);
        double tokens_this_tick = cfg_.dt / step_dur;
        if (tokens_this_tick <= 0) return;

        double power = step_power(llm, gpu, batch_size, max_batch);
        st.energy += power * cfg_.dt;
        active_energy += power * cfg_.dt;
        st.busy_ticks += 1;

        for (Sequence& seq : st.active) {
            seq.generated += tokens_this_tick;
            seq.active_energy += power * cfg_.dt / batch_size;
        }
    }
};

}  // namespace

// ---------------------------------------------------------------------------
// BatchedSimulator
// ---------------------------------------------------------------------------
BatchedSimulator::BatchedSimulator(std::vector<GPU> gpus, std::vector<LLM> llm_pool,
                                   BatchedConfig config)
    : gpus_(std::move(gpus)), llm_pool_(std::move(llm_pool)),
      config_(std::move(config)) {}

std::vector<JobResult> BatchedSimulator::run(Allocator& allocator,
                                             std::vector<Prompt> prompts,
                                             bool online_update) {
    const BatchedConfig& cfg = config_;
    const bool queue_details = allocator.needs_queue_details();
    const bool fork = allocator.needs_fork();

    Engine engine(gpus_, llm_pool_, cfg);
    double& t = engine.t;

    std::stable_sort(prompts.begin(), prompts.end(),
              [](const Prompt& a, const Prompt& b) { return a.arrival_time < b.arrival_time; });
    size_t pending_idx = 0;

    std::vector<JobResult> results;
    dropped = 0;
    total_idle_energy = 0.0;
    active_energy = idle_energy = sleep_energy = wake_energy = accounting_error = 0.0;
    wake_events.clear();

    arrival_transitions.clear();
    if (prompts.empty()) return results;
    std::shared_ptr<DecisionSnapshot> previous_decision;
    bool previous_arrival = false;
    double previous_time = 0.0;
    double previous_energy = 0.0;
    double interval_service_cost = 0.0;
    double interval_quality_sum = 0.0;
    size_t interval_quality_count = 0;

    auto fleet_energy = [&]() { return engine.fleet_energy(); };

    // Deferred credit assignment (cfg.credit): a decision's transition is
    // delivered once it has been emitted (next arrival known) and its own
    // request has finished (own cost known), in whichever order that happens.
    struct PendingCredit {
        std::shared_ptr<DecisionSnapshot> decision, successor;
        bool terminal = false, emitted = false, finished = false;
        double elapsed = 0.0;
        double interval_energy = 0.0, interval_service = 0.0;
        double interval_quality_sum = 0.0;
        size_t interval_quality_count = 0;
        double own_active = 0.0, own_service = 0.0, own_quality = 0.0;
        size_t own_quality_count = 0;
    };
    const bool deferred = cfg.credit.deferred();
    std::map<size_t, PendingCredit> pending_credit;
    size_t previous_index = 0;
    double previous_nonactive = 0.0;
    auto nonactive_energy = [&]() { return engine.nonactive_energy(); };
    auto try_deliver = [&](size_t index) {
        auto found = pending_credit.find(index);
        if (found == pending_credit.end() || !found->second.emitted || !found->second.finished) return;
        const PendingCredit& c = found->second;
        const double energy = c.interval_energy + (cfg.credit.request_energy ? c.own_active : 0.0);
        const double service = c.interval_service + (cfg.credit.decision_service ? c.own_service : 0.0);
        const double reward = -(cfg.reward_weights.energy * energy + service);
        arrival_transitions.push_back({energy, service, reward, c.elapsed, c.terminal});
        if (online_update && allocator.is_learner()) {
            allocator.observe_arrival_transition(c.decision, reward, c.successor, c.terminal, c.elapsed);
            if (cfg.credit.decision_service)
                allocator.observe_transition_components(c.decision, energy, c.own_quality, c.own_quality_count);
            else
                allocator.observe_transition_components(c.decision, energy, c.interval_quality_sum,
                                                          c.interval_quality_count);
        }
        pending_credit.erase(found);
    };
    auto request_finished = [&](size_t index, double own_active, double own_service,
                                double quality, size_t quality_count) {
        PendingCredit& c = pending_credit[index];
        c.finished = true;
        c.own_active = own_active;
        c.own_service = own_service;
        c.own_quality = quality;
        c.own_quality_count = quality_count;
        try_deliver(index);
    };

    auto emit_transition = [&](const std::shared_ptr<DecisionSnapshot>& successor, bool terminal) {
        if (!previous_arrival) return;
        if (deferred) {
            PendingCredit& c = pending_credit[previous_index];
            c.decision = previous_decision;
            c.successor = successor;
            c.terminal = terminal;
            c.emitted = true;
            c.elapsed = t - previous_time;
            c.interval_energy = cfg.credit.request_energy ? nonactive_energy() - previous_nonactive
                                                          : fleet_energy() - previous_energy;
            c.interval_service = interval_service_cost;
            c.interval_quality_sum = interval_quality_sum;
            c.interval_quality_count = interval_quality_count;
            previous_energy = fleet_energy();
            previous_nonactive = nonactive_energy();
            interval_service_cost = 0.0;
            interval_quality_sum = 0.0;
            interval_quality_count = 0;
            try_deliver(previous_index);
            return;
        }
        double energy = fleet_energy() - previous_energy;
        double reward = -(cfg.reward_weights.energy * energy + interval_service_cost);
        arrival_transitions.push_back({energy, interval_service_cost, reward, t - previous_time, terminal});
        if (online_update && allocator.is_learner()) {
            allocator.observe_arrival_transition(previous_decision, reward, successor, terminal, t - previous_time);
            allocator.observe_transition_components(previous_decision, energy,
                                                      interval_quality_sum, interval_quality_count);
        }
        previous_energy = fleet_energy();
        interval_service_cost = 0.0;
        interval_quality_sum = 0.0;
        interval_quality_count = 0;
    };

    const auto service_cost = [&](double latency, double quality) {
        return engine.service_cost(latency, quality);
    };

    // helper: make a JobResult from a finished sequence
    auto make_result = [&](const Sequence& seq, GPU& gpu, double end_time) -> JobResult {
        const RewardWeights& w = cfg.reward_weights;
        const Prompt& prompt = seq.prompt;
        const LLM& llm = seq.llm;

        double latency = end_time - prompt.arrival_time;
        double processing_time = end_time - seq.admitted_time;
        double energy = seq.active_energy + seq.overhead_energy;
        double quality = compute_quality(prompt, llm);
        double quality_loss = 1.0 - quality;

        double reward = -(w.energy * energy + service_cost(latency, quality));

        JobResult r;
        r.prompt = prompt;
        r.gpu = gpu;
        r.llm = llm;
        r.start_time = seq.admitted_time;
        r.end_time = end_time;
        r.latency = latency;
        r.processing_time = processing_time;
        r.energy = energy;
        r.quality = quality;
        r.quality_loss = quality_loss;
        r.reward = reward;
        return r;
    };

    auto on_finished = [&](const Sequence& seq, GPU& gpu, double end_time) {
        JobResult result = make_result(seq, gpu, end_time);
        results.push_back(result);
        const double own_service = service_cost(result.latency, result.quality);
        if (deferred && cfg.credit.decision_service) {
            request_finished(seq.arrival_index, seq.active_energy, own_service, result.quality, 1);
        } else {
            interval_quality_sum += result.quality;
            ++interval_quality_count;
            interval_service_cost += own_service;
            if (deferred) request_finished(seq.arrival_index, seq.active_energy, 0.0, 0.0, 0);
        }
    };

    while (true) {
        // 1) Admit arrivals that have arrived by time t
        while (pending_idx < prompts.size() && prompts[pending_idx].arrival_time <= t) {
            const Prompt& prompt = prompts[pending_idx];
            pending_idx++;
            EnvObservation env_state = engine.observe(queue_details);
            env_state.remaining_arrivals = prompts.size() - pending_idx + 1;
            if (fork) env_state.fork = &engine;
            auto successor = allocator.arrival_state(prompt, gpus_, t, &env_state);
            emit_transition(successor, false);
            auto decision = allocator.allocate(prompt, gpus_, llm_pool_, t, &env_state);
            previous_decision = allocator.pop_last_decision();
            previous_arrival = true;
            previous_time = t;
            previous_index = pending_idx - 1;
            if (!decision.has_value() || decision->gpu == nullptr ||
                !decision->llm.fits_on(*decision->gpu)) {
                dropped++;
                const double penalty = cfg.reward_weights.deadline_s > 0.0
                    ? cfg.reward_weights.deadline_miss_penalty : 0.0;
                if (deferred && cfg.credit.decision_service) {
                    request_finished(previous_index, 0.0, penalty, 0.0, 0);
                } else {
                    interval_service_cost += penalty;
                    if (deferred) request_finished(previous_index, 0.0, 0.0, 0.0, 0);
                }
                continue;
            }
            engine.place(prompt, *decision->gpu, decision->llm, previous_index);
        }

        // 2)-5) Wake-ups, admission, decode step, power states
        engine.warm_floor = allocator.warm_floor();
        engine.physics_tick();
        engine.finish(on_finished);

        // 6) Online learner feedback
        bool episode_over = (pending_idx >= prompts.size()) && engine.all_empty();

        // 7) Advance time / termination
        t += cfg.dt;
        if (episode_over) break;
        if (t > cfg.max_sim_time)
            throw std::runtime_error("Batched simulation time limit reached before fleet drain; no terminal transition emitted");
    }
    emit_transition(nullptr, true);
    if (!pending_credit.empty())
        throw std::logic_error("Deferred credit: a transition was never delivered");

    active_energy = engine.active_energy;
    idle_energy = engine.idle_energy;
    sleep_energy = engine.sleep_energy;
    wake_energy = engine.wake_energy;
    wake_events = engine.wake_events;

    // Energy accounting
    double total_gpu_energy = 0.0;
    for (auto& kv : engine.states) total_gpu_energy += kv.second.energy;
    double job_energy = 0.0;
    for (const JobResult& r : results) job_energy += r.energy;
    total_idle_energy = std::max(0.0, total_gpu_energy - job_energy);
    accounting_error = total_gpu_energy - (active_energy + idle_energy + sleep_energy + wake_energy);
    if (!results.empty()) {
        double residual_share = total_idle_energy / results.size();
        for (auto& result : results) {
            result.energy += residual_share;
            result.reward -= cfg.reward_weights.energy * residual_share;
        }
        total_idle_energy = 0.0;
    }
    return results;
}

}  // namespace llm_alloc
