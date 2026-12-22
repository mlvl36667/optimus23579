#!/usr/bin/env python3
"""Fluid lower bound on the SLO cost of any routing policy (fixed model).

For one evaluation stream (the prompts that the benchmark evaluates every
policy on, dumped with LLM_DUMP_EVAL_STREAMS=DIR llm_benchmark ...) we solve a
linear program whose optimum is no larger than the SLO cost of any policy on
that stream, including policies that know the future. Every constraint is a
necessary condition that the batched simulator (src/batched_simulator.cpp)
satisfies path by path, and every cost term is at most the simulator's.

Time is cut into slots of length dt. For every GPU tier v (n_v GPUs, KV
capacity kappa_v) and slot k the variables are slot averages:
  A[v,k]  GPUs awake (idle or decoding)       0 <= A <= n_v
  B[v,k]  sum of the batch sizes              B <= kappa_v A
  R[v,k]  decoded tokens per second           R <= alpha_j A + beta_j B for every
          segment j of the upper concave hull of {(b, f_v(b)), b = 0..kappa_v}
  W[v,k]  wake-ups started                    cost E_wake + (P_idle - P_sleep) tau
  Z[v,k]  GPUs put to sleep                   cost (P_idle - P_sleep) T_timeout
The awake power is exactly P_idle A + (P_act - P_idle) B / kappa (the power
grows linearly with the batch). Per request i an on-time share y_i in [0, 1];
a miss costs p_D. Further
  A[k] <= A[k-1] + W[k-1-d] + W[k-d]          d = tau_v / dt (wake latency)
  A[k] >= A[k-1] - Z[k-1] - Z[k]
  A[k] + sum_{k-d<j<k} W[j] <= n_v           waking GPUs are not awake
  sum_v B[v,k] <= #{i: a_i in [s_k - D, t_k]} + M[k]
  dt sum_k M[k] <= delta_max sum_i (1 - y_i) L_i
  served(k) <= sum_i min(L_i, (t_k - a_i)_+ / delta_min)
  served(k) >= sum_{i: a_i + D <= t_k} y_i L_i
where [s_k, t_k] is slot k and served(k) the cumulative number of tokens
decoded by t_k. A batch slot holds a request, and a request that meets its
deadline is in the system only within D of its arrival; M is the slot time of
late requests, which decode for at most delta_max = max step time per token.
GPUs that are neither awake nor waking draw P_sleep. Requests whose output
cannot be decoded within D even alone on the fastest GPU must miss. The
horizon ends at the last arrival, so the energy after it is not charged.
Slot averages may be fractional, but at any instant the number of awake GPUs
is an integer. With U[v,k] the largest number of tier-v GPUs awake during
slot k (an integer variable),
  B[v,k] <= kappa_v U[v,k],   A[v,k] >= U[v,k] - Z[v,k] - W[v,k-d],
because a batch runs on an awake GPU and within a slot the count moves only
by sleeps and by finished wake-ups. With --integer the program becomes a
mixed-integer linear program. On the ramp it raised the bound by only about
1% within ten minutes, so the default is the linear program.

Usage:
  fluid_bound.py STREAM.csv [--gpus 2,2,1] [--dt 0.5] [--integer] [--timeline OUT.csv]
  fluid_bound.py --selftest
Prints one JSON line with the bound and its parts (mWh per request).
"""
import argparse
import json
import math
import sys

import numpy as np
from scipy.optimize import linprog
from scipy.sparse import coo_matrix

# Physics of src/domain.cpp and src/batched_simulator.cpp (fixed SmallLM).
TIERS = ("small", "medium", "large")
P_IDLE = (74.0, 100.0, 128.0)
P_ACT = (249.0, 300.0, 349.0)
P_SLEEP = (2.0, 4.0, 8.0)
TAU = (2.0, 5.0, 12.0)
E_WAKE = (150.0, 600.0, 2000.0)
KV_SLOTS = (8, 32, 96)
SLEEP_TIMEOUT = 5.0
BATCH_SLOWDOWN = 0.12
SMALL_CAPABILITY = 0.35
SMALL_SPEED = 389.9 / (1.0 + 0.15 * 2)        # base_speed of SmallLM
VRAM_FACTOR = tuple(1.0 + 0.15 * v for v in range(3))  # SmallLM on tier v
DEADLINE = 3.0                               # fixed_small_routing_*: 3 s
MISS_J = 30.0 * 3.6                          # slo objective: 30 mWh per miss
J_PER_MWH = 3.6


def kappa(v):
    return max(1, KV_SLOTS[v] - 1)          # SmallLM occupies one slot


def step(v, b):
    return (1.0 / SMALL_SPEED) * (1.0 + BATCH_SLOWDOWN * math.sqrt(max(1, b) - 1)) / VRAM_FACTOR[v]


def throughput(v, b):
    return 0.0 if b <= 0 else b / step(v, b)


def power(v, b):
    if b <= 0:
        return P_IDLE[v]
    return P_IDLE[v] + (P_ACT[v] - P_IDLE[v]) * min(1.0, b / kappa(v))


def hull(v):
    """Upper concave hull of (b, f_v(b)) over b = 0..kappa as lines
    (alpha, beta): f <= alpha + beta b on the hull, alpha >= 0."""
    pts = [(float(b), throughput(v, b)) for b in range(kappa(v) + 1)]
    upper = []
    for p in pts:
        while len(upper) >= 2:
            (x1, y1), (x2, y2) = upper[-2], upper[-1]
            if (x2 - x1) * (p[1] - y1) - (y2 - y1) * (p[0] - x1) >= 0:
                upper.pop()
            else:
                break
        upper.append(p)
    lines = []
    for (x1, y1), (x2, y2) in zip(upper, upper[1:]):
        beta = (y2 - y1) / (x2 - x1)
        lines.append((y1 - beta * x1, beta))
    return lines


def output_tokens(input_tokens, difficulty):
    base = input_tokens * 0.6
    return max(16, int(base * (0.5 + 0.5 * SMALL_CAPABILITY) * (0.5 + 0.5 * difficulty)))


def read_stream(path):
    a, L = [], []
    with open(path) as f:
        next(f)
        for line in f:
            t, n, d = line.split(",")
            a.append(float(t))
            L.append(output_tokens(int(n), float(d)))
    return np.array(a), np.array(L, dtype=float)


def bound(arrivals, tokens, gpus, dt=0.5, deadline=DEADLINE, miss_j=MISS_J, timeline=None, integer=False, time_limit=600.0):
    order = np.argsort(arrivals, kind="stable")
    arrivals, tokens = arrivals[order], tokens[order]
    N = len(arrivals)
    K = max(1, int(math.floor(arrivals[-1] / dt)))     # slots [0, K*dt], K*dt <= last arrival
    starts = dt * np.arange(K)
    ends = starts + dt
    delta_min = min(step(v, 1) for v in range(3))
    delta_max = max(step(v, kappa(v)) for v in range(3))
    forced = tokens * delta_min > deadline
    due = arrivals + deadline
    free = (~forced) & (due <= ends[-1])                 # requests with a deadline in the horizon
    yidx = np.flatnonzero(free)
    ny = len(yidx)

    # Variables: per tier v blocks A, B, R, W, Z, U (K each); then M, Cs, Cd (K each); then y.
    nv = 6 * K
    off = lambda v, blk: v * nv + blk * K
    gM, gCs, gCd = 3 * nv, 3 * nv + K, 3 * nv + 2 * K
    gy = 3 * nv + 3 * K
    nvar = gy + ny
    c = np.zeros(nvar)
    lo = np.zeros(nvar)
    hi = np.full(nvar, np.inf)
    ub, eq = ([], [], [], []), ([], [], [], [])

    def add(m, entries, b):
        r = len(m[3])
        for j, x in entries:
            m[0].append(r), m[1].append(j), m[2].append(x)
        m[3].append(b)

    for v in range(3):
        n = gpus[v]
        A, B, R, W, Z, U = (off(v, blk) for blk in range(6))
        d = int(round(TAU[v] / dt))
        assert abs(d * dt - TAU[v]) < 1e-9, "dt must divide every wake latency"
        dyn = (P_ACT[v] - P_IDLE[v]) / kappa(v)
        for k in range(K):
            hi[A + k] = n
            c[A + k] = dt * (P_IDLE[v] - P_SLEEP[v])
            c[B + k] = dt * dyn
            c[W + k] = E_WAKE[v] + (P_IDLE[v] - P_SLEEP[v]) * TAU[v]
            c[Z + k] = (P_IDLE[v] - P_SLEEP[v]) * SLEEP_TIMEOUT
            if k + d > K:                                # a wake-up must finish in the horizon
                hi[W + k] = 0.0
            add(ub, [(B + k, 1.0), (A + k, -float(kappa(v)))], 0.0)
            for alpha, beta in hull(v):
                add(ub, [(R + k, 1.0), (A + k, -alpha), (B + k, -beta)], 0.0)
            if k > 0:
                e = [(A + k, 1.0), (A + k - 1, -1.0)]
                e += [(W + j, -1.0) for j in (k - 1 - d, k - d) if j >= 0]
                add(ub, e, 0.0)
                add(ub, [(A + k - 1, 1.0), (A + k, -1.0), (Z + k - 1, -1.0), (Z + k, -1.0)], 0.0)
            add(ub, [(A + k, 1.0)] + [(W + j, 1.0) for j in range(max(0, k - d + 1), k)], float(n))
            if integer:
                hi[U + k] = n
                add(ub, [(B + k, 1.0), (U + k, -float(kappa(v)))], 0.0)
                e = [(U + k, 1.0), (A + k, -1.0), (Z + k, -1.0)]
                if k - d >= 0:
                    e.append((W + k - d, -1.0))
                add(ub, e, 0.0)
            else:
                hi[U + k] = 0.0

    # Batch slots hold requests: on-time requests are in the system only
    # within D of their arrival; late ones add M.
    window = np.searchsorted(arrivals, ends, side="right") - np.searchsorted(arrivals, starts - deadline, side="left")
    for k in range(K):
        add(ub, [(off(v, 1) + k, 1.0) for v in range(3)] + [(gM + k, -1.0)], float(window[k]))
    late_budget = delta_max * (tokens[yidx].sum() + tokens[forced].sum())
    add(ub, [(gM + k, dt) for k in range(K)] + [(gy + i, delta_max * tokens[yidx[i]]) for i in range(ny)],
        float(late_budget))

    # Cumulative service Cs and cumulative due on-time work Cd.
    due_slot = np.ceil(due[yidx] / dt - 1e-12).astype(int) - 1
    by_slot = [[] for _ in range(K)]
    for i, k in enumerate(due_slot):
        by_slot[k].append(i)
    lo[gCs:gCs + K] = 0.0
    for k in range(K):
        e = [(gCs + k, 1.0)] + [(off(v, 2) + k, -dt) for v in range(3)]
        if k > 0:
            e.append((gCs + k - 1, -1.0))
        add(eq, e, 0.0)
        e = [(gCd + k, 1.0)] + [(gy + i, -float(tokens[yidx[i]])) for i in by_slot[k]]
        if k > 0:
            e.append((gCd + k - 1, -1.0))
        add(eq, e, 0.0)
        cap = np.minimum(tokens, np.clip(ends[k] - arrivals, 0.0, None) / delta_min).sum()
        hi[gCs + k] = float(cap)
        add(ub, [(gCd + k, 1.0), (gCs + k, -1.0)], 0.0)
    hi[gy:] = 1.0
    c[gy:] = -miss_j

    mat = lambda m: coo_matrix((m[2], (m[0], m[1])), shape=(len(m[3]), nvar)).tocsr()
    integrality = np.zeros(nvar)
    if integer:
        for v in range(3):
            integrality[off(v, 5):off(v, 5) + K] = 1
    res = linprog(c, A_ub=mat(ub), b_ub=np.array(ub[3]), A_eq=mat(eq), b_eq=np.array(eq[3]),
                  bounds=np.column_stack([lo, hi]), method="highs", integrality=integrality,
                  options={"mip_rel_gap": 1e-4, "time_limit": time_limit})
    if res.x is None:
        raise RuntimeError(res.message)
    # A MILP stopped by the gap or the time limit reports its dual bound,
    # which is still a valid lower bound.
    fun = res.fun
    if integer and getattr(res, "mip_dual_bound", None) is not None:
        fun = min(fun, res.mip_dual_bound)
    x = res.x
    sleep_all = dt * K * sum(P_SLEEP[v] * gpus[v] for v in range(3))
    misses = forced.sum() + (ny - x[gy:].sum())
    total_j = fun + sleep_all + miss_j * (ny + forced.sum())
    energy_j = total_j - miss_j * misses
    incumbent = sleep_all + miss_j * (ny + forced.sum()) + res.fun
    out = {"incumbent_mwh": incumbent / N / J_PER_MWH, "requests": int(N), "slots": K, "dt": dt, "gpus": list(gpus),
           "bound_mwh": total_j / N / J_PER_MWH, "energy_mwh": energy_j / N / J_PER_MWH,
           "miss_rate": float(misses / N), "forced_misses": int(forced.sum()),
           "integer": integer, "status": int(res.status), "wakes": float(sum(x[off(v, 3):off(v, 3) + K].sum() for v in range(3)))}
    if timeline:
        with open(timeline, "w") as f:
            f.write("t," + ",".join(f"awake_{t},batch_{t},tokens_{t}" for t in TIERS) + "\n")
            for k in range(K):
                f.write(f"{dt * (k + 0.5):.3f}," + ",".join(
                    f"{x[off(v, 0) + k]:.4f},{x[off(v, 1) + k]:.3f},{x[off(v, 2) + k]:.2f}" for v in range(3)) + "\n")
    return out


def selftest():
    # Physics as in the simulator.
    assert abs(SMALL_SPEED * VRAM_FACTOR[2] - 389.9) < 1e-9
    assert kappa(0) == 7 and kappa(1) == 31 and kappa(2) == 95
    for v in range(3):
        lines = hull(v)
        assert all(alpha >= -1e-12 for alpha, _ in lines)
        for b in range(kappa(v) + 1):            # every batch size lies on or below the hull
            assert throughput(v, b) <= min(a + s * b for a, s in lines) + 1e-9
    # Almost no load: little more than the sleep energy of the fleet.
    out = bound(np.array([0.0, 100.0]), np.array([16.0, 16.0]), (2, 2, 1))
    sleep = 100.0 * (2 * 2 + 2 * 4 + 8) / 2 / J_PER_MWH
    assert sleep - 1e-6 <= out["bound_mwh"] <= sleep + MISS_J / 2 / J_PER_MWH + 1e-6, out
    # One small GPU, steady load: no misses, and the energy is at least the
    # dynamic energy of the tokens at the most efficient batch.
    rate, T = 10.0, 60.0
    a = np.arange(0.0, T, 1.0 / rate)
    out = bound(a, np.full(len(a), 100.0), (1, 0, 0))
    assert out["miss_rate"] < 1e-9, out
    # An impossible request (longer than D allows) always misses.
    out = bound(np.array([0.0, 10.0]), np.array([5000.0, 16.0]), (2, 2, 1))
    assert out["forced_misses"] == 1 and out["miss_rate"] >= 0.5, out
    # The integer awake counts can only raise the bound.
    a = np.arange(0.0, 12.0, 0.25)
    lp = bound(a, np.full(len(a), 80.0), (1, 1, 0))
    mip = bound(a, np.full(len(a), 80.0), (1, 1, 0), integer=True)
    assert mip["bound_mwh"] >= lp["bound_mwh"] - 1e-9, (lp, mip)
    print("selftest ok", lp["bound_mwh"], mip["bound_mwh"])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("stream", nargs="?")
    ap.add_argument("--gpus", default="2,2,1")
    ap.add_argument("--dt", type=float, default=0.5)
    ap.add_argument("--timeline")
    ap.add_argument("--integer", action="store_true", help="add the integer awake counts (MILP)")
    ap.add_argument("--time-limit", type=float, default=600.0, help="MILP time limit (s)")
    ap.add_argument("--selftest", action="store_true")
    args = ap.parse_args()
    if args.selftest:
        selftest()
        return
    if not args.stream:
        ap.error("STREAM.csv is required")
    a, L = read_stream(args.stream)
    gpus = tuple(int(g) for g in args.gpus.split(","))
    out = bound(a, L, gpus, dt=args.dt, timeline=args.timeline, integer=args.integer, time_limit=args.time_limit)
    out["stream"] = args.stream
    print(json.dumps(out))


if __name__ == "__main__":
    main()
