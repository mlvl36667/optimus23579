#!/usr/bin/env python3
"""Estimate when a SLURM load sweep finishes.

Usage: python3 tools/slurm/sweep_eta.py OUTDIR [--watch SECONDS]

Reads OUTDIR/job.json (written by submit_load_sweep.sh), the task table, the
job's sacct records and the PROGRESS lines in logs/<name>_<job>_<task>.out.
Running tasks report their own remaining time; pending tasks are estimated
from a per-training-step cost c(rate) = a + b * rate, calibrated on the
tasks seen so far (a prior is used before any task reports). Pending tasks
are then list-scheduled, in array order, onto the CPU slots available to the
job, which gives the expected finish time. The summary is also written to
OUTDIR/eta.txt.
"""
import datetime as dt
import heapq
import json
import os
import re
import subprocess
import sys
import time

PRIOR_A, PRIOR_B = 0.8e-3, 2.4e-6  # s per training step (joint routing on ie350-gpu, 8 parallel tasks)
EVAL_SHARE = 0.05                    # evaluation adds ~5 % to the training time
PROGRESS = re.compile(r"PROGRESS phase=(\w+) (?:ep|stream)=(\d+)/(\d+) elapsed_s=([\d.]+) eta_s=([\d.]+)")


STREAM_S = 10.0


def workload(rate):
    """Training steps of one task; mirrors load_sweep.sbatch."""
    prompts = max(150, int(round(STREAM_S * rate)))
    episodes = 150 if rate <= 50 else 50
    return episodes * prompts


def seconds(text):
    """sacct Elapsed ([D-]HH:MM:SS) to seconds."""
    days = 0
    if "-" in text:
        d, text = text.split("-", 1)
        days = int(d)
    parts = [int(p) for p in text.split(":")]
    while len(parts) < 3:
        parts.insert(0, 0)
    return days * 86400 + parts[0] * 3600 + parts[1] * 60 + parts[2]


def human(sec):
    sec = int(round(sec))
    h, m = divmod(sec // 60, 60)
    return f"{h} ó {m:02d} p" if h else f"{m} p {sec % 60:02d} mp"


def variant_prior(args):
    """Relative step cost of a DQN variant (local measurements, plain DQN = 1)."""
    if "--quantiles" in args:
        return 5.0
    if "--teacher-episodes" in args:
        return 2.3
    if "--per" in args or "--n-step" in args:
        return 3.7
    if "--dueling" in args:
        return 1.4
    return 1.0


def fit_cost(samples):
    """Least-squares c = a + b*rate over (rate, s/step); falls back to the prior shape."""
    if not samples:
        return PRIOR_A, PRIOR_B
    rates = {r for r, _ in samples}
    if len(rates) < 2:
        scale = sum(c / (PRIOR_A + PRIOR_B * r) for r, c in samples) / len(samples)
        return PRIOR_A * scale, PRIOR_B * scale
    n = len(samples)
    mx = sum(r for r, _ in samples) / n
    my = sum(c for _, c in samples) / n
    sxx = sum((r - mx) ** 2 for r, _ in samples)
    b = max(0.0, sum((r - mx) * (c - my) for r, c in samples) / sxx)
    a = max(1e-5, my - b * mx)
    return a, b


def estimate(outdir):
    job = json.load(open(os.path.join(outdir, "job.json")))
    global STREAM_S
    jid, name = job["job_id"], job["job_name"]
    STREAM_S = float(job.get("stream_s", 10))
    tasks = [line.split() for line in open(job["tasks"]) if line.strip()]
    rates = [float(t[0]) for t in tasks]

    states = {}
    sacct = subprocess.run(["sacct", "-j", jid, "-X", "-n", "-P", "--format=JobID,State,Elapsed"],
                           capture_output=True, text=True).stdout
    for line in sacct.splitlines():
        jobid, state, elapsed = line.split("|")
        state = state.split()[0]
        m = re.match(rf"{jid}_(\d+)$", jobid)
        if m:
            states[int(m.group(1))] = (state, seconds(elapsed))
        else:  # collapsed pending range, e.g. 300_[12-29] or 300_[12-29%6]
            m = re.match(rf"{jid}_\[(\d+)-(\d+)", jobid)
            if m:
                for i in range(int(m.group(1)), int(m.group(2)) + 1):
                    states.setdefault(i, (state, 0))

    progress, samples = {}, []
    for i, rate in enumerate(rates):
        state, elapsed = states.get(i, ("PENDING", 0))
        log = os.path.join("logs", f"{name}_{jid}_{i}.out")
        last = None
        if os.path.exists(log):
            for line in open(log, errors="replace"):
                m = PROGRESS.search(line)
                if m:
                    last = m
        progress[i] = last
        if state == "COMPLETED" and elapsed > 0:
            samples.append((rate, elapsed / (workload(rate) * (1 + EVAL_SHARE)), i))
        elif last and last.group(1) == "train" and int(last.group(2)) >= 2:
            done, total = int(last.group(2)), int(last.group(3))
            samples.append((rate, float(last.group(4)) / (workload(rate) * done / total), i))
    # Fit the rate dependence on variant-normalised samples, then correct each
    # variant by its observed ratio to that fit once it has samples.
    variant = [" ".join(t[2:]) for t in tasks]
    a, b = fit_cost([(r, c / variant_prior(variant[i])) for r, c, i in samples])
    ratios = {}
    for r, c, i in samples:
        ratios.setdefault(variant[i], []).append(c / (a + b * r))
    factor = {v: sum(x) / len(x) for v, x in ratios.items()}

    def predict(i):
        f = factor.get(variant[i], variant_prior(variant[i]))
        return (a + b * rates[i]) * f * workload(rates[i]) * (1 + EVAL_SHARE)

    now = time.time()
    running, pending, finished, failed = {}, [], 0, 0
    for i, rate in enumerate(rates):
        state = states.get(i, ("PENDING", 0))[0]
        if state == "COMPLETED":
            finished += 1
        elif state in ("FAILED", "CANCELLED", "TIMEOUT", "OUT_OF_MEMORY", "NODE_FAIL"):
            failed += 1
        elif state == "RUNNING":
            last = progress[i]
            if last and last.group(1) == "train":
                train_elapsed = float(last.group(4))
                running[i] = float(last.group(5)) + EVAL_SHARE * (train_elapsed + float(last.group(5)))
            elif last:  # evaluating
                running[i] = float(last.group(5))
            else:
                running[i] = max(0.0, predict(i) - states[i][1])
        else:
            pending.append(i)

    # CPU slots for this job: its running tasks plus currently idle CPUs.
    idle = 0
    cpus = subprocess.run(["sinfo", "-h", "-o", "%C"], capture_output=True, text=True).stdout.split()
    if cpus:
        idle = int(cpus[0].split("/")[1])
    slots = max(1, len(running) + (idle if pending else 0))
    if job.get("max_parallel"):
        slots = min(slots, int(job["max_parallel"]))
    free = sorted(running.values()) + [0.0] * max(0, slots - len(running))
    heapq.heapify(free)
    finish = max(running.values(), default=0.0)
    for i in pending:
        start = heapq.heappop(free)
        end = start + predict(i)
        finish = max(finish, end)
        heapq.heappush(free, end)

    eta_clock = dt.datetime.fromtimestamp(now + finish).strftime("%Y-%m-%d %H:%M")
    out = [f"Job {jid} ({name}, {job.get('config', '')}) – {dt.datetime.now():%Y-%m-%d %H:%M}",
           f"  kész: {finished}/{len(tasks)}, fut: {len(running)}, vár: {len(pending)}"
           + (f", HIBÁS: {failed}" if failed else ""),
           f"  CPU-hely a jobnak: {slots}; lépésköltség: {1e3 * a:.2f} ms + {1e6 * b:.1f} µs·λ"
           f" ({'kalibrált, ' + str(len(samples)) + ' minta' if samples else 'előzetes becslés'})"]
    if running or pending:
        out.append(f"  BECSÜLT BEFEJEZÉS: {eta_clock} (még ~{human(finish)})")
    else:
        out.append("  A sweep befejeződött.")
    for i in sorted(running):
        last = progress[i]
        where = f"{last.group(1)} {last.group(2)}/{last.group(3)}" if last else "indul"
        variant = " ".join(tasks[i][2:])
        out.append(f"    feladat {i:3d} λ={rates[i]:>7g} seed={tasks[i][1]} {variant}: {where}, még ~{human(running[i])}")
    text = "\n".join(out)
    with open(os.path.join(outdir, "eta.txt"), "w") as f:
        f.write(text + "\n")
    return text, bool(running or pending)


def main():
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    outdir = sys.argv[1]
    watch = int(sys.argv[3]) if len(sys.argv) > 3 and sys.argv[2] == "--watch" else 0
    while True:
        text, active = estimate(outdir)
        print(text, flush=True)
        if not watch or not active:
            break
        time.sleep(watch)


if __name__ == "__main__":
    main()
