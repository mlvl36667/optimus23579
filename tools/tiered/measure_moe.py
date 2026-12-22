#!/usr/bin/env python3
"""Measure MoE decode speed and GPU power with experts placed in VRAM, host RAM or on SSD.

Runs llama.cpp's llama-bench / llama-batched-bench on one GPU at a time (each
run is capped at --max-seconds, default 240) and samples the GPU's power with
nvidia-smi. Placement is set with --n-cpu-moe N: the expert tensors of the first
N layers stay in host memory, the rest of the model goes to VRAM.

The SSD tier is measured by running under a systemd user scope with a memory
limit smaller than the model (--ssd-limit-gb): the kernel then evicts the
mmap'ed expert pages and every token re-reads them from the SSD.

Examples (on the measurement host):
  measure_moe.py --model Qwen3-30B-A3B-Q4_K_M.gguf --bin ~/tiered/llama.cpp/build/bin \
      --gpu 1 --label 3090 --n-cpu-moe 0 --out run.json
  measure_moe.py ... --gpu 0 --label 3070ti --n-cpu-moe 48 --ssd-limit-gb 6 --out run.json
"""
import argparse
import json
import os
import shlex
import subprocess
import threading
import time


class PowerSampler:
    def __init__(self, gpu):
        self.gpu = gpu
        self.samples = []
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)

    def _run(self):
        cmd = ["nvidia-smi", "-i", str(self.gpu), "--query-gpu=power.draw,memory.used",
               "--format=csv,noheader,nounits", "-lms", "100"]
        proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, text=True)
        while not self._stop.is_set():
            line = proc.stdout.readline()
            if not line:
                break
            try:
                watts, mem = [float(x) for x in line.split(",")]
                self.samples.append((time.time(), watts, mem))
            except ValueError:
                pass
        proc.terminate()

    def __enter__(self):
        self._thread.start()
        time.sleep(0.5)
        return self

    def __exit__(self, *exc):
        self._stop.set()
        self._thread.join(timeout=2)

    def summary(self, since):
        watts = [w for t, w, m in self.samples if t >= since]
        mem = [m for t, w, m in self.samples if t >= since]
        if not watts:
            return {}
        # Mean over the busiest 80% of samples: drops the idle tail after the run ends.
        busy = sorted(watts)[len(watts) // 5:]
        return {"gpu_power_mean_w": sum(busy) / len(busy), "gpu_power_peak_w": max(watts),
                "vram_used_mib": max(mem)}


def wrap(cmd, ssd_limit_gb):
    if ssd_limit_gb:
        return (["systemd-run", "--user", "--scope", "-q", "-p", f"MemoryMax={ssd_limit_gb}G",
                 "-p", "MemorySwapMax=0"] + cmd)
    return cmd


def evict_from_page_cache(path):
    """Drop the model file's clean pages from the page cache (needs no root), so the
    pages read next are charged to the memory-limited scope and re-read from SSD."""
    fd = os.open(path, os.O_RDONLY)
    try:
        os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
    finally:
        os.close(fd)


def run(cmd, gpu, max_seconds, ssd_limit_gb, model=None):
    if ssd_limit_gb and model:
        evict_from_page_cache(model)
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu), CUDA_DEVICE_ORDER="PCI_BUS_ID")  # same index as nvidia-smi
    full = wrap(cmd, ssd_limit_gb)
    with PowerSampler(gpu) as power:
        t0 = time.time()
        proc = subprocess.run(["timeout", str(max_seconds)] + full, env=env, capture_output=True, text=True)
        elapsed = time.time() - t0
        info = power.summary(t0)
    return proc, elapsed, info


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--bin", required=True, help="directory with llama-bench and llama-batched-bench")
    ap.add_argument("--gpu", type=int, required=True)
    ap.add_argument("--label", required=True)
    ap.add_argument("--n-cpu-moe", type=int, default=0, help="layers whose experts stay in host memory")
    ap.add_argument("--ssd-limit-gb", type=float, default=0.0)
    ap.add_argument("--threads", type=int, default=12)
    ap.add_argument("--tokens", type=int, default=64)
    ap.add_argument("--batches", default="1,2,4,8", help="parallel sequences for llama-batched-bench")
    ap.add_argument("--max-seconds", type=int, default=240)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    record = {"label": args.label, "gpu": args.gpu, "model": os.path.basename(args.model),
              "n_cpu_moe": args.n_cpu_moe, "ssd_limit_gb": args.ssd_limit_gb, "threads": args.threads}

    bench = [os.path.join(args.bin, "llama-bench"), "-m", args.model, "-ngl", "99", "-t", str(args.threads),
             "-p", "0", "-n", str(args.tokens), "-r", "2", "-o", "jsonl"]
    if args.n_cpu_moe:
        bench += ["--n-cpu-moe", str(args.n_cpu_moe)]
    proc, elapsed, power = run(bench, args.gpu, args.max_seconds, args.ssd_limit_gb, args.model)
    record["bench_cmd"] = shlex.join(bench)
    record["bench_seconds"] = elapsed
    record["bench_returncode"] = proc.returncode
    record["bench_stderr_tail"] = proc.stderr[-600:]
    rows = [json.loads(l) for l in proc.stdout.splitlines() if l.startswith("{")]
    if rows:
        record["tg_tokens_per_s"] = rows[-1]["avg_ts"]
        record["tg_tokens_per_s_std"] = rows[-1]["stddev_ts"]
        if power:
            record.update(power)
            record["gpu_joules_per_token"] = power["gpu_power_mean_w"] / rows[-1]["avg_ts"]

    if args.batches and rows:
        npl = args.batches
        bb = [os.path.join(args.bin, "llama-batched-bench"), "-m", args.model, "-ngl", "99", "-t", str(args.threads),
              "-c", "4096", "-b", "512", "-ub", "512", "-npp", "16", "-ntg", str(args.tokens), "-npl", npl]
        if args.n_cpu_moe:
            bb += ["--n-cpu-moe", str(args.n_cpu_moe)]
        proc, elapsed, power = run(bb, args.gpu, args.max_seconds, args.ssd_limit_gb, args.model)
        record["batched_cmd"] = shlex.join(bb)
        record["batched_seconds"] = elapsed
        record["batched_returncode"] = proc.returncode
        record["batched_raw"] = proc.stdout[-3000:]
        record["batched_stderr_tail"] = proc.stderr[-400:]
        if power:
            record["batched_gpu_power_mean_w"] = power["gpu_power_mean_w"]

    try:
        existing = json.load(open(args.out))
    except (OSError, ValueError):
        existing = []
    existing.append(record)
    json.dump(existing, open(args.out, "w"), indent=2)
    print(json.dumps({k: v for k, v in record.items() if not k.endswith(("_raw", "_tail", "_cmd"))}, indent=1))


if __name__ == "__main__":
    main()
