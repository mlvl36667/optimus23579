#!/usr/bin/env python3
"""Run the tiered-memory experiments with llm_tiered and write CSV tables.

  sweep.py --bin build-cpu/llm_tiered --model qwen3-30b-a3b --outdir experiments/tiered/qwen3

Tables written to --outdir:
  node_curves.csv   decode speed and energy per token for node types, placements and batch sizes
  load_sweep.csv    one node serving a Poisson stream at several arrival rates
  ram_sweep.csv     decode speed against host RAM, the rest of the experts on SSD
  zipf_sweep.csv    decode speed against the routing skew (the one parameter that is not measured directly)
"""
import argparse
import csv
import json
import os
import subprocess
import tempfile


def run_json(binary, args):
    with tempfile.NamedTemporaryFile(suffix=".json", delete=False) as f:
        path = f.name
    try:
        subprocess.run([binary] + args + ["--json", path], check=True, capture_output=True, text=True)
        return json.load(open(path))
    finally:
        os.unlink(path)


def write(path, rows):
    keys = []
    for r in rows:
        for k in r:
            if k not in keys:
                keys.append(k)
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)
    print(f"{path}: {len(rows)} rows")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bin", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--outdir", required=True)
    ap.add_argument("--rates", default="0.02,0.05,0.1,0.2,0.5,1,2,4")
    ap.add_argument("--nodes", default="LARGE:vram,LARGE:ram,SMALL:ram,SMALL:ram_ssd,SMALL:ssd")
    ap.add_argument("--ram-gb", type=float, default=32.0)
    ap.add_argument("--target", type=float, default=10.0)
    ap.add_argument("--n-prompts", type=int, default=300)
    ap.add_argument("--streams", type=int, default=3)
    args = ap.parse_args()
    os.makedirs(args.outdir, exist_ok=True)
    common = ["--model", args.model, "--ram-gb", str(args.ram_gb)]

    rows = []
    for placement in ("layer", "hot"):
        out = run_json(args.bin, ["curves", "--nodes", args.nodes, "--placement", placement] + common)
        for node in out:
            if not node["fits"]:
                continue
            for pt in node["curve"]:
                rows.append({"tier": node["tier"], "host": node["host"], "placement": placement,
                             "f_vram": node["f_vram"], "f_ram": node["f_ram"], "f_ssd": node["f_ssd"],
                             "slots": node["slots"], "batch": pt["batch"], "tokens_per_s": pt["tokens_per_s"],
                             "joules_per_token": pt["joules_per_token"], "power_w": pt["power_w"],
                             "vram_ms": 1e3 * pt["vram_s"], "ram_ms": 1e3 * pt["ram_s"], "ssd_ms": 1e3 * pt["ssd_s"]})
    write(os.path.join(args.outdir, "node_curves.csv"), rows)

    rows = []
    for node in args.nodes.split(","):
        for placement in ("layer", "hot"):
            for rate in args.rates.split(","):
                try:
                    r = run_json(args.bin, ["fleet", "--pool", args.model, "--nodes", node + ":1", "--rate", rate,
                                            "--target", str(args.target), "--n-prompts", str(args.n_prompts),
                                            "--streams", str(args.streams), "--placement", placement,
                                            "--ram-gb", str(args.ram_gb)])
                except subprocess.CalledProcessError:
                    continue  # the model does not fit this node
                rows.append({"node": node, "placement": placement, "rate_per_s": float(rate),
                             "mean_latency_s": r["mean_latency_s"], "p95_latency_s": r["p95_latency_s"],
                             "miss_rate": r["miss_rate"], "energy_per_request_j": r["energy_per_request_j"],
                             "mean_power_w": r["mean_power_w"], "throughput_req_per_s": r["throughput_req_per_s"],
                             "node_cost_usd": r["fleet_cost_usd"]})
    write(os.path.join(args.outdir, "load_sweep.csv"), rows)

    rows = []
    for ram in (0, 4, 8, 12, 16, 24, 32, 48, 64):
        for placement in ("layer", "hot"):
            out = run_json(args.bin, ["curves", "--nodes", "SMALL:ram_ssd,LARGE:ram_ssd", "--placement", placement,
                                      "--model", args.model, "--ram-gb", str(ram)])
            for node in out:
                if not node["fits"]:
                    continue
                pt = node["curve"][0]
                rows.append({"tier": node["tier"], "ram_gb": ram, "placement": placement, "f_vram": node["f_vram"],
                             "f_ram": node["f_ram"], "f_ssd": node["f_ssd"], "tokens_per_s_b1": pt["tokens_per_s"],
                             "joules_per_token_b1": pt["joules_per_token"]})
    write(os.path.join(args.outdir, "ram_sweep.csv"), rows)

    rows = []
    for zipf in (0.0, 0.5, 0.8, 1.06, 1.3, 1.6):
        for placement in ("layer", "hot"):
            out = run_json(args.bin, ["curves", "--nodes", "SMALL:ram_ssd,SMALL:ssd,LARGE:ram_ssd", "--placement", placement,
                                      "--model", args.model, "--ram-gb", str(args.ram_gb), "--zipf", str(zipf)])
            for node in out:
                if not node["fits"]:
                    continue
                for pt in node["curve"]:
                    if pt["batch"] in (1, 8):
                        rows.append({"tier": node["tier"], "host": node["host"], "zipf_s": zipf, "placement": placement,
                                     "batch": pt["batch"], "tokens_per_s": pt["tokens_per_s"],
                                     "joules_per_token": pt["joules_per_token"]})
    write(os.path.join(args.outdir, "zipf_sweep.csv"), rows)


if __name__ == "__main__":
    main()
