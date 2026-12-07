"""Robust training vs nominal, with and without validation fallback."""
import glob, json, os, re, statistics as st, sys
from collections import defaultdict
ROOT = os.path.expanduser("~/optimus23579/benchmarks/remote/robust")
SHAPES = {"10_15_30_15_60_15_100_15_150_15_200_15_100_15_30_15": "ramp", "20_55_300_5": "spikes",
          "10_20_25_20_50_20_90_20_50_20_25_20": "diurnal", "15_60_150_60": "twolevel"}
PERT = ["nominal", "shift:-10", "shift:-5", "shift:5", "shift:10", "level:0.8", "level:1.2", "peak:0.8", "peak:1.2"]
LEARN = ("meta", "switch_oracle", "dqn", "mpc")
def setting(name):
    k = int(re.search(r"fleet_scale_(\d+)", name).group(1)) if "fleet_scale" in name else 1
    sched = re.search(r"rate_schedule_([\d_]+?)_n_prompts", name).group(1)
    return k, "joint" if "joint" in name else "fixed", SHAPES.get(sched, sched)
runs = defaultdict(dict)  # (variant, setting) -> seed -> data
for p in glob.glob(f"{ROOT}/*/*/r*/*seed*.json"):
    host, var = p.split("/")[-4:-2]
    seed = int(re.search(r"seed(\d+)", p).group(1))
    runs[(var, setting(os.path.basename(os.path.dirname(p))))][seed] = json.load(open(p))
def means(streams, key="slo_cost_per_request_mwh"):
    acc = defaultdict(list)
    for s in streams:
        for m in s["metrics"]: acc[m["allocator"]].append(m[key])
    return {a: st.mean(v) for a, v in acc.items()}
def streams(d, p): return d["evaluation_streams"] if p == "nominal" else d["perturbed"][p]["evaluation_streams"]
res = {}
for (var, s), seeds in sorted(runs.items()):
    files = list(seeds.values())
    nom = means(streams(files[0], "nominal"))
    heur = {a: v for a, v in nom.items() if a not in LEARN}
    rule = min(heur, key=heur.get)
    out = defaultdict(dict)
    for p in PERT:
        for pol in ("meta", "switch", "meta_fb", "switch_fb"):
            vals = []
            for d in files:
                c = means(streams(d, p))
                base = pol.split("_")[0]; key = "meta" if base == "meta" else "switch_oracle"
                cost = c[key]
                if pol.endswith("fb"):
                    hv = d["heuristic_validation"]; hbest = max(hv, key=hv.get)
                    lv = (d["checkpoint_selection"]["learners"]["meta"]["best_validation_mean_reward"]
                          if base == "meta" else d["switch_oracle"]["validation_mean_reward"])
                    if lv < hv[hbest]: cost = c[hbest]
                vals.append(100 * (cost / c[rule] - 1))
            out[pol][p] = st.mean(vals)
    res[(var, s)] = (rule, out, len(files))
print(f"{'setting':22s} {'var':8s} n | " + " | ".join(f"{p:^20s}" for p in ("meta nom/shift/load", "meta+fb", "switch", "switch+fb")))
for (var, s) in sorted(res, key=lambda x: (x[1], x[0])):
    rule, out, n = res[(var, s)]
    cells = []
    for pol in ("meta", "meta_fb", "switch", "switch_fb"):
        o = out[pol]
        cells.append(f"{o['nominal']:+5.0f}{max(o[p] for p in PERT[1:5]):+5.0f}{max(o[p] for p in PERT[5:]):+5.0f}")
    print(f"{5*s[0]:2d} {s[1]:5s} {s[2]:9s}    {var:8s}{n:2d} | " + " | ".join(f"{c:^20s}" for c in cells))
json.dump({f"{v}|{s}": [r, o] for (v, s), (r, o, n) in res.items()}, open(os.path.dirname(__file__) + "/robust.json", "w"))
