#!/usr/bin/env python3
"""Merge the split fleet-scale results into one JSON per setting and seed.

Long tasks ran in parts (--learners dqn / meta / switch, or meta,switch),
spread over several hosts. Every part evaluates the heuristics on the same
evaluation streams, so their metrics must agree; each learner's metrics come
from the part that trained it. The merged file has the layout of a single run:
the final_metrics of all allocators, learners set to all, and the training
curves and switch_oracle block of the part that produced them.

Usage: tools/merge_fleet_scale.py OUT IN_DIR [IN_DIR ...]
IN_DIR are the downloaded benchmarks/fleet-scale directories of the hosts;
OUT gets one directory per setting (the name without _learners_*).
"""
import glob
import json
import os
import re
import sys

LEARNER = {"dqn": "dqn", "meta": "meta", "switch_oracle": "switch"}
TOL = 1e-9


def main():
    out, inputs = sys.argv[1], sys.argv[2:]
    groups = {}
    for root in inputs:
        for path in glob.glob(os.path.join(root, "r55_*", "*seed*.json")):
            setting = os.path.basename(os.path.dirname(path))
            m = re.match(r"(.*?)(?:_learners_(\S+))?$", setting)
            base, part = m.group(1), (m.group(2) or "dqn_meta_switch")
            groups.setdefault((base, os.path.basename(path)), []).append((part, path))

    problems = 0
    for (base, name), items in sorted(groups.items()):
        merged, metrics, parts = None, {}, []
        for part, path in sorted(items):
            d = json.load(open(path))
            parts.append(part)
            if merged is None:
                merged = d
            for m in d["final_metrics"]:
                a = m["allocator"]
                if a in metrics and a not in LEARNER:
                    old = metrics[a]["slo_cost_per_request_mwh"]
                    if abs(old - m["slo_cost_per_request_mwh"]) > TOL * max(1.0, abs(old)):
                        print(f"MISMATCH {base} {name} {a}: {old} vs {m['slo_cost_per_request_mwh']}")
                        problems += 1
                if a not in metrics or a in LEARNER:
                    metrics[a] = m
            if "switch" in re.split(r"[_,]", part):
                merged["switch_oracle"] = d.get("switch_oracle")
            curves = merged.get("training_curves") or {}
            for k, v in (d.get("training_curves") or {}).items():
                if v:
                    curves[k] = v
            merged["training_curves"] = curves
        missing = [a for a in LEARNER if a not in metrics]
        if missing:
            print(f"MISSING {base} {name}: {missing} (parts {parts})")
            problems += 1
        merged["final_metrics"] = list(metrics.values())
        merged["learners"] = {"dqn": True, "meta": True, "switch": True}
        merged["merged_from"] = parts
        os.makedirs(os.path.join(out, base), exist_ok=True)
        with open(os.path.join(out, base, name), "w") as f:
            json.dump(merged, f)
    settings = len({b for b, _ in groups})
    print(f"{len(groups)} merged files in {settings} settings, {problems} problems")


if __name__ == "__main__":
    main()
