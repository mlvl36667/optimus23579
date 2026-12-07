#!/usr/bin/env python3
"""Merge the split fleet-scale results into one JSON per setting and seed.

Long tasks ran in parts (--learners dqn / meta / switch, or meta,switch),
spread over several hosts. Every part evaluates the heuristics on the same
evaluation streams, so their metrics must agree; each learner's metrics come
from the part that trained it. The merge works per evaluation stream (the
results are the stream means; final_metrics is stream 0 only). The merged
file has the layout of a single run, with the meta, checkpoint selection,
switch_oracle and training curves of the part that produced them.

A switch search split by lead time (--switch-leads) runs as several switch
parts; the merge keeps the one with the best validation reward.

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
        merged, streams, parts = None, None, []
        best_switch = -float("inf")
        for part, path in sorted(items):
            d = json.load(open(path))
            parts.append(part)
            # A switch search split by lead time (--switch-leads) gives several
            # switch parts; keep the one with the best validation reward.
            take_switch = False
            if "switch" in re.split(r"[_,]", part) and d.get("switch_oracle"):
                score = d["switch_oracle"]["validation_mean_reward"]
                take_switch = score > best_switch
                best_switch = max(best_switch, score)
            if merged is None:
                merged = d
                streams = [{} for _ in d["evaluation_streams"]]
            # final_metrics holds evaluation stream 0 only; the results are
            # the per-stream metrics, merged stream by stream.
            for i, s in enumerate(d["evaluation_streams"]):
                for m in s["metrics"]:
                    a = m["allocator"]
                    if a in streams[i] and a not in LEARNER:
                        old = streams[i][a]["slo_cost_per_request_mwh"]
                        if abs(old - m["slo_cost_per_request_mwh"]) > TOL * max(1.0, abs(old)):
                            print(f"MISMATCH {base} {name} stream {i} {a}: {old} vs {m['slo_cost_per_request_mwh']}")
                            problems += 1
                    if a == "switch_oracle" and not take_switch:
                        continue
                    if a not in streams[i] or a in LEARNER:
                        streams[i][a] = m
            if take_switch:
                merged["switch_oracle"] = d.get("switch_oracle")
            if "meta" in re.split(r"[_,]", part):
                merged["meta"] = d.get("meta")
                merged["checkpoint_selection"] = d.get("checkpoint_selection")
            curves = merged.get("training_curves") or {}
            for k, v in (d.get("training_curves") or {}).items():
                if v:
                    curves[k] = v
            merged["training_curves"] = curves
        missing = [a for a in LEARNER if a not in streams[0]]
        if missing:
            print(f"absent {base[-40:]} {name}: {missing} (parts {parts})")
        merged["evaluation_streams"] = [{**s, "metrics": list(streams[i].values())}
                                        for i, s in enumerate(merged["evaluation_streams"])]
        merged["final_metrics"] = list(streams[0].values())
        merged["learners"] = {LEARNER[a]: a in streams[0] for a in LEARNER}
        merged["merged_from"] = parts
        os.makedirs(os.path.join(out, base), exist_ok=True)
        with open(os.path.join(out, base, name), "w") as f:
            json.dump(merged, f)
    settings = len({b for b, _ in groups})
    print(f"{len(groups)} merged files in {settings} settings, {problems} problems")


if __name__ == "__main__":
    main()
