"""Scheduling simulation (replaces the preliminary graph-colouring slot count).

What it models
  * each device (CPU / GPU / QPU) has a number of concurrent execution slots and a memory capacity
  * every job needs 1 slot and `memory_usage_mb` of device memory for its whole execution
  * job duration = measured `execution_time_ms` from the dataset
  * jobs arrive as a batch at t=0 and are routed to the device the ML model recommends
  * policies compared on the same batches: FIFO, ROUND-ROBIN (per-slot queues, memory-unaware),
    SJF (shortest first), LPT (longest first)   [FIFO/SJF/LPT are memory-aware, strictly in-order]
  * metric: makespan (ms), mean device utilisation; paired difference vs FIFO with 95% CI over random batches

Honest limits
  * Durations exist only for the device a sample was PROFILED on. Jobs whose predicted device differs from
    the profiled one have no known duration and are EXCLUDED (the exclusion rate is printed). This is the
    same "optimal target is unproven" gap, now visible in the scheduler.
  * Slot counts / memory capacities below are ASSUMPTIONS (flags --cpu-slots ... --gpu-mem ...), not measurements.

Usage:  python scheduling_sim.py --data unified_cpu_gpu_quantum_dataset.xlsx --model model/workload_partitioning_best_model.joblib
"""
import argparse
import heapq
import json

import joblib
import numpy as np
import pandas as pd

DEV = {"CPU": "cpu", "GPU": "gpu", "Quantum": "qpu"}


def simulate_device(jobs, slots, mem_cap, policy):
    """jobs: list of (duration, mem). Returns (makespan, busy_time)."""
    if not jobs:
        return 0.0, 0.0
    if policy == "SJF":
        jobs = sorted(jobs, key=lambda j: j[0])
    elif policy == "LPT":
        jobs = sorted(jobs, key=lambda j: -j[0])
    if policy == "RR":                                    # cyclic assignment to per-slot queues
        loads = [0.0] * slots
        for i, (d, _) in enumerate(jobs):
            loads[i % slots] += d
        return max(loads), sum(d for d, _ in jobs)
    t, running, used = 0.0, [], 0.0                      # heap of (end_time, mem)
    for d, m in jobs:
        m = min(m, mem_cap)                              # a job larger than the device runs alone
        while len(running) >= slots or used + m > mem_cap + 1e-12:
            end, mm = heapq.heappop(running)
            t, used = max(t, end), used - mm
        heapq.heappush(running, (t + d, m))
        used += m
    return max(e for e, _ in running), sum(d for d, _ in jobs)


def run(df, model_art, batches, batch_size, cfg, seed):
    rng = np.random.default_rng(seed)
    feats = model_art["feature_names"]
    proba = model_art["model"].predict_proba(df[feats])
    df = df.assign(pred=np.array(model_art["class_names"])[proba.argmax(1)])
    known = df[df["pred"] == df["execution_target"]]
    excl = 1 - len(known) / len(df)
    pols = ["FIFO", "RR", "SJF", "LPT"]
    res = {p: [] for p in pols}
    util = {p: [] for p in pols}
    for _ in range(batches):
        b = known.iloc[rng.choice(len(known), size=batch_size, replace=False)]
        for p in pols:
            mk, busy_tot, slots_tot = 0.0, 0.0, 0
            per = {}
            for tgt, g in b.groupby("pred"):
                k = DEV[tgt]
                mkd, busy = simulate_device(list(zip(g["execution_time_ms"], g["memory_usage_mb"])),
                                            cfg[f"{k}_slots"], cfg[f"{k}_mem"], p)
                per[k] = (mkd, busy)
            mk = max(v[0] for v in per.values())
            busy_tot = sum(v[1] for v in per.values())
            slots_tot = sum(cfg[f"{k}_slots"] for k in per)
            res[p].append(mk)
            util[p].append(busy_tot / (slots_tot * mk) if mk > 0 else 0.0)
    out = {"excluded_misrouted_fraction": round(float(excl), 4), "batches": batches, "batch_size": batch_size,
           "assumptions": cfg, "policies": {}}
    base = np.array(res["FIFO"])
    for p in pols:
        a = np.array(res[p])
        d = a - base
        ci = 1.96 * d.std(ddof=1) / np.sqrt(len(d)) if p != "FIFO" and len(d) > 1 else 0.0
        out["policies"][p] = {"makespan_ms_mean": round(float(a.mean()), 3),
                              "utilisation_mean": round(float(np.mean(util[p])), 4),
                              "makespan_change_vs_FIFO_pct": round(float(100 * d.mean() / base.mean()), 2),
                              "change_95ci_pct": round(float(100 * ci / base.mean()), 2)}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--model", default="model/workload_partitioning_best_model.joblib")
    ap.add_argument("--batches", type=int, default=300)
    ap.add_argument("--batch-size", type=int, default=50)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--cpu-slots", type=int, default=8); ap.add_argument("--gpu-slots", type=int, default=2)
    ap.add_argument("--qpu-slots", type=int, default=1)
    ap.add_argument("--cpu-mem", type=float, default=16384); ap.add_argument("--gpu-mem", type=float, default=8192)
    ap.add_argument("--qpu-mem", type=float, default=1024)
    a = ap.parse_args()
    cfg = dict(cpu_slots=a.cpu_slots, gpu_slots=a.gpu_slots, qpu_slots=a.qpu_slots,
               cpu_mem=a.cpu_mem, gpu_mem=a.gpu_mem, qpu_mem=a.qpu_mem)
    df = pd.read_excel(a.data) if a.data.endswith((".xlsx", ".xls")) else pd.read_csv(a.data)
    res = run(df, joblib.load(a.model), a.batches, a.batch_size, cfg, a.seed)
    print(json.dumps(res, indent=2))
    json.dump(res, open("scheduling_results.json", "w"), indent=2)


if __name__ == "__main__":
    main()
