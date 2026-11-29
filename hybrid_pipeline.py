#!/usr/bin/env python3
"""Hybrid workload partitioning orchestrator & CLI.

Usage:
  python hybrid_pipeline.py programs/hybrid/vqe_toy.hybrid.cpp --execute
  python hybrid_pipeline.py programs/hybrid/qml_pipeline.hybrid.cpp --execute --json hybrid_result.json
"""
import argparse
import json
import os
import sys
import tempfile
from typing import Any, Dict, Optional

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from hybrid_placement import plan_placement
from hybrid_runner import run_hybrid_plan
from hybrid_segmenter import segment_hybrid_file, segment_hybrid_text


def run_hybrid(
    path: str,
    defines: Optional[Dict[str, str]] = None,
    execute: bool = False,
    force_devices: Optional[Dict[str, str]] = None,
    allow_gpu: bool = True,
    outdir: Optional[str] = None,
    json_out: Optional[str] = None,
) -> Dict[str, Any]:
    """Full hybrid pipeline: parse -> segment -> features -> cost model -> placement -> optional execution."""
    workdir = outdir or tempfile.mkdtemp(prefix="hybrid_pipe_")
    tg = segment_hybrid_file(path, defines=defines, workdir=os.path.join(workdir, "seg"))
    placement = plan_placement(tg, force_devices=force_devices, allow_gpu=allow_gpu)
    result: Dict[str, Any] = {
        "source": path,
        "task_graph": tg.to_dict(),
        "placement": placement,
        "execution": None,
    }
    if execute:
        result["execution"] = run_hybrid_plan(tg, placement, outdir=os.path.join(workdir, "exec"))

    if json_out:
        with open(json_out, "w", encoding="utf-8") as fh:
            json.dump(result, fh, indent=2)
    return result


def run_hybrid_source(
    source_text: str,
    base_dir: str = ".",
    defines: Optional[Dict[str, str]] = None,
    execute: bool = False,
    force_devices: Optional[Dict[str, str]] = None,
    allow_gpu: bool = True,
    outdir: Optional[str] = None,
) -> Dict[str, Any]:
    """In-memory variant for Flask API / dashboard uploads."""
    workdir = outdir or tempfile.mkdtemp(prefix="hybrid_mem_")
    tg = segment_hybrid_text(source_text, base_dir=base_dir, defines=defines, workdir=os.path.join(workdir, "seg"))
    placement = plan_placement(tg, force_devices=force_devices, allow_gpu=allow_gpu)
    result: Dict[str, Any] = {
        "source": "<inline>",
        "task_graph": tg.to_dict(),
        "placement": placement,
        "execution": None,
    }
    if execute:
        result["execution"] = run_hybrid_plan(tg, placement, outdir=os.path.join(workdir, "exec"))
    return result


def _print_table(result: Dict[str, Any]) -> None:
    pl = result["placement"]
    ex = result.get("execution")
    ex_map = {t["segment"]: t for t in ex["hybrid"]["timeline"]} if ex else {}

    print(f"\nHybrid Partitioning Plan ({pl['algorithm']}) — {result['source']}")
    print("=" * 98)
    hdr = f"{'Segment':16s} {'Kind':5s} {'Rep':>4s} {'Plan':8s} {'RF':8s} {'Est(ms)':>9s} {'Src':9s} {'Conf':6s}"
    if ex:
        hdr += f" {'Actual':8s} {'Wall(ms)':>9s} {'FB':3s}"
    print(hdr)
    print("-" * 98)

    for p in pl["placements"]:
        row = (f"{p['segment']:16s} {p['kind']:5s} {p['repeat']:4d} {p['assigned_device']:8s} "
               f"{p['rf_recommended_target']:8s} {p['estimated_total_ms']:9.3f} {p['estimate_source']:9s} "
               f"{p['extraction_confidence']:6s}")
        if ex and p["segment"] in ex_map:
            t = ex_map[p["segment"]]
            fb = "YES" if t["fallback"] else "no"
            row += f" {t['actual_device']:8s} {t['measured_wall_ms']:9.3f} {fb:3s}"
        print(row)
        if p["disagrees_with_rf"]:
            print(f"   [RF disagreement] {p['disagreement_reason']}")
        if p["reliability"] != "OK":
            print(f"   [WARNING] {p['reliability']}")

    print("-" * 98)
    print(f"Estimated Total : Hybrid = {pl['hybrid_estimated_total_ms']:.3f} ms "
          f"(compute {pl['hybrid_estimated_compute_ms']:.3f} + transfer {pl['hybrid_estimated_transfer_ms']:.3f}) "
          f"| All-CPU = {pl['all_cpu_estimated_total_ms']:.3f} ms "
          f"| Est. Speedup = {pl['estimated_speedup_vs_all_cpu']:.2f}x")
    if ex:
        h = ex["hybrid"]
        b = ex["all_cpu_baseline"]
        print(f"Measured Total  : Hybrid = {h['total_ms']:.3f} ms "
              f"(wall {h['measured_compute_wall_ms']:.3f} + transfer {h['modeled_transfer_ms']:.3f}) "
              f"| All-CPU = {b['total_ms']:.3f} ms "
              f"| Measured Speedup = {ex['measured_speedup_vs_all_cpu']:.2f}x")
    print(f"Note: {pl['note']}\n")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("source", help="Path to .hybrid.cpp file")
    ap.add_argument("-D", action="append", default=[], metavar="NAME=VALUE")
    ap.add_argument("--execute", action="store_true", help="Execute hybrid plan and all-CPU baseline")
    ap.add_argument("--force-device", action="append", default=[], metavar="NAME=cpu|gpu|qpu")
    ap.add_argument("--no-gpu", action="store_true", help="Disable GPU placement for auto segments")
    ap.add_argument("--json", default="hybrid_result.json", help="Output JSON path (default: hybrid_result.json)")
    args = ap.parse_args()

    try:
        defines = dict(x.split("=", 1) for x in args.D if "=" in x)
        force_map = {}
        for item in args.force_device:
            if "=" not in item:
                raise ValueError(f"invalid --force-device '{item}' (expected NAME=cpu|gpu|qpu)")
            k, v = item.split("=", 1)
            force_map[k.strip()] = v.strip().lower()
        res = run_hybrid(
            args.source,
            defines=defines,
            execute=args.execute,
            force_devices=force_map,
            allow_gpu=not args.no_gpu,
            json_out=args.json,
        )
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        sys.exit(2)

    _print_table(res)
    print(f"Wrote {args.json}")


if __name__ == "__main__":
    main()
