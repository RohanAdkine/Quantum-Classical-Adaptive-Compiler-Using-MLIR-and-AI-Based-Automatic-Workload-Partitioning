"""Hybrid placement optimizer over TaskGraph + hybrid_cost_model.

Minimizes total estimated time = sum(segment_time * repeat) + sum(transfer_time).
Uses exhaustive search for <= 10 segments and a greedy pass above that.
"""
import itertools
from typing import Any, Dict, List, Optional

from hybrid_cost_model import (
    ASSUMED_CONSTANTS,
    COST_SOURCES,
    allowed_devices_for_segment,
    estimate_segment_time_ms,
    predict_prior,
    transfer_cost_ms,
)
from hybrid_segmenter import TaskGraph


def _evaluate_assignment(
    assignment: Dict[str, str],
    task_graph: TaskGraph,
    seg_costs: Dict[str, Dict[str, Dict[str, Any]]],
) -> Dict[str, Any]:
    seg_map = task_graph.segment_map()
    compute_ms = 0.0
    for sname in task_graph.topo_order:
        seg = seg_map[sname]
        dev = assignment[sname]
        compute_ms += seg_costs[sname][dev]["time_ms"] * seg.repeat

    transfer_ms = 0.0
    edge_details = []
    for e in task_graph.edges:
        du, dv = assignment[e.src], assignment[e.dst]
        reps = min(seg_map[e.src].repeat, seg_map[e.dst].repeat)
        t_one, t_note = transfer_cost_ms(e.nbytes, du, dv)
        t_tot = round(t_one * reps, 4)
        transfer_ms += t_tot
        edge_details.append({
            "src": e.src,
            "dst": e.dst,
            "item": e.item,
            "nbytes": e.nbytes,
            "src_device": du,
            "dst_device": dv,
            "repeat": reps,
            "per_transfer_ms": t_one,
            "total_transfer_ms": t_tot,
            "note": t_note,
        })

    return {
        "compute_ms": round(compute_ms, 4),
        "transfer_ms": round(transfer_ms, 4),
        "total_ms": round(compute_ms + transfer_ms, 4),
        "edges": edge_details,
    }


def _disagreement_reason(seg_kind: str, chosen: str, rf_target: str, hint: str, seg_costs: Dict[str, Dict[str, Any]]) -> str:
    if hint != "auto":
        return f"explicit device_hint/override '{hint}' overrode Random Forest ({rf_target})"
    if seg_kind == "cpp" and rf_target == "Quantum":
        return f"C++ segment cannot lower to QPU; cost model assigned {chosen}"
    if seg_kind == "qasm" and rf_target != "Quantum":
        return f"OpenQASM segment must execute on QPU; Random Forest recommended {rf_target}"
    c_chosen = seg_costs[chosen]["time_ms"]
    c_rf = seg_costs.get(rf_target, {}).get("time_ms")
    if chosen == "CPU" and rf_target == "GPU":
        return (f"cost model kept segment on CPU ({c_chosen:.3f} ms) because GPU ({c_rf:.3f} ms) "
                "plus PCIe transfer/launch overhead is slower")
    if chosen == "GPU" and rf_target == "CPU":
        return f"cost model chose GPU ({c_chosen:.3f} ms) over CPU ({c_rf:.3f} ms) after accounting for transfers"
    return f"cost model selected {chosen} over Random Forest recommendation {rf_target}"


def plan_placement(
    task_graph: TaskGraph,
    force_devices: Optional[Dict[str, str]] = None,
    allow_gpu: bool = True,
) -> Dict[str, Any]:
    """Compute recommended hybrid device placement vs all-CPU baseline."""
    force_devices = force_devices or {}
    seg_map = task_graph.segment_map()

    allowed: Dict[str, List[str]] = {}
    seg_costs: Dict[str, Dict[str, Dict[str, Any]]] = {}
    priors: Dict[str, Dict[str, Any]] = {}

    for sname in task_graph.topo_order:
        seg = seg_map[sname]
        devs = allowed_devices_for_segment(seg, force_devices)
        if not allow_gpu and "GPU" in devs and sname not in force_devices and seg.device_hint == "auto":
            devs = [d for d in devs if d != "GPU"] or ["CPU"]
        allowed[sname] = devs
        priors[sname] = predict_prior(seg.features, warnings=seg.warnings, is_qasm=(seg.kind == "qasm"))
        seg_costs[sname] = {d: estimate_segment_time_ms(seg, d) for d in devs}

    order = list(task_graph.topo_order)
    if len(order) <= 10:
        algorithm = "exhaustive"
        best_assign: Optional[Dict[str, str]] = None
        best_eval: Optional[Dict[str, Any]] = None
        for combo in itertools.product(*(allowed[s] for s in order)):
            cand = dict(zip(order, combo))
            ev = _evaluate_assignment(cand, task_graph, seg_costs)
            if best_eval is None or ev["total_ms"] < best_eval["total_ms"]:
                best_assign = cand
                best_eval = ev
    else:
        algorithm = "greedy"
        best_assign = {}
        for sname in order:
            seg = seg_map[sname]
            best_d, best_score = None, None
            for d in allowed[sname]:
                score = seg_costs[sname][d]["time_ms"] * seg.repeat
                for e in task_graph.edges:
                    if e.dst == sname and e.src in best_assign:
                        t_one, _ = transfer_cost_ms(e.nbytes, best_assign[e.src], d)
                        score += t_one * min(seg_map[e.src].repeat, seg.repeat)
                if best_score is None or score < best_score:
                    best_d, best_score = d, score
            best_assign[sname] = best_d  # type: ignore[assignment]
        best_eval = _evaluate_assignment(best_assign, task_graph, seg_costs)

    assert best_assign is not None and best_eval is not None

    # All-CPU baseline (QPU-only segments stay on Quantum in both)
    baseline_assign = {s: ("Quantum" if seg_map[s].kind == "qasm" else "CPU") for s in order}
    baseline_costs = {}
    for s in order:
        baseline_costs[s] = dict(seg_costs[s])
        if baseline_assign[s] not in baseline_costs[s]:
            baseline_costs[s][baseline_assign[s]] = estimate_segment_time_ms(seg_map[s], baseline_assign[s])
    baseline_eval = _evaluate_assignment(baseline_assign, task_graph, baseline_costs)

    placements = []
    disagreements = []
    for sname in order:
        seg = seg_map[sname]
        chosen = best_assign[sname]
        rf = priors[sname]["recommended_target"]
        hint = force_devices.get(sname, seg.device_hint)
        disagrees = chosen != rf
        reason = _disagreement_reason(seg.kind, chosen, rf, hint, seg_costs[sname]) if disagrees else ""
        if disagrees:
            disagreements.append({"segment": sname, "cost_model": chosen, "rf_recommendation": rf, "reason": reason})

        chosen_info = seg_costs[sname][chosen]
        placements.append({
            "segment": sname,
            "kind": seg.kind,
            "repeat": seg.repeat,
            "assigned_device": chosen,
            "rf_recommended_target": rf,
            "rf_confidence": priors[sname]["confidence"],
            "rf_probabilities": priors[sname]["probabilities"],
            "disagrees_with_rf": disagrees,
            "disagreement_reason": reason,
            "estimated_single_ms": chosen_info["time_ms"],
            "estimated_total_ms": round(chosen_info["time_ms"] * seg.repeat, 4),
            "estimate_source": chosen_info["estimate_source"],
            "estimate_details": chosen_info["details"],
            "extraction_confidence": seg.extraction_confidence,
            "reliability": seg.reliability,
            "warnings": seg.warnings,
            "features": seg.features,
            "per_device_estimates": seg_costs[sname],
        })

    speedup = round(baseline_eval["total_ms"] / best_eval["total_ms"], 4) if best_eval["total_ms"] > 0 else 1.0
    return {
        "algorithm": algorithm,
        "placements": placements,
        "edge_transfers": best_eval["edges"],
        "hybrid_estimated_compute_ms": best_eval["compute_ms"],
        "hybrid_estimated_transfer_ms": best_eval["transfer_ms"],
        "hybrid_estimated_total_ms": best_eval["total_ms"],
        "all_cpu_estimated_compute_ms": baseline_eval["compute_ms"],
        "all_cpu_estimated_transfer_ms": baseline_eval["transfer_ms"],
        "all_cpu_estimated_total_ms": baseline_eval["total_ms"],
        "estimated_speedup_vs_all_cpu": speedup,
        "disagreements": disagreements,
        "assumed_constants": ASSUMED_CONSTANTS,
        "cost_sources": COST_SOURCES,
        "note": "Recommended placement from static cost model and profiled-device priors; not a proven optimal schedule.",
    }
