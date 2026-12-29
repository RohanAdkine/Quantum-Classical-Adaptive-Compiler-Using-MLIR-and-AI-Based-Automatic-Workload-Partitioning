"""Cost model for hybrid segments and cross-device transfers.

Every constant below is explicitly tagged ASSUMED vs MEASURED.
The Random Forest model is used ONLY as a profiled-device recommendation prior,
NOT as a runtime predictor.
"""
import math
import os
from typing import Any, Dict, List, Optional, Tuple

import joblib
import numpy as np
import pandas as pd

from compile_and_recommend import MODEL, build_model_features
from hybrid_segmenter import Segment

# =============================================================================
# COST MODEL CONSTANTS (ASSUMED vs MEASURED)
# =============================================================================
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MEASURED_BENCH_CSV = os.path.join(BASE_DIR, "measured_results.csv")     # MEASURED (Tesla T4 / CPU)
MEASURED_PIPE_CSV = os.path.join(BASE_DIR, "results_pipeline.csv")      # MEASURED (local CPU LLVM -O0)

# Hardware / transfer constants — ALL ASSUMED unless overridden by measured rows
ASSUMED_CONSTANTS = {
    # CPU / GPU analytic compute throughput & fixed overhead (ASSUMED)
    "cpu_ops_per_ms": 1.5e7,          # ASSUMED: ~15 GFLOP/s effective single/multi-core CPU
    "cpu_call_overhead_ms": 0.02,     # ASSUMED: function dispatch overhead
    "gpu_ops_per_ms": 3.0e8,          # ASSUMED: ~300 GFLOP/s effective GPU kernel throughput
    "gpu_launch_overhead_ms": 0.08,   # ASSUMED: CUDA kernel launch latency

    # CPU <-> GPU PCIe transfer model (ASSUMED)
    "pcie_bandwidth_bytes_per_ms": 12.0e6,  # ASSUMED: 12 GB/s effective PCIe Gen3 x16
    "pcie_fixed_latency_ms": 0.05,          # ASSUMED: H2D/D2H driver latency

    # CPU <-> QPU (Aer simulator) model (ASSUMED)
    "qpu_fixed_overhead_ms": 2.5,           # ASSUMED: transpilation + simulator setup
    "qpu_per_gate_ms": 0.015,               # ASSUMED: per-gate simulation cost (scaled by 2^(n/6))
    "qpu_shots": 1024,                      # MEASURED/CONFIG: default Aer shots in backends.py
    "qpu_param_serialize_ms": 0.05,         # ASSUMED: classical parameter / counts marshalling
    "qpu_serial_bw_bytes_per_ms": 1.0e6,    # ASSUMED: 1 GB/s local memory copy / serialization
    "qpu_max_qubits": 20,                   # MEASURED/CONFIG: backends.qpu_backend simulation limit
}

COST_SOURCES = {
    "measured_benchmarks": "measured_results.csv (Tesla T4 vs vCPU) & results_pipeline.csv (local LLVM -O0)",
    "analytic_and_transfer": "ASSUMED constants in hybrid_cost_model.ASSUMED_CONSTANTS",
}

_MODEL_CACHE: Optional[Dict[str, Any]] = None
_MEASURED_DF_CACHE: Optional[pd.DataFrame] = None


def _load_model_art() -> Dict[str, Any]:
    global _MODEL_CACHE
    if _MODEL_CACHE is None:
        _MODEL_CACHE = joblib.load(MODEL)
    return _MODEL_CACHE


def _load_measured_df() -> pd.DataFrame:
    global _MEASURED_DF_CACHE
    if _MEASURED_DF_CACHE is None:
        if os.path.isfile(MEASURED_BENCH_CSV):
            _MEASURED_DF_CACHE = pd.read_csv(MEASURED_BENCH_CSV)
        else:
            _MEASURED_DF_CACHE = pd.DataFrame()
    return _MEASURED_DF_CACHE


def predict_prior(features: Dict[str, Any], warnings: Optional[List[str]] = None, is_qasm: bool = False) -> Dict[str, Any]:
    """Return Random Forest profiled-device recommendation & probabilities (prior only)."""
    art = _load_model_art()
    enriched = build_model_features(features, warnings=warnings, is_qasm=is_qasm)
    row = pd.DataFrame([enriched])[art["feature_names"]]
    probs = art["model"].predict_proba(row)[0]
    classes = list(art["class_names"])
    best_idx = int(np.argmax(probs))
    return {
        "recommended_target": classes[best_idx],
        "confidence": round(float(probs[best_idx]), 4),
        "probabilities": {c: round(float(p), 4) for c, p in zip(classes, probs)},
        "note": "profiled-device recommendation prior; not a runtime prediction",
    }


def allowed_devices_for_segment(seg: Segment, force_map: Optional[Dict[str, str]] = None) -> List[str]:
    """Return valid target devices for a segment, respecting kind and user overrides."""
    hint = (force_map or {}).get(seg.name, seg.device_hint).lower()
    hint_map = {"cpu": "CPU", "gpu": "GPU", "qpu": "Quantum", "quantum": "Quantum"}

    if seg.kind == "qasm":
        qubits = int(seg.features.get("input_size", 0))
        if qubits > ASSUMED_CONSTANTS["qpu_max_qubits"]:
            raise ValueError(f"qasm segment '{seg.name}' has {qubits} qubits > {ASSUMED_CONSTANTS['qpu_max_qubits']} simulator limit")
        if hint in ("cpu", "gpu"):
            raise ValueError(f"qasm segment '{seg.name}' cannot run on '{hint}'")
        return ["Quantum"]

    if seg.kind == "cpp":
        if hint in ("qpu", "quantum"):
            raise ValueError(f"cpp segment '{seg.name}' cannot run on QPU")
        if hint in ("cpu", "gpu"):
            return [hint_map[hint]]
        return ["CPU", "GPU"]

    raise ValueError(f"unknown segment kind '{seg.kind}'")


def _infer_benchmark_workload(seg: Segment) -> Optional[str]:
    """Match a C++ segment to a benchmark workload name in measured_results.csv if applicable."""
    n = max(int(seg.features.get("input_size", 0)), 0)
    ops = int(seg.features.get("operation_count", 0))
    loops = int(seg.features.get("loop_count", 0))
    branches = int(seg.features.get("branch_count", 0))

    if loops == 3 and branches == 0 and n > 0 and ops == 2 * (n ** 3):
        return "matmul"
    if loops == 2 and branches == 0 and n > 2 and ops > 0 and ops % (5 * (n - 2)) == 0:
        return "stencil_1d"

    lname = seg.name.lower()
    for candidate in ("matmul", "stencil_1d", "vector_add", "reduction_sum", "prefix_sum", "sort", "histogram", "spmv"):
        if candidate.split("_")[0] in lname:
            return candidate
    return None


def _interpolate_measured(workload: str, input_size: int, device: str) -> Optional[float]:
    """Log-interpolate measured CPU or GPU kernel ms from measured_results.csv if within measured range."""
    df = _load_measured_df()
    if df.empty:
        return None
    sub = df[df["workload"] == workload].sort_values("input_size")
    if sub.empty:
        return None
    col = "cpu_ms_median" if device == "CPU" else "gpu_kernel_ms_median"
    xs = sub["input_size"].to_numpy(dtype=float)
    ys = sub[col].to_numpy(dtype=float)
    if input_size < xs.min() or input_size > xs.max():
        return None
    lx = np.log2(np.maximum(xs, 1.0))
    ly = np.log10(np.maximum(ys, 1e-6))
    val = float(10.0 ** np.interp(math.log2(max(input_size, 1)), lx, ly))
    return round(val, 4)


def estimate_segment_time_ms(seg: Segment, device: str) -> Dict[str, Any]:
    """Estimate single-invocation runtime (ms) for (segment, device).

    Returns dict(time_ms, estimate_source, details).
    """
    if device == "Quantum":
        qubits = int(seg.features.get("input_size", 1))
        gates = int(seg.features.get("operation_count", 1))
        scale = 2.0 ** max(0.0, (qubits - 4) / 3.0)
        t_ms = ASSUMED_CONSTANTS["qpu_fixed_overhead_ms"] + gates * ASSUMED_CONSTANTS["qpu_per_gate_ms"] * scale
        return {
            "time_ms": round(t_ms, 4),
            "estimate_source": "analytic",
            "details": "ASSUMED Aer simulator overhead + gate/qubit scaling",
        }

    # Prefer MEASURED benchmark interpolation for known C++ kernels
    wk = _infer_benchmark_workload(seg)
    n = int(seg.features.get("input_size", 1))
    if wk is not None:
        m_val = _interpolate_measured(wk, n, device)
        if m_val is not None:
            return {
                "time_ms": m_val,
                "estimate_source": "measured",
                "details": f"interpolated from measured_results.csv ({wk}, N={n})",
            }

    # Fallback: analytic throughput estimate (ASSUMED)
    ops = float(seg.features.get("operation_count", 1))
    if device == "CPU":
        t_ms = ASSUMED_CONSTANTS["cpu_call_overhead_ms"] + ops / ASSUMED_CONSTANTS["cpu_ops_per_ms"]
        return {"time_ms": round(t_ms, 4), "estimate_source": "analytic", "details": "ASSUMED CPU ops/ms"}
    if device == "GPU":
        t_ms = ASSUMED_CONSTANTS["gpu_launch_overhead_ms"] + ops / ASSUMED_CONSTANTS["gpu_ops_per_ms"]
        return {"time_ms": round(t_ms, 4), "estimate_source": "analytic", "details": "ASSUMED GPU ops/ms + launch latency"}
    raise ValueError(f"unsupported device '{device}'")


def transfer_cost_ms(nbytes: int, src_device: str, dst_device: str) -> Tuple[float, str]:
    """Estimate data transfer latency (ms) between src_device and dst_device (0 on same device)."""
    if src_device == dst_device or nbytes <= 0:
        return 0.0, "same device (0 ms)"

    pair = {src_device, dst_device}
    if pair == {"CPU", "GPU"}:
        ms = ASSUMED_CONSTANTS["pcie_fixed_latency_ms"] + nbytes / ASSUMED_CONSTANTS["pcie_bandwidth_bytes_per_ms"]
        return round(ms, 4), "ASSUMED PCIe H2D/D2H (12 GB/s + 0.05 ms)"

    if "Quantum" in pair:
        ms = ASSUMED_CONSTANTS["qpu_param_serialize_ms"] + nbytes / ASSUMED_CONSTANTS["qpu_serial_bw_bytes_per_ms"]
        if "GPU" in pair:
            # GPU -> QPU stages through host CPU memory
            ms += ASSUMED_CONSTANTS["pcie_fixed_latency_ms"] + nbytes / ASSUMED_CONSTANTS["pcie_bandwidth_bytes_per_ms"]
            return round(ms, 4), "ASSUMED GPU->CPU PCIe + QPU serialization"
        return round(ms, 4), "ASSUMED CPU<->QPU parameter/counts serialization"

    return 0.0, "assumed zero"
