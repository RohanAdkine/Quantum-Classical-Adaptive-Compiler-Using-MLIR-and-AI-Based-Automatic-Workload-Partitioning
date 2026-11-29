"""Execute a hybrid placement plan and an all-CPU baseline in topological order.

Reuses existing backend functions in backends.py (cpu_backend, gpu_backend, qpu_backend)
and passes live data between segments in memory (NumPy / QASM parameter binding).
"""
import json
import os
import re
import subprocess
import tempfile
import time
from typing import Any, Dict, List, Optional

import numpy as np

from backends import cpu_backend, gpu_backend, qpu_backend
from frontend import LLVM_BIN
from hybrid_cost_model import transfer_cost_ms
from hybrid_segmenter import DTYPE_C, Segment, TaskGraph

_BIND_RE = re.compile(r"^(.+?)\(([^)]*)\)(.*?//\s*@bind\s+([A-Za-z_]\w*)(?:\[(\d+)\])?.*)$")


def _bind_qasm_params(qasm_text: str, data_store: Dict[str, np.ndarray]) -> str:
    """Substitute `// @bind var[idx]` gate parameters from in-memory data_store."""
    out_lines = []
    for raw in qasm_text.splitlines():
        m = _BIND_RE.match(raw)
        if m:
            prefix, _old_args, suffix, vname, idx_s = m.groups()
            arr = data_store.get(vname)
            if arr is not None:
                idx = int(idx_s) if idx_s is not None else 0
                val = float(arr.flat[idx % arr.size]) if arr.size > 0 else 0.0
                out_lines.append(f"{prefix}({val:.6f}){suffix}")
                continue
        out_lines.append(raw)
    return "\n".join(out_lines) + "\n"


def _compile_cpp_state_binary(seg: Segment, workdir: str) -> Optional[str]:
    """Compile a stdin/stdout JSON state-exchange harness once per C++ segment."""
    if not seg.inputs and not seg.outputs:
        return None
    body = seg.source.strip()
    if re.search(r"\bvoid\s+kernel\s*\(", body):
        return None

    harness_path = os.path.join(workdir, f"{seg.name}_state.cpp")
    exe_path = os.path.join(workdir, f"{seg.name}_state.bin")
    decls = ["#include <cstdio>", "#include <cmath>"]
    declared = set()
    for it in seg.inputs + seg.outputs:
        if it.name in declared:
            continue
        declared.add(it.name)
        c_ty = DTYPE_C[it.dtype]
        if it.is_array or it.count > 1:
            decls.append(f"static {c_ty} {it.name}[{it.count}];")
        else:
            decls.append(f"static {c_ty} {it.name};")

    read_lines = []
    for it in seg.inputs:
        is_int = it.dtype in ("int", "int32", "int64", "long", "uint32", "bool", "char")
        if it.is_array or it.count > 1:
            read_lines.append(f"  for (int _i = 0; _i < {it.count}; _i++) {{")
            if is_int:
                read_lines.append(f"    long long _v = 0; if (std::scanf(\"%lld\", &_v) == 1) {it.name}[_i] = ({DTYPE_C[it.dtype]})_v;")
            else:
                read_lines.append(f"    double _v = 0.0; if (std::scanf(\"%lf\", &_v) == 1) {it.name}[_i] = ({DTYPE_C[it.dtype]})_v;")
            read_lines.append("  }")
        else:
            if is_int:
                read_lines.append(f"  {{ long long _v = 0; if (std::scanf(\"%lld\", &_v) == 1) {it.name} = ({DTYPE_C[it.dtype]})_v; }}")
            else:
                read_lines.append(f"  {{ double _v = 0.0; if (std::scanf(\"%lf\", &_v) == 1) {it.name} = ({DTYPE_C[it.dtype]})_v; }}")

    print_lines = ['  std::printf("{");']
    for o_idx, it in enumerate(seg.outputs):
        if o_idx > 0:
            print_lines.append('  std::printf(",");')
        is_int = it.dtype in ("int", "int32", "int64", "long", "uint32", "bool", "char")
        fmt = "%lld" if is_int else "%.10g"
        cast_ty = "long long" if is_int else "double"
        print_lines.append(f'  std::printf("\\"{it.name}\\":[");')
        for i in range(it.count):
            sep = "," if i > 0 else ""
            expr = f"{it.name}[{i}]" if (it.is_array or it.count > 1) else it.name
            print_lines.append(f'  std::printf("{sep}{fmt}", ({cast_ty})({expr}));')
        print_lines.append('  std::printf("]");')
    print_lines.append('  std::printf("}\\n");')

    indented = "\n".join(f"  {ln}" if ln.strip() else "" for ln in body.splitlines())
    src_text = "\n".join(decls + [
        "int main() {",
        *read_lines,
        indented,
        *print_lines,
        "  return 0;",
        "}",
    ]) + "\n"

    with open(harness_path, "w", encoding="utf-8") as fh:
        fh.write(src_text)
    clang = os.path.join(LLVM_BIN, "clang++")
    comp = subprocess.run([clang, "-O2", harness_path, "-o", exe_path, "-lm"], capture_output=True, text=True)
    return exe_path if comp.returncode == 0 else None


def _run_cpp_state_step(seg: Segment, exe_path: Optional[str], data_store: Dict[str, np.ndarray]) -> None:
    if not exe_path:
        return
    tokens = []
    for it in seg.inputs:
        arr = data_store.get(it.name)
        is_int = it.dtype in ("int", "int32", "int64", "long", "uint32", "bool", "char")
        for i in range(it.count):
            v = float(arr.flat[i]) if (arr is not None and i < arr.size) else 0.0
            tokens.append(str(int(round(v))) if is_int else f"{v:.10g}")
    stdin_data = " ".join(tokens) + "\n"
    run = subprocess.run([exe_path], input=stdin_data, capture_output=True, text=True, timeout=30)
    if run.returncode == 0 and run.stdout.strip():
        parsed = json.loads(run.stdout.strip())
        for it in seg.outputs:
            if it.name in parsed:
                data_store[it.name] = np.array(parsed[it.name], dtype=float)


def _counts_to_array(qpu_res: Dict[str, Any], expected_count: int) -> np.ndarray:
    """Convert Aer counts_top5 into an integer frequency array of length expected_count."""
    arr = np.zeros(max(1, expected_count), dtype=float)
    for bitstr, cnt in qpu_res.get("counts_top5") or []:
        clean = str(bitstr).replace(" ", "")
        try:
            idx = int(clean, 2) % arr.size
        except ValueError:
            idx = 0
        arr[idx] += float(cnt)
    return arr


def _execute_plan(
    task_graph: TaskGraph,
    device_map: Dict[str, str],
    outdir: str,
    label: str,
) -> Dict[str, Any]:
    """Execute one assignment in topological order, measuring execution time and passing data."""
    os.makedirs(outdir, exist_ok=True)
    seg_map = task_graph.segment_map()
    data_store: Dict[str, np.ndarray] = {}
    for s in task_graph.segments:
        for inp in s.inputs:
            if inp.name not in data_store:
                data_store[inp.name] = np.zeros(inp.count, dtype=float)

    timeline: List[Dict[str, Any]] = []
    total_wall_ms = 0.0
    total_transfer_ms = 0.0

    for e in task_graph.edges:
        reps = min(seg_map[e.src].repeat, seg_map[e.dst].repeat)
        t_one, _ = transfer_cost_ms(e.nbytes, device_map[e.src], device_map[e.dst])
        total_transfer_ms += t_one * reps

    for sname in task_graph.topo_order:
        seg = seg_map[sname]
        target = device_map[sname]
        seg_dir = os.path.join(outdir, f"{label}_{sname}")
        os.makedirs(seg_dir, exist_ok=True)

        actual_device = target
        fallback = False
        fallback_reason = ""
        res: Dict[str, Any] = {}

        if seg.kind == "cpp":
            cpp_path = os.path.join(seg_dir, f"{sname}.cpp")
            with open(cpp_path, "w", encoding="utf-8") as fh:
                fh.write(seg.cpp_wrapper_source or seg.source)

            if target == "GPU":
                res = gpu_backend(cpp_path, {}, seg_dir, seg.features)
                if res.get("status") != "REAL":
                    fallback = True
                    fallback_reason = res.get("notes", "GPU backend fell back to template; executed on CPU")
                    actual_device = "CPU"
                    res = cpu_backend(cpp_path, {}, seg_dir, run=True)
            else:
                res = cpu_backend(cpp_path, {}, seg_dir, run=True)

            # Compile state harness once outside repeat timing, then run repeat times
            state_exe = _compile_cpp_state_binary(seg, seg_dir)
            t_exec = time.perf_counter()
            for _ in range(seg.repeat):
                _run_cpp_state_step(seg, state_exe, data_store)
            state_wall_ms = (time.perf_counter() - t_exec) * 1e3

            # Backend kernel timing * repeat (if GPU ran once, or CPU native timing * repeat)
            single_ms = float(res.get("runtime_ms") or 0.0)
            measured_ms = round(single_ms * seg.repeat if single_ms > 0 else state_wall_ms, 3)

        elif seg.kind == "qasm":
            actual_device = "Quantum"
            t_q = time.perf_counter()
            qasm_runs = []
            for it_i in range(seg.repeat):
                bound_qasm = _bind_qasm_params(seg.source, data_store)
                res = qpu_backend(bound_qasm, seg_dir, name=f"{sname}_iter{it_i}")
                qasm_runs.append(res)
                for out in seg.outputs:
                    data_store[out.name] = _counts_to_array(res, out.count)
            measured_ms = round((time.perf_counter() - t_q) * 1e3, 3)
            res = qasm_runs[-1]
        else:
            raise ValueError(f"unsupported segment kind '{seg.kind}'")

        total_wall_ms += measured_ms
        timeline.append({
            "segment": sname,
            "kind": seg.kind,
            "repeat": seg.repeat,
            "planned_device": target,
            "actual_device": actual_device,
            "fallback": fallback,
            "fallback_reason": fallback_reason,
            "status": res.get("status", "UNKNOWN"),
            "backend_kind": res.get("kind"),
            "measured_wall_ms": measured_ms,
            "single_kernel_ms": res.get("runtime_ms"),
            "counts_top5": res.get("counts_top5"),
            "notes": res.get("notes", ""),
        })

    final_data = {k: [round(float(x), 6) for x in v.tolist()] for k, v in data_store.items()}
    return {
        "timeline": timeline,
        "measured_compute_wall_ms": round(total_wall_ms, 3),
        "modeled_transfer_ms": round(total_transfer_ms, 3),
        "total_ms": round(total_wall_ms + total_transfer_ms, 3),
        "final_data": final_data,
    }


def run_hybrid_plan(
    task_graph: TaskGraph,
    placement: Dict[str, Any],
    outdir: Optional[str] = None,
) -> Dict[str, Any]:
    """Execute both the chosen hybrid plan and an all-CPU baseline and compare measured times."""
    outdir = outdir or tempfile.mkdtemp(prefix="hybrid_run_")
    hybrid_map = {p["segment"]: p["assigned_device"] for p in placement["placements"]}
    all_cpu_map = {s.name: ("Quantum" if s.kind == "qasm" else "CPU") for s in task_graph.segments}

    hybrid_exec = _execute_plan(task_graph, hybrid_map, outdir, "hybrid")
    baseline_exec = _execute_plan(task_graph, all_cpu_map, outdir, "allcpu")

    h_tot = hybrid_exec["total_ms"]
    b_tot = baseline_exec["total_ms"]
    measured_speedup = round(b_tot / h_tot, 4) if h_tot > 0 else 1.0

    return {
        "hybrid": hybrid_exec,
        "all_cpu_baseline": baseline_exec,
        "measured_speedup_vs_all_cpu": measured_speedup,
        "hybrid_is_faster": h_tot <= b_tot,
        "note": "Measured wall time reflects kernel/simulator runtime plus modeled transfer latency; GPU skeletons fall back to CPU.",
    }
