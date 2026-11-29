# Hybrid Quantum-Classical Partitioning Subsystem

Extends the single-target compiler prototype to split explicit multi-region programs into a dependency DAG, assign each segment to `CPU`, `GPU`, or `Quantum` using the Random Forest prior + a cost model, and execute segments in topological order across LLVM, CuPy NVRTC CUDA, and Qiskit Aer.

---

## 1. Hybrid Format (`hybrid_format.md`)

Regions are declared explicitly with `// @region ...` and `// @endregion` directives, plus optional `// @loop count=<N> regions=<r1,r2,...>`:

```cpp
// @region name=prep device_hint=auto inputs=- outputs=params:double[8]
for (int i = 0; i < 8; i++) params[i] = 0.2 * (i + 1);
// @endregion

// @region name=circuit kind=qasm file=circuits/vqe_ansatz.qasm inputs=params:double[8] outputs=counts:int[16]
// @endregion
```

Inside `.qasm` circuits, gate parameters can carry `// @bind <var>[<idx>]` comments so runtime values computed by upstream classical segments are substituted cleanly before Aer simulation while preserving static Qiskit parsing.

---

## 2. Pipeline & Placement Algorithm

1. **Segmentation (`hybrid_segmenter.py`)**:
   - Parses regions and builds a directed acyclic graph (DAG) from `outputs -> inputs` (with cycle detection and line-numbered `HybridParseError`).
   - Wraps each `cpp` region into `extern "C" void kernel()`, runs `frontend.cpp_to_mlir()` + `features.extract_features()`, and runs `qasm_features.extract_qasm_features()` on `qasm` regions.
   - Preserves `UNRELIABLE` / `CAUTION` extraction confidence flags per segment.
2. **Cost Model (`hybrid_cost_model.py`)**:
   - Loads `model/workload_partitioning_best_model.joblib` strictly as a **profiled-device recommendation prior** (`predict_prior`).
   - Estimates per-segment compute time using `measured_results.csv` log-interpolation (`estimate_source="measured"`) when matched, otherwise analytic throughput (`estimate_source="analytic"`).
   - Models inter-device transfer time (`transfer_cost_ms`).
3. **Placement (`hybrid_placement.py`)**:
   - Minimizes $\sum_s \text{time}(s, d_s) \cdot \text{repeat}_s + \sum_{(u,v)\in E} \text{transfer}(e, d_u, d_v) \cdot \min(\text{repeat}_u, \text{repeat}_v)$.
   - Uses **exhaustive search** for `<= 10` segments and greedy topological placement above that.
   - Compares against an **all-CPU baseline** (`qasm` segments stay on Quantum in both) and flags every segment where cost-model placement disagrees with the Random Forest prior.
4. **Execution (`hybrid_runner.py`)**:
   - Executes segments in topological order using `cpu_backend`, `gpu_backend` (with automatic fallback to CPU if GPU returns `TEMPLATE`), and `qpu_backend` (`1024` shots on Aer).
   - Passes live NumPy arrays and QASM parameter bindings in memory between segments, then runs the all-CPU baseline to report measured speedup honestly.

---

## 3. Cost Model Constants (Assumed vs. Measured)

| Constant / Source | Status | Value |
|---|---|---|
| `measured_results.csv` (`cpu_ms_median`, `gpu_kernel_ms_median`) | **MEASURED** | Tesla T4 vs 2 vCPUs (used via log-interpolation for matched kernels) |
| `qpu_shots` / `qpu_max_qubits` | **CONFIG** | `1024` shots, max `20` qubits (`backends.qpu_backend`) |
| `cpu_ops_per_ms` / `cpu_call_overhead_ms` | **ASSUMED** | `15.0` GFLOP/s (`1.5e7` ops/ms), `0.02 ms` dispatch |
| `gpu_ops_per_ms` / `gpu_launch_overhead_ms` | **ASSUMED** | `300.0` GFLOP/s (`3.0e8` ops/ms), `0.08 ms` launch |
| `pcie_bandwidth_bytes_per_ms` / `pcie_fixed_latency_ms` | **ASSUMED** | `12.0 GB/s` (`1.2e7` B/ms), `0.05 ms` latency |
| `qpu_fixed_overhead_ms` / `qpu_per_gate_ms` / `qpu_param_serialize_ms` | **ASSUMED** | `2.5 ms` setup, `0.015 ms/gate` (qubit-scaled), `0.05 ms` serialization |

---

## 4. How to Run & Add a Hybrid Program

```bash
# CLI (plan + execute)
python hybrid_pipeline.py programs/hybrid/vqe_toy.hybrid.cpp --execute
python hybrid_pipeline.py programs/hybrid/qaoa_maxcut.hybrid.cpp --execute
python hybrid_pipeline.py programs/hybrid/qml_pipeline.hybrid.cpp --execute

# Dashboard (port 5003 in this copy) & API (port 5002 in this copy)
python dashboard.py          # open http://127.0.0.1:5003 -> Hybrid tab
MODEL_PATH=model/workload_partitioning_best_model.joblib python app.py

# Tests
python test_hybrid.py
```

To add a new program, create `programs/hybrid/<name>.hybrid.cpp` with `// @region ...` / `// @endregion` blocks (see [hybrid_format.md](hybrid_format.md)).

---

## 5. Limitations

- **Explicit regions only:** No automatic AST/IR region discovery; boundaries and `inputs`/`outputs` must be annotated manually.
- **Simulator, not real QPU hardware:** Quantum segments run on Qiskit Aer (`<= 20` qubits), so QPU timings reflect classical simulation rather than cloud QPU queue/pulse latency.
- **Assumed cost constants:** Analytic compute and PCIe/QPU transfer constants are assumed unless a segment interpolates from `measured_results.csv`.
- **Recommendations, not proven optima:** Neither the Random Forest prior nor the static cost model guarantees optimal runtime on unseen hardware.
