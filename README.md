# Quantum-Classical-Adaptive-Compiler-Using-MLIR-and-AI-Based-Automatic-Workload-Partitioning

An **MLIR- and OpenQASM-based adaptive compiler prototype** that extracts static program features from C/C++ kernels and quantum circuits, predicts a **profiled-device execution target** (`CPU`, `GPU`, or `Quantum`) using a Random Forest classifier with **TreeSHAP** explanations, lowers and executes workloads on real backends (**LLVM**, **CuPy NVRTC CUDA**, and **Qiskit Aer**), and audits model recommendations against real cross-device benchmarks and batch scheduling simulations.

> **Important Framing:** Outputs are **profiled-device recommendations** from static features — **not proven optimal targets**. The training corpus profiles each workload on a single device (`execution_target`), not across every device at identical sizes (see [BENCHMARK_PROTOCOL.md](BENCHMARK_PROTOCOL.md)).

---

## System Architecture

```mermaid
flowchart LR
    subgraph Inputs["Source Inputs"]
        CPP["C / C++ Kernel<br/>(.cpp, .cc, .c)"]
        QASM["Quantum Circuit<br/>(.qasm OpenQASM 2/3)"]
    end

    subgraph Frontends["Frontends & Static Analysis"]
        MLIR["frontend.py<br/>clang++ -O0 → opt → mlir-translate<br/>(MLIR LLVM dialect)"]
        FEAT_C["features.py<br/>CFG loops, trip counts,<br/>dynamic ops, branches, memory"]
        FEAT_Q["qasm_features.py<br/>Qiskit parser + regex<br/>qubits, gates, depth, 2Q, statevector"]
    end

    subgraph ML["ML Prediction & Explainability"]
        RF["Random Forest Classifier<br/>(workload_partitioning_best_model.joblib)<br/>+ Extraction Reliability Gate"]
        SHAP["TreeSHAP Explanations<br/>& Class Probabilities"]
    end

    subgraph Backends["Target Backends (backends.py)"]
        CPU["CPU: Real LLVM<br/>mlir-translate → clang++ -O0 → run"]
        GPU["GPU: Real CUDA (RTX 3050 / GPU)<br/>CuPy NVRTC (matched + Clang-AST)<br/>or CUDA Skeleton Template"]
        QPU["Quantum: Real OpenQASM 3<br/>Qiskit AerSimulator (≤ 20 qubits)"]
    end

    CPP --> MLIR --> FEAT_C --> RF
    QASM --> FEAT_Q --> RF
    RF --> SHAP
    RF --> CPU
    RF --> GPU
    RF --> QPU
```

### End-to-End Pipeline Flow
1. **C/C++ Lowering (`frontend.py` & `features.py`)**:
   - Compiles C/C++ (`extern "C" void kernel()`) with `clang++ -O0 -Xclang -disable-O0-optnone -S -emit-llvm` (passing `-D` preprocessor defines), cleans SSA IR via `opt -passes=mem2reg,instcombine,simplifycfg`, and imports it into **MLIR's `llvm` dialect** via `mlir-translate --import-llvm`.
   - Extracts the 5 classifier features (`input_size`, `operation_count`, `loop_count`, `branch_count`, `memory_usage_mb`) using DFS natural-loop detection (`find_loops`), constant-bound trip counting (`_trip_count`), and filtering of loop-control / address arithmetic (`_control_ops`, `_address_ops`).
   - Data-dependent `while` or pointer-indexed loops (e.g., `bfs.cpp`, `insertion_sort.cpp`) fall back to `default_trip = input_size` and are flagged **`low` / `UNRELIABLE`**.
2. **OpenQASM Lowering (`qasm_features.py`)**:
   - Parses OpenQASM 2/3 circuits with Qiskit (`QuantumCircuit.from_qasm_str` / `qasm3.loads`) and maps:
     - `input_size` = declared qubits
     - `operation_count` = gate count (excluding `measure`, `barrier`, `reset`, `delay`)
     - `loop_count` = circuit depth
     - `branch_count` = two-qubit entangling gates (3+ qubit gates trigger **`medium` / `CAUTION`**)
     - `memory_usage_mb` = assumed full statevector footprint ($2^n \times 16\text{ bytes} / 2^{20}$)
3. **ML Classification & TreeSHAP (`model/workload_partitioning_best_model.joblib`)**:
   - **Model:** `Random Forest` (scikit-learn `1.6.1`), trained on `12,100` samples across `81` workloads (`workload` used strictly as the group-CV key, never as a feature).
   - **Group-Aware Metrics:** Group-CV Accuracy `0.9027 ± 0.0831`, Macro-F1 `0.9041`, Train-split held-out test accuracy `0.8313`.
   - **Explainability:** `shap.TreeExplainer` produces per-prediction feature contributions toward the recommended target.
4. **Multi-Target Backends (`backends.py`)**:
   - **CPU (`cpu_backend`, `REAL / LLVM`)**: Round-trips MLIR → LLVM IR (`mlir-translate --mlir-to-llvmir`), links with a `std::chrono` C++ timing driver via `clang++ -O0`, and executes locally.
   - **GPU (`gpu_backend`, `REAL / CUDA` or `TEMPLATE / CUDA`)**:
     - Executes recognized **dense `matmul`** and **1D 3-point `stencil`** kernels directly on NVIDIA GPU via **CuPy NVRTC (`cp.RawKernel`)** with CUDA-event kernel timing and end-to-end H2D+kernel+D2H timing.
     - Automatically lowers general **race-free data-parallel C++ `for`-loops** via **Clang 18 JSON AST** (`clang++ -E -P` + `-Xclang -ast-dump=json`, verifying constant bounds and disjoint writes in `_analyse_parallel_body`) and executes them via `cupy.RawModule` (verified on `gemv`, `saxpy`, `transpose`).
     - Safely falls back to an uncompiled `CUDA_SKELETON` (`status="TEMPLATE"`) for code with `while` loops or loop-carried dependencies (`bfs.cpp`, `insertion_sort.cpp`, `floyd_warshall.cpp`).
   - **Quantum (`qpu_backend`, `REAL / OpenQASM`)**: Exports OpenQASM 3 (`.qasm3`) and simulates up to `20` qubits on `qiskit_aer.AerSimulator` (`1,024` shots).
   - Cross-domain mismatches (`.cpp` predicted `Quantum` or `.qasm` predicted `CPU`/`GPU`) return `status="UNSUPPORTED"`.
5. **Interfaces & Analytics UI**:
   - **5-Tab Web Dashboard (`dashboard.py`, port `5001`)**: Offline-first Flask UI (no external CDNs, dark/light theme) featuring **Analyse** (drag-and-drop upload, SHAP chart, tabbed code/IR viewer), **Experiments** (`results_pipeline.csv`), **Benchmark (T4)** (`measured_env.json` + `measured_results.csv`), **Scheduling** (`scheduling_results_full.json` vs `scheduling_results_filtered.json`), and **About / Limitations**.
   - **REST API (`app.py`, port `5000`)**: `GET /health`, `GET /model-info`, `POST /predict` (single & batch).
   - **CLI (`compile_and_recommend.py`)**: Single-file end-to-end execution with `-D`, `--api`, `--force-target`, and `--no-exec`.

---

## Project Structure

| File / Folder | Purpose |
|---|---|
| `frontend.py` | C/C++ → LLVM IR → MLIR (LLVM dialect) compilation & round-trip helpers |
| `features.py` | MLIR LLVM-dialect parser, CFG loop/trip-count solver, 5 static features + confidence |
| `qasm_features.py` | OpenQASM 2/3 Qiskit + regex feature extractor |
| `compile_and_recommend.py` | Unified pipeline orchestrator and CLI |
| `backends.py` | CPU (`LLVM`), GPU (`CuPy NVRTC` + Clang-AST auto-CUDA / `CUDA_SKELETON`), and QPU (`Qiskit Aer`) backends |
| `app.py` | Flask REST prediction microservice (`:5000`) |
| `dashboard.py`, `templates/`, `static/` | 5-tab Analytics Web Dashboard (`:5001`) with TreeSHAP & benchmark/scheduling views |
| `model/workload_partitioning_best_model.joblib` | Trained Random Forest model artifact |
| `programs/` | Sample C++ (`matmul.cpp`, `stencil.cpp`, `bfs.cpp`, `insertion_sort.cpp`) & OpenQASM (`ghz_5.qasm`, `qft_8.qasm`, `layered_10x20.qasm`) inputs |
| `run_experiments.py` | Runs the 15-case sample suite and writes `results_pipeline.csv` |
| `step9_benchmark.py` & `compare_with_model.py` | Real CPU vs GPU benchmark harness (8 kernels, 68 points) and model agreement evaluator |
| `scheduling_sim.py` | Batch scheduling simulator (`FIFO`, `RR`, `SJF`, `LPT`) producing `scheduling_results_*.json` |
| `test_pipeline.py`, `test_dashboard.py`, `test_api.py` | Automated verification suites |
| `BENCHMARK_PROTOCOL.md` | Protocol for full multi-device relabelling |
| `Quantum_Classical_Adaptive_Compiler_Presentation.pptx` | 20-slide project presentation with live screenshots and executed outputs |

---

## Key Empirical Findings (Included in Dashboard & PPT)

- **Measured CPU vs GPU Benchmark (`measured_results.csv`, Tesla T4 + 2 vCPUs):**
  - **End-to-End (`label_e2e`, 62 decided, 6 TIE excluded):** `43.5%` model agreement vs `64.5%` always-CPU majority baseline (host↔device PCIe transfers dominate memory-bound kernels).
  - **Kernel-Only (`label_kernel`, 64 decided, 4 TIE excluded):** `68.8%` model agreement vs `60.9%` always-GPU majority baseline.
- **Batch Scheduling Simulation (`scheduling_sim.py`, 300 batches × 50 jobs, assumed 8 CPU / 2 GPU / 1 QPU slots):**
  - Filtering out 28 `tpacf_parboil` outlier rows (`execution_time_ms > 1e6`) drops mean makespan from `~116.3M ms` to `~23.2k ms`; no scheduling improvement over FIFO is claimed (`< 2%` difference, overlapping 95% CIs).

---

## How to Run

### 1. Prerequisites (Ubuntu / WSL2)
Install LLVM/Clang/MLIR 18 and Python venv tools:
```bash
sudo apt update
sudo apt install -y clang-18 llvm-18 mlir-18-tools libmlir-18-dev python3-venv
```

Create and activate the Python virtual environment, then install dependencies:
```bash
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```
*(Optional for real GPU execution via CuPy NVRTC on an NVIDIA GPU: install `cupy-cuda12x` matching your CUDA driver.)*

If LLVM 18 binaries are not on your default `PATH`, export:
```bash
export LLVM_BIN=/usr/lib/llvm-18/bin
```

---

### 2. Run the Interactive Web Dashboard (Port `5001`)
```bash
source venv/bin/activate
python dashboard.py
```
Open **http://127.0.0.1:5001** in your browser.
- **Analyse tab:** Drop a `.cpp`/`.c`/`.qasm` file (or click a sample pill such as `matmul.cpp (N=64)`, `stencil.cpp (N=1024 T=50)`, `bfs.cpp (N=64)`, `ghz_5.qasm`), optionally add preprocessor defines (`N=128`), and click **Analyse**.
- **Experiments / Benchmark (T4) / Scheduling / About tabs:** Explore recorded runs, T4 agreement grids, scheduling simulations, and architecture/limitations.

---

### 3. Run the CLI Pipeline
```bash
source venv/bin/activate

# CPU (LLVM) execution
python compile_and_recommend.py programs/matmul.cpp -D N=64

# GPU (CUDA via CuPy NVRTC if GPU+CuPy available, else template)
python compile_and_recommend.py programs/matmul.cpp -D N=128
python compile_and_recommend.py programs/stencil.cpp -D N=1024 -D T=50

# Quantum (OpenQASM 3 + Qiskit Aer simulator)
python compile_and_recommend.py programs/ghz_5.qasm

# Force CPU execution for data-dependent / non-parallel C++ kernels
python compile_and_recommend.py programs/bfs.cpp -D N=64 --force-target CPU
```

---

### 4. Run the Prediction REST API (Port `5000`)
```bash
source venv/bin/activate
MODEL_PATH=model/workload_partitioning_best_model.joblib python app.py
```
Example request:
```bash
curl -X POST http://127.0.0.1:5000/predict \
  -H "Content-Type: application/json" \
  -d '{"input_size": 1024, "operation_count": 50000, "loop_count": 4, "branch_count": 2, "memory_usage_mb": 64}'
```

---

### 5. Run Experiments, Benchmark Comparison & Scheduling
```bash
source venv/bin/activate
python run_experiments.py
python compare_with_model.py --csv measured_results.csv
python compare_with_model.py --csv measured_results.csv --label kernel
python scheduling_sim.py --data unified_cpu_gpu_quantum_dataset.xlsx
```

---

### 6. Run All Tests
```bash
source venv/bin/activate
python test_pipeline.py
python test_dashboard.py
MODEL_PATH=model/workload_partitioning_best_model.joblib python test_api.py
```

---

## Known Limitations
1. **Single-device dataset labels:** `execution_target` reflects where each benchmark was originally profiled rather than a cross-device timing winner.
2. **No single-file mixed C++/OpenQASM splitting:** Classical kernels are submitted as `.cpp`/`.c` and quantum circuits as `.qasm`.
3. **Data-dependent control flow:** Static LLVM-dialect CFG analysis cannot recover runtime trip counts for `while`/CSR loops (`bfs.cpp`, `insertion_sort.cpp`) and flags them `UNRELIABLE`.
4. **GPU lowering scope:** Matched kernels and race-free Clang-AST `for`-loops run on GPU via CuPy NVRTC; `while` loops and loop-carried dependencies remain uncompiled CUDA skeleton templates.
5. **Quantum simulation limit:** Aer simulates up to `20` qubits locally; larger circuits export OpenQASM 3 without simulation.

---

## Hybrid Multi-Region Partitioning (Extension)

This copy (`~/mlir-project-hybrid`, branch `hybrid-partitioning`) adds explicit multi-region hybrid partitioning across `CPU`, `GPU`, and `Quantum` (`hybrid_segmenter.py`, `hybrid_cost_model.py`, `hybrid_placement.py`, `hybrid_runner.py`, `hybrid_pipeline.py`), a **Hybrid** dashboard tab (`:5003`), and `POST /hybrid-plan` (`:5002`). See [HYBRID_README.md](HYBRID_README.md) and [hybrid_format.md](hybrid_format.md) for details.

---

## Contributors (PCCOE, Pune · A. Y. 2026–27)
- **Rohan Adkine** (`123B1B076`)
- **Chaitanya Bakare** (`123B1B087`)
- **Vaibhav Bargal** (`123B1B090`)
- **Adwait Deshpande** (`123B1B107`)
- **Guide:** Mr. Rahul Pitale
