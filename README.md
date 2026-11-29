# Quantum-Classical-Adaptive-Compiler-Using-MLIR-and-AI-Based-Automatic-Workload-Partitioning

An **MLIR- and OpenQASM-based adaptive compiler prototype** featuring both **single-program target recommendation** and **explicit multi-region hybrid partitioning** across **CPU (LLVM)**, **GPU (CuPy NVRTC / Clang-AST CUDA)**, and **Quantum (Qiskit Aer simulator)**.

> **Important Framing:** All AI classifications and cost-model placements are **profiled-device recommendations** from static features and explicit cost assumptions — **not proven optimal targets**. The training dataset (`unified_cpu_gpu_quantum_dataset.xlsx`, 12,100 samples / 81 workloads) records where each benchmark was originally profiled rather than timing every workload across every device (see [BENCHMARK_PROTOCOL.md](BENCHMARK_PROTOCOL.md)).

---

## What's New on `hybrid-partitioning`

- **Multi-Region Hybrid Partitioning** ([HYBRID_README.md](HYBRID_README.md) · [hybrid_format.md](hybrid_format.md)):
  - Explicit `// @region ... // @endregion` and `// @loop` parser (`hybrid_segmenter.py`) building a dependency DAG from `inputs`/`outputs`.
  - Cost model (`hybrid_cost_model.py`) combining the Random Forest prior (`predict_prior`), interpolated `measured_results.csv` timings, analytic device models, and inter-device transfer costs (`ASSUMED` constants clearly labelled).
  - Exhaustive (`<= 10` segments) / greedy placement optimizer (`hybrid_placement.py`) comparing **Hybrid** vs **All-CPU Baseline** and flagging disagreements with the Random Forest prior.
  - Topological execution runner (`hybrid_runner.py`) with real in-memory NumPy + QASM `// @bind` parameter flow and automatic CPU fallback when GPU skeletons are emitted.
  - Orchestrator & CLI (`hybrid_pipeline.py`) + 3 working examples in `programs/hybrid/`.
- **6-Tab Analytics Dashboard (`dashboard.py`, port `5003`) & REST API (`app.py`, port `5002`)**:
  - Added the **Hybrid** tab (`GET/POST /hybrid`) with an inline SVG task dependency graph, segment timeline table, Hybrid vs All-CPU totals, and assumed-constant disclosures.
  - Added `POST /hybrid-plan` (plan-only JSON endpoint) to `app.py`.
  - Configurable ports via `PORT_DASH` (default `5003`) and `PORT_API` (default `5002`) so this branch runs side-by-side with the baseline version.

---

## System Architecture

```mermaid
flowchart LR
    subgraph Inputs["Source Inputs"]
        SINGLE["Single File<br/>.cpp / .c / .qasm"]
        HYB["Hybrid File<br/>.hybrid.cpp (@region / @loop)"]
    end

    subgraph Analysis["Segmentation, Frontends & Features"]
        SEG["hybrid_segmenter.py<br/>Region Parser + Dependency DAG"]
        MLIR["frontend.py + features.py<br/>clang++ -O0 → opt → mlir-translate<br/>(5 static MLIR features + confidence)"]
        QASM["qasm_features.py<br/>Qiskit OpenQASM 2/3<br/>(qubits, gates, depth, 2Q, statevector)"]
    end

    subgraph Planning["ML Prior & Hybrid Placement"]
        RF["Random Forest (12,100 samples)<br/>+ TreeSHAP Explanations"]
        COST["hybrid_cost_model.py<br/>Measured Interpolation / Analytic + Transfer"]
        OPT["hybrid_placement.py<br/>Exhaustive / Greedy vs All-CPU"]
    end

    subgraph Backends["Real Execution Backends (backends.py + hybrid_runner.py)"]
        CPU["CPU: Real LLVM<br/>mlir-translate → clang++ -O0 → run"]
        GPU["GPU: Real CUDA (RTX 3050)<br/>CuPy NVRTC (matmul, stencil, Clang-AST)<br/>or CPU fallback on skeleton"]
        QPU["Quantum: Real OpenQASM 3<br/>Qiskit AerSimulator (≤ 20 qubits)"]
    end

    SINGLE --> MLIR
    SINGLE --> QASM
    HYB --> SEG --> MLIR
    SEG --> QASM
    MLIR --> RF
    QASM --> RF
    RF --> COST --> OPT
    OPT --> CPU
    OPT --> GPU
    OPT --> QPU
```

---

## Module Overview

| File / Folder | Role |
|---|---|
| `frontend.py`, `features.py`, `qasm_features.py` | C/C++ → LLVM-dialect MLIR & OpenQASM 2/3 static feature extractors + `high`/`medium`/`low` extraction confidence |
| `backends.py` | Real LLVM CPU execution, CuPy NVRTC + Clang-AST GPU execution (with `CUDA_SKELETON` fallback), and Qiskit Aer QPU simulation |
| `compile_and_recommend.py` | Single-file CLI & `run_pipeline()` orchestrator |
| `hybrid_format.md` | Grammar specification for `@region`, `@endregion`, `@loop`, `inputs`/`outputs`, `device_hint`, and `// @bind` |
| `hybrid_segmenter.py` | Line-numbered hybrid parser, DAG builder + cycle detector, and per-segment feature extraction |
| `hybrid_cost_model.py` | `ASSUMED` vs `MEASURED` cost constants, `measured_results.csv` interpolation, Random Forest prior, and transfer latency model |
| `hybrid_placement.py` | Exhaustive/greedy placement optimizer, all-CPU baseline evaluator, and RF disagreement reporter |
| `hybrid_runner.py` | Topological execution across `cpu_backend`, `gpu_backend` (with CPU fallback), and `qpu_backend`, passing live NumPy/QASM parameters |
| `hybrid_pipeline.py` | `run_hybrid()`, `run_hybrid_source()`, and CLI (`--execute`, `--force-device`, `--no-gpu`, `--json`) |
| `app.py` | Flask REST API (`:5002`): `/health`, `/model-info`, `/predict`, and `/hybrid-plan` |
| `dashboard.py`, `templates/`, `static/` | 6-tab offline-first Analytics Dashboard (`:5003`): **Analyse**, **Experiments**, **Benchmark (T4)**, **Scheduling**, **Hybrid**, **About / Limitations** |
| `programs/hybrid/` | Hybrid examples (`vqe_toy.hybrid.cpp`, `qaoa_maxcut.hybrid.cpp`, `qml_pipeline.hybrid.cpp`) + `circuits/*.qasm` |
| `step9_benchmark.py`, `compare_with_model.py`, `scheduling_sim.py` | Empirical T4 CPU vs GPU benchmark (8 kernels, 68 points) and batch scheduling simulation (`FIFO`, `RR`, `SJF`, `LPT`) |
| `test_hybrid.py`, `test_pipeline.py`, `test_dashboard.py`, `test_api.py` | Full automated verification suites |

---

## Empirical & Hybrid Results

### Hybrid Multi-Region Examples (`--execute`)
| Program | Placement (Segments) | Est. Hybrid vs All-CPU | Measured Hybrid | Measured All-CPU | Measured Speedup |
|---|---|---|---|---|---|
| `programs/hybrid/vqe_toy.hybrid.cpp` (`@loop count=10`) | `prep` (`CPU`), `circuit` (`Quantum`), `optimize` (`CPU`) | `28.052 ms` vs `28.052 ms` | `2249.553 ms` | `1954.463 ms` | `0.87x` *(same placement; Aer variance)* |
| `programs/hybrid/qaoa_maxcut.hybrid.cpp` | `graph_prep` (`CPU`), `qaoa_circuit` (`Quantum`), `cut_eval` (`CPU`) | `2.895 ms` vs `2.895 ms` | `295.129 ms` | `205.465 ms` | `0.70x` *(same placement; Aer variance)* |
| `programs/hybrid/qml_pipeline.hybrid.cpp` (`512×512`) | `dense_transform` (`GPU` RTX 3050), `quantum_map` (`Quantum`), `classical_head` (`CPU`) | `4.050 ms` vs `20.941 ms` | `433.705 ms` | `1856.217 ms` | **`4.28x`** *(real GPU speedup vs CPU `-O0`)* |

### Model & Benchmark Summary
- **Deployed Random Forest (`model/workload_partitioning_best_model.joblib`):** `90.27% ± 8.31%` 5-fold group-CV accuracy (`0.9041` macro-F1) on single-device dataset labels (`12,100` samples, `81` workloads).
- **Measured CPU vs GPU Benchmark (`measured_results.csv`, Tesla T4 + 2 vCPUs):** `43.5%` End-to-End agreement (vs `64.5%` always-CPU majority baseline) and `68.8%` Kernel-Only agreement (vs `60.9%` always-GPU baseline).
- **Batch Scheduling (`scheduling_sim.py`):** Filtering 28 `tpacf_parboil` outliers (`> 1e6 ms`) reduces mean makespan from `~116.3M ms` to `~23.2k ms`; no scheduling improvement over FIFO is claimed (`< 2%` across policies).

---

## How to Run

### 1. Setup (Ubuntu / WSL2)
```bash
sudo apt update
sudo apt install -y clang-18 llvm-18 mlir-18-tools libmlir-18-dev python3-venv

python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
# Optional for real GPU execution on NVIDIA GPUs:
# pip install cupy-cuda12x
```
If LLVM 18 is not on `PATH`:
```bash
export LLVM_BIN=/usr/lib/llvm-18/bin
```

### 2. Run the 6-Tab Web Dashboard (Port `5003`)
```bash
source venv/bin/activate
python dashboard.py
```
Open **http://127.0.0.1:5003** (override port with `PORT_DASH=5005 python dashboard.py`).
- Use the **Hybrid** tab (`http://127.0.0.1:5003/#hybrid`) to pick `programs/hybrid/*` examples or upload a `.hybrid.cpp` file and click **Plan** or **Plan + Execute**.
- Use the **Analyse** tab for single `.cpp`/`.c`/`.qasm` files.

### 3. Run the Hybrid CLI
```bash
source venv/bin/activate

# Plan + execute hybrid examples
python hybrid_pipeline.py programs/hybrid/vqe_toy.hybrid.cpp --execute
python hybrid_pipeline.py programs/hybrid/qaoa_maxcut.hybrid.cpp --execute
python hybrid_pipeline.py programs/hybrid/qml_pipeline.hybrid.cpp --execute --json hybrid_result.json

# Plan-only or override device / disable GPU
python hybrid_pipeline.py programs/hybrid/qml_pipeline.hybrid.cpp --no-gpu
python hybrid_pipeline.py programs/hybrid/vqe_toy.hybrid.cpp --force-device prep=gpu
```

### 4. Run the Single-Program CLI
```bash
source venv/bin/activate
python compile_and_recommend.py programs/matmul.cpp -D N=64
python compile_and_recommend.py programs/matmul.cpp -D N=128
python compile_and_recommend.py programs/ghz_5.qasm
python compile_and_recommend.py programs/bfs.cpp -D N=64 --force-target CPU
```

### 5. Run the REST API (Port `5002`)
```bash
source venv/bin/activate
MODEL_PATH=model/workload_partitioning_best_model.joblib python app.py
```
Endpoints: `GET /health`, `GET /model-info`, `POST /predict`, and `POST /hybrid-plan` (`{"source": "..."}`). Override port with `PORT_API`.

### 6. Run All Tests
```bash
source venv/bin/activate
python test_hybrid.py
python test_pipeline.py
python test_dashboard.py
MODEL_PATH=model/workload_partitioning_best_model.joblib python test_api.py
```

---

## Known Limitations
1. **Explicit hybrid annotations required:** Regions (`// @region ... // @endregion`) and data flow (`inputs`/`outputs`) are declared explicitly; arbitrary unannotated mixed C++/QASM files are not auto-split.
2. **Assumed cost constants & simulator QPU:** Analytic compute throughputs, PCIe bandwidth/latency, and QPU overhead are explicitly tagged `ASSUMED` in `hybrid_cost_model.py`, and quantum circuits run on the Qiskit Aer simulator (`<= 20` qubits) rather than physical QPU hardware.
3. **Single-device dataset priors:** The Random Forest model predicts profiled-device recommendations rather than proven cross-device optimal targets.
4. **Data-dependent & loop-carried C++ limits:** Runtime-bound `while`/CSR loops (`bfs.cpp`, `insertion_sort.cpp`) are flagged `UNRELIABLE` statically and fall back from GPU to CPU during execution.

---

## Contributors (PCCOE, Pune · A. Y. 2026–27)
- **Rohan Adkine** (`123B1B076`)
- **Chaitanya Bakare** (`123B1B087`)
- **Vaibhav Bargal** (`123B1B090`)
- **Adwait Deshpande** (`123B1B107`)
- **Guide:** Mr. Rahul Pitale
