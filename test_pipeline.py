"""Pipeline tests. Run: python test_pipeline.py   (needs LLVM/MLIR 18 on PATH or LLVM_BIN, and the model file)"""
import os, subprocess, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from frontend import cpp_to_mlir, mlir_to_llvm_ir
from features import extract_features
from qasm_features import extract_qasm_features
from compile_and_recommend import run_pipeline

# 1. Feature definitions reproduce the two matmul rows visible in the training notebook (dataset head):
#    n=64 -> ops 524288, loops 3, branches 0, mem 0.09375 ; n=128 -> ops 4194304, mem 0.375
for n, ops, mem in ((64, 524288, 0.09375), (128, 4194304, 0.375)):
    f = extract_features(cpp_to_mlir("programs/matmul.cpp", {"N": n})[0])["features"]
    assert (f["input_size"], f["operation_count"], f["loop_count"], f["branch_count"]) == (n, ops, 3, 0), f
    assert abs(f["memory_usage_mb"] - mem) < 1e-9, f
print("ok  matmul features == dataset rows (n=64, n=128)")

# 2. MLIR is real: round-trips back to LLVM IR
mlir, _ = cpp_to_mlir("programs/stencil.cpp")
assert "llvm.func @kernel" in mlir and "define void @kernel" in mlir_to_llvm_ir(mlir)
print("ok  MLIR round-trip")

# 3. Static-analysis confidence flags
assert extract_features(cpp_to_mlir("programs/matmul.cpp")[0])["confidence"] == "high"
assert extract_features(cpp_to_mlir("programs/bfs.cpp")[0])["confidence"] == "low"
print("ok  data-dependent loops flagged low confidence")

# 4. QASM gate counts equal Qiskit's own count
from qiskit import QuantumCircuit
for n in ("ghz_5", "qft_8", "layered_10x20"):
    t = open(f"programs/{n}.qasm").read()
    assert extract_qasm_features(t)["features"]["operation_count"] == QuantumCircuit.from_qasm_str(t).size()
print("ok  qasm gate counts == qiskit")

# 5. end to end + error handling
r = run_pipeline("programs/matmul.cpp", {"N": 64}, outdir="out/test")
assert r["prediction"]["predicted_target"] in ("CPU", "GPU", "Quantum") and r["backend"]["status"] in ("REAL", "TEMPLATE")
for bad in ("programs/nope.cpp", "README.md"):
    try:
        run_pipeline(bad, {}, outdir="out/test"); raise SystemExit("expected failure for " + bad)
    except (ValueError, RuntimeError, FileNotFoundError, OSError):
        pass
rc = subprocess.run([sys.executable, "compile_and_recommend.py", "programs/nope.cpp"], capture_output=True, text=True)
assert rc.returncode == 2 and "ERROR" in rc.stderr
print("ok  end-to-end + error handling\nAll pipeline tests passed.")
