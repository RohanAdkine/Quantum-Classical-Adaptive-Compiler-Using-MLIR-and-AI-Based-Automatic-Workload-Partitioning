"""Static features from an OpenQASM 2/3 circuit (the quantum-side 'frontend').

Definitions verified against the quantum rows of unified_cpu_gpu_quantum_dataset.xlsx
(ghz n=5 -> 5,5,5,4; qft n=8 -> 36,15,28; n=30 -> 16384 MB):

input_size       number of qubits
operation_count  number of gate statements (measure/barrier/reset/declarations excluded)
loop_count       circuit depth (measure/barrier/reset ignored)
branch_count     number of two-qubit gates
memory_usage_mb  full state vector, 2^n * 16 bytes (complex128) / 2^20
"""
import re

SKIP = ("OPENQASM", "include", "qreg", "creg", "qubit", "bit", "measure", "barrier", "reset", "gate ", "//")
_NON_GATE = ("measure", "barrier", "reset", "delay")


def _load_circuit(text):
    try:
        from qiskit import QuantumCircuit
    except Exception as e:
        return None, "qiskit not available: %s" % e
    errs = []
    try:
        return QuantumCircuit.from_qasm_str(text), None
    except Exception as e:
        errs.append("qasm2: %s" % str(e)[:80])
    try:
        from qiskit import qasm3
        return qasm3.loads(text), None
    except Exception as e:
        errs.append("qasm3: %s" % str(e)[:80])
    return None, "; ".join(errs)


def _circuit_stats(qc):
    depth = qc.depth(filter_function=lambda inst: inst.operation.name not in _NON_GATE)
    two = multi = 0
    for inst in qc.data:
        if inst.operation.name in _NON_GATE:
            continue
        n = len(inst.qubits)
        if n == 2:
            two += 1
        elif n > 2:
            multi += 1
    return depth, two, multi


def extract_qasm_features(text):
    text = re.sub(r"//.*", "", text)
    q = 0
    for m in re.finditer(r"qreg\s+\w+\[(\d+)\]|qubit\[(\d+)\]\s+\w+", text):
        q += int(m.group(1) or m.group(2))
    for m in re.finditer(r"^\s*qubit\s+\w+\s*;", text, re.M):
        q += 1
    ops = loops = branches = 0
    for stmt in re.split(r";", text):
        s = stmt.strip()
        if not s:
            continue
        loops += len(re.findall(r"\b(for|while)\b", s))
        branches += len(re.findall(r"\bif\s*\(", s))
        if s.startswith("gate "):
            continue
        s2 = re.sub(r"^(if\s*\([^)]*\)\s*)", "", s)
        if s2.startswith(SKIP) or s2.startswith("}") or not s2:
            continue
        if re.match(r"[A-Za-z_]\w*\s*(\(|\s)", s2):
            ops += 1

    warn = []
    confidence = "high" if q else "low"
    details = {"qubits": q}
    qc, err = _load_circuit(text)
    if qc is not None:
        depth, two, multi = _circuit_stats(qc)
        loops, branches = depth, two
        details.update({"depth": depth, "two_qubit_gates": two, "multi_qubit_gates": multi})
        if multi:
            warn.append("%d gate(s) act on 3+ qubits; dataset definition for those is unverified" % multi)
            confidence = "medium" if q else "low"
    else:
        warn.append("could not parse with qiskit (%s); loop_count/branch_count fall back to "
                    "for/if statement counts, which do NOT match the dataset definition" % err)
        confidence = "low"
    if q == 0:
        warn.append("no qubit declaration found")
    return {"features": {"input_size": q, "operation_count": ops, "loop_count": loops, "branch_count": branches,
                         "memory_usage_mb": (2 ** q) * 16 / 1048576.0},
            "confidence": confidence, "warnings": warn, "details": details}
