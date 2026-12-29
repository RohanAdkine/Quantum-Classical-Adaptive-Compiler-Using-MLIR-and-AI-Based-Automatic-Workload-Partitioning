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


def qasm3_to_qasm2_fallback(text):
    """Translate common OpenQASM 3 statements to OpenQASM 2 when qiskit_qasm3_import is absent."""
    out = []
    has_header = False
    has_inc = False
    for raw_line in text.splitlines():
        line = re.sub(r"//.*", "", raw_line).strip()
        if not line:
            continue
        if re.match(r"OPENQASM\s+3(?:\.0)?\s*;", line):
            out.append("OPENQASM 2.0;")
            has_header = True
            continue
        if re.match(r'include\s+"stdgates\.inc"\s*;', line):
            out.append('include "qelib1.inc";')
            has_inc = True
            continue
        if re.match(r'include\s+"qelib1\.inc"\s*;', line):
            has_inc = True
        line = re.sub(r"^qubit\s*\[(\d+)\]\s+(\w+)\s*;$", r"qreg \2[\1];", line)
        line = re.sub(r"^qubit\s+(\w+)\s*;$", r"qreg \1[1];", line)
        line = re.sub(r"^bit\s*\[(\d+)\]\s+(\w+)\s*;$", r"creg \2[\1];", line)
        line = re.sub(r"^bit\s+(\w+)\s*;$", r"creg \1[1];", line)
        line = re.sub(r"^(\w+(?:\[\d+\])?)\s*=\s*measure\s+(\w+(?:\[\d+\])?)\s*;$", r"measure \2 -> \1;", line)
        line = re.sub(r"^p\s*\(", "u1(", line)
        line = re.sub(r"^cp\s*\(", "cu1(", line)
        out.append(line)
    if not has_inc:
        insert_at = 1 if (out and out[0].startswith("OPENQASM")) else 0
        out.insert(insert_at, 'include "qelib1.inc";')
    if not has_header and (not out or not out[0].startswith("OPENQASM")):
        out.insert(0, "OPENQASM 2.0;")
    return "\n".join(out) + "\n"


def _load_circuit(text):
    try:
        from qiskit import QuantumCircuit
    except Exception as e:
        return None, "qiskit not available: %s" % e
    errs = []
    if "OPENQASM 3" not in text and not re.search(r"^\s*(qubit|bit)\b", text, re.M):
        try:
            return QuantumCircuit.from_qasm_str(text), None
        except Exception as e:
            errs.append("qasm2: %s" % str(e)[:80])
    try:
        from qiskit import qasm3
        return qasm3.loads(text), None
    except Exception as e:
        errs.append("qasm3: %s" % str(e)[:80])
    try:
        return QuantumCircuit.from_qasm_str(qasm3_to_qasm2_fallback(text)), None
    except Exception as e:
        errs.append("qasm3-fallback: %s" % str(e)[:80])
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
