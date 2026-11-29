"""Generate sample OpenQASM 2 circuits with Qiskit."""
import numpy as np
from qiskit import QuantumCircuit, qasm2
from qiskit.circuit.library import QFTGate
def ghz(n):
    c = QuantumCircuit(n); c.h(0)
    for i in range(n-1): c.cx(i, i+1)
    return c
def qft(n):
    c = QuantumCircuit(n)
    for j in range(n):
        c.h(j)
        for k in range(j+1, n): c.cp(np.pi/2**(k-j), k, j)
    return c
def layered(n, depth, seed=1):
    rng = np.random.default_rng(seed); c = QuantumCircuit(n)
    for _ in range(depth):
        for q in range(n): c.ry(float(rng.uniform(0, np.pi)), q)
        for q in range(0, n-1, 2): c.cx(q, q+1)
    return c
for name, c in [("ghz_5", ghz(5)), ("qft_8", qft(8)), ("layered_10x20", layered(10, 20))]:
    open(f"programs/{name}.qasm", "w").write(qasm2.dumps(c)); print(name, c.num_qubits, c.size())
