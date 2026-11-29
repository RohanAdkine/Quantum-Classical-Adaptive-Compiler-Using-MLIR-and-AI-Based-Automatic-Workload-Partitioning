from qasm_features import extract_qasm_features

# (file, input_size, operation_count, loop_count, branch_count) from the dataset / earlier qiskit check
cases = [("programs/ghz_5.qasm", 5, 5, 5, 4),
         ("programs/qft_8.qasm", 8, 36, 15, 28),
         ("programs/layered_10x20.qasm", 10, 300, 40, 100)]
for path, n, ops, depth, two in cases:
    r = extract_qasm_features(open(path).read())
    f = r["features"]
    got = (f["input_size"], f["operation_count"], f["loop_count"], f["branch_count"])
    assert got == (n, ops, depth, two), (path, got, r["warnings"])
    assert not r["warnings"], r["warnings"]
    print("ok ", path, got)
assert abs(extract_qasm_features(open("programs/ghz_5.qasm").read())["features"]["memory_usage_mb"] - 0.00048828125) < 1e-12
print("All qasm feature tests passed.")
