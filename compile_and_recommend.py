#!/usr/bin/env python3
"""source file -> MLIR/QASM features -> ML recommendation (Flask API or local model) -> backend output.

  python compile_and_recommend.py programs/matmul.cpp -D N=128
  python compile_and_recommend.py programs/qft_8.qasm --api http://127.0.0.1:5000
"""
import argparse
import json
import os
import sys

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from backends import BACKEND_NAME, cpu_backend, gpu_backend, qpu_backend, unsupported
from features import extract_features
from frontend import cpp_to_mlir
from qasm_features import extract_qasm_features

_V2_MODEL = os.path.join(os.path.dirname(os.path.abspath(__file__)), "model", "workload_partitioning_v2_model.joblib")
_V1_MODEL = os.path.join(os.path.dirname(os.path.abspath(__file__)), "model", "workload_partitioning_best_model.joblib")
MODEL = os.environ.get("MODEL_PATH", _V2_MODEL if os.path.isfile(_V2_MODEL) else _V1_MODEL)


def build_model_features(features, warnings=None, is_qasm=False):
    """Build the 8-feature input vector (including domain, host I/O, and arithmetic intensity)."""
    ops = float(features.get("operation_count", 0) or 0.0)
    mem_mb = float(features.get("memory_usage_mb", 0) or 0.0)
    has_io = 1.0 if any("function calls" in str(w) for w in (warnings or [])) else 0.0
    out = dict(features)
    out.setdefault("is_qasm", 1.0 if is_qasm else 0.0)
    out.setdefault("has_external_io", has_io)
    out.setdefault("ops_per_byte", ops / max(mem_mb * 1048576.0, 1.0))
    return out


def predict(features, api=None, warnings=None, is_qasm=False):
    model_feats = build_model_features(features, warnings=warnings, is_qasm=is_qasm)
    if api:
        import requests
        r = requests.post(api.rstrip("/") + "/predict", json=model_feats, timeout=15)
        if r.status_code != 200:
            raise RuntimeError(f"API error {r.status_code}: {r.text}")
        return r.json()
    import joblib
    art = joblib.load(MODEL)
    p = art["model"].predict_proba(pd.DataFrame([model_feats])[art["feature_names"]])[0]
    k = int(p.argmax())
    t = art["class_names"][k]
    return {"predicted_target": t, "backend": BACKEND_NAME[t], "confidence": round(float(p[k]), 4),
            "probabilities": {c: round(float(x), 4) for c, x in zip(art["class_names"], p)},
            "recommendation": f"Execute using {t} backend ({BACKEND_NAME[t]})", "model": art["model_name"]}


def run_pipeline(path, defines=None, api=None, outdir="out", force_target=None, execute=True, run_binary=True):
    defines = defines or {}
    ext = os.path.splitext(path)[1].lower()
    report = {"input": path, "defines": defines}
    if ext in (".cpp", ".cc", ".cxx", ".c"):
        mlir, _ = cpp_to_mlir(path, defines)
        ex = extract_features(mlir)
        qasm = None
    elif ext in (".qasm", ".qasm3"):
        mlir = ""
        qasm = open(path).read()
        ex = extract_qasm_features(qasm)
    else:
        raise ValueError(f"unsupported input type '{ext}' (use .cpp/.c or .qasm/.qasm3)")
    model_feats = build_model_features(ex["features"], warnings=ex["warnings"], is_qasm=(qasm is not None))
    report.update(features=ex["features"], model_features=model_feats,
                  extraction_confidence=ex["confidence"], warnings=ex["warnings"])
    pred = predict(ex["features"], api, warnings=ex["warnings"], is_qasm=(qasm is not None))
    if qasm is None and not force_target and pred["predicted_target"] == "Quantum":
        probs = pred.get("probabilities", {})
        ops = ex["features"].get("operation_count", 0)
        has_calls = any("function calls" in w for w in ex["warnings"])
        if ops == 0 or (ops < 100 and has_calls):
            classical = "CPU"
        else:
            classical = "CPU" if probs.get("CPU", 0.0) >= probs.get("GPU", 0.0) else "GPU"
        raw_q = probs.get("Quantum", pred.get("confidence", 0.0))
        report["warnings"].append(
            f"raw model favoured Quantum ({raw_q:.0%}) due to small static counts, but C++ cannot lower to OpenQASM; "
            f"constrained to classical target {classical}"
        )
        pred["predicted_target"] = classical
        pred["backend"] = BACKEND_NAME[classical]
        pred["confidence"] = round(float(probs.get(classical, pred["confidence"])), 4)
        pred["recommendation"] = f"Execute using {classical} backend ({BACKEND_NAME[classical]})"
    report["prediction"] = pred
    if ex["confidence"] == "low":
        report["reliability"] = ("UNRELIABLE: data-dependent control flow; extracted loop/branch/op counts do not "
                                 "match the dataset's feature definitions, so treat this target as unverified")
    elif ex["confidence"] == "medium":
        report["reliability"] = "CAUTION: some features use definitions not verified against the dataset"
    elif ex["features"].get("operation_count", 0) == 0 and any("function calls" in w for w in report["warnings"]):
        report["reliability"] = "CAUTION: external/uninlined calls are not counted in operation_count; treat features as incomplete"
    else:
        report["reliability"] = "OK"
    target = force_target or pred["predicted_target"]
    report["backend_target"] = target
    stem = os.path.splitext(os.path.basename(path))[0] + "".join(f"_{k}{v}" for k, v in defines.items())
    od = os.path.join(outdir, stem)
    if not execute:
        report["backend"] = {"status": "SKIPPED"}
    elif qasm is None and target == "CPU":
        report["backend"] = cpu_backend(path, defines, od, run=run_binary)
    elif qasm is None and target == "GPU":
        report["backend"] = gpu_backend(path, defines, od, ex["features"])
        if (
            report["backend"].get("status") == "TEMPLATE"
            and run_binary
            and "llvm.func @main(" in mlir
            and "llvm.func @kernel(" not in mlir
        ):
            cpu_res = cpu_backend(path, defines, od, run=True)
            if cpu_res.get("stdout") is not None:
                report["backend"]["stdout"] = cpu_res["stdout"]
                report["backend"]["notes"] += (
                    f" | standalone main() also ran locally on CPU LLVM ({cpu_res.get('runtime_ms')} ms) for stdout"
                )
    elif qasm is None and target == "Quantum":
        report["backend"] = unsupported("recommended target is QPU but there is no lowering from C++ to OpenQASM; "
                                        "supply the algorithm as a circuit (.qasm)")
    elif qasm is not None and target == "Quantum":
        report["backend"] = qpu_backend(qasm, od, stem)
    else:
        report["backend"] = unsupported(f"model recommends {target} for a quantum circuit input; "
                                        f"circuits can only be lowered to OpenQASM")
    return report


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("source")
    ap.add_argument("-D", action="append", default=[], metavar="NAME=VALUE")
    ap.add_argument("--api", help="Flask API base URL; omit to load the model file directly")
    ap.add_argument("--outdir", default="out")
    ap.add_argument("--force-target", choices=["CPU", "GPU", "Quantum"])
    ap.add_argument("--no-exec", action="store_true", help="features + prediction only")
    a = ap.parse_args()
    d = dict(x.split("=", 1) for x in a.D)
    try:
        rep = run_pipeline(a.source, d, a.api, a.outdir, a.force_target, not a.no_exec)
    except Exception as e:
        print(f"ERROR: {e}", file=sys.stderr)
        sys.exit(2)
    if rep.get("reliability", "OK") != "OK":
        print(f"WARNING: {rep['reliability']}", file=sys.stderr)
    print(json.dumps(rep, indent=2, default=str))


if __name__ == "__main__":
    main()
