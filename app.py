"""Flask prediction service for the workload-partitioning model.

Run:   python app.py            (dev server on http://127.0.0.1:5000)
Model: workload_partitioning_best_model.joblib (override with MODEL_PATH env var)

POST /predict  -> recommended execution target for one feature vector (or a list of them)
GET  /health   -> liveness + model loaded
GET  /model-info -> model name, features, metrics
"""
import os

import joblib
import pandas as pd
from flask import Flask, jsonify, request

_DEFAULT_V2 = os.path.join(os.path.dirname(os.path.abspath(__file__)), "model", "workload_partitioning_v2_model.joblib")
_DEFAULT_V1 = os.path.join(os.path.dirname(os.path.abspath(__file__)), "model", "workload_partitioning_best_model.joblib")
MODEL_PATH = os.environ.get("MODEL_PATH", _DEFAULT_V2 if os.path.isfile(_DEFAULT_V2) else _DEFAULT_V1)

# Dataset label -> (compiler backend, human-readable recommendation)
BACKENDS = {
    "CPU": ("LLVM", "Execute using CPU backend (LLVM)"),
    "GPU": ("CUDA", "Execute using GPU backend (CUDA)"),
    "Quantum": ("OpenQASM", "Execute using QPU backend (OpenQASM)"),
}

artifact = joblib.load(MODEL_PATH)
model = artifact["model"]
CLASS_NAMES = list(artifact["class_names"])
FEATURES = list(artifact["feature_names"])
CORE_FEATURES = ["input_size", "operation_count", "loop_count", "branch_count", "memory_usage_mb"]
assert "workload" not in FEATURES, "model artifact must not use the workload group key as a feature"

app = Flask(__name__)


def _validate(item, idx=None):
    """Return (feature_row_dict, None) or (None, error_message)."""
    where = f"instances[{idx}]: " if idx is not None else ""
    if not isinstance(item, dict):
        return None, f"{where}each input must be a JSON object"
    required = [f for f in CORE_FEATURES if f in FEATURES]
    missing = [f for f in required if f not in item]
    if missing:
        return None, f"{where}missing feature(s): {missing}"
    row = {}
    for f in FEATURES:
        if f not in item:
            if f == "is_qasm":
                row[f] = 0.0
                continue
            if f == "has_external_io":
                row[f] = 0.0
                continue
            if f == "ops_per_byte":
                ops = float(item.get("operation_count", 0.0))
                mem_b = max(float(item.get("memory_usage_mb", 0.0)) * 1048576.0, 1.0)
                row[f] = ops / mem_b
                continue
            return None, f"{where}missing feature(s): {[f]}"
        v = item[f]
        if isinstance(v, bool) or not isinstance(v, (int, float)):
            return None, f"{where}'{f}' must be a number"
        if v != v or v in (float("inf"), float("-inf")):
            return None, f"{where}'{f}' must be finite"
        if v < 0:
            return None, f"{where}'{f}' must be >= 0"
        row[f] = float(v)
    return row, None


def _predict(rows):
    df = pd.DataFrame(rows)[FEATURES]
    proba = model.predict_proba(df)
    out = []
    for p in proba:
        k = int(p.argmax())
        target = CLASS_NAMES[k]
        backend, rec = BACKENDS.get(target, (None, f"Execute using {target} backend"))
        out.append({
            "predicted_target": target,
            "recommendation": rec,
            "backend": backend,
            "confidence": round(float(p[k]), 4),
            "probabilities": {c: round(float(x), 4) for c, x in zip(CLASS_NAMES, p)},
        })
    return out


@app.get("/health")
def health():
    return jsonify(status="ok", model=artifact["model_name"])


@app.get("/model-info")
def model_info():
    return jsonify(
        model_name=artifact["model_name"],
        features=FEATURES,
        classes=CLASS_NAMES,
        metrics=artifact.get("metrics", {}),
        trained_on=artifact.get("trained_on"),
        note=artifact.get("note"),
    )


@app.post("/predict")
def predict():
    payload = request.get_json(silent=True)
    if payload is None:
        return jsonify(error="request body must be valid JSON"), 400

    if isinstance(payload, dict) and "instances" in payload:      # batch form
        items = payload["instances"]
        if not isinstance(items, list) or not items:
            return jsonify(error="'instances' must be a non-empty list"), 400
        rows = []
        for i, it in enumerate(items):
            row, err = _validate(it, i)
            if err:
                return jsonify(error=err), 400
            rows.append(row)
        return jsonify(predictions=_predict(rows), model=artifact["model_name"],
                       note="recommendation from static features; not a proven optimal target")

    row, err = _validate(payload)                                  # single form
    if err:
        return jsonify(error=err), 400
    result = _predict([row])[0]
    result["model"] = artifact["model_name"]
    result["note"] = "recommendation from static features; not a proven optimal target"
    return jsonify(result)


@app.post("/hybrid-plan")
def hybrid_plan():
    payload = request.get_json(silent=True)
    if not isinstance(payload, dict) or not isinstance(payload.get("source"), str) or not payload["source"].strip():
        return jsonify(error="request body must be JSON with a non-empty 'source' string"), 400
    from hybrid_pipeline import run_hybrid_source
    base_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "programs", "hybrid")
    try:
        res = run_hybrid_source(payload["source"], base_dir=base_dir, execute=False)
        return jsonify(res)
    except Exception as exc:
        return jsonify(error=str(exc)), 400


if __name__ == "__main__":
    port = int(os.environ.get("PORT_API", os.environ.get("PORT", 5002)))
    app.run(host=os.environ.get("HOST", "127.0.0.1"), port=port)
