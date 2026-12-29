"""Local dashboard: upload a .cpp/.c/.qasm file -> features, prediction, SHAP explanation, backend output.

    python dashboard.py        # http://127.0.0.1:5001   (local use only)

SECURITY: it compiles uploaded C++ with clang and (optionally) runs the binary on THIS machine.
Bind to localhost only and never expose it to untrusted users. The 'run binary' box is off by default.
"""
import csv
import html
import json
import math
import os
import secrets
import tempfile

import joblib
import numpy as np
import pandas as pd
import shap
from flask import Flask, abort, redirect, render_template, request, send_from_directory, session
from werkzeug.utils import secure_filename

from compile_and_recommend import MODEL, build_model_features, run_pipeline
from hybrid_pipeline import run_hybrid, run_hybrid_source
from user_store import (
    authenticate_user,
    create_user,
    delete_user_run,
    get_user,
    init_db,
    list_user_runs,
    save_hybrid_run,
    save_single_run,
)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))


def _load_secret_key():
    env_key = os.environ.get("DASH_SECRET_KEY")
    if env_key:
        return env_key
    secret_path = os.path.join(BASE_DIR, ".dash_secret")
    if os.path.isfile(secret_path):
        try:
            with open(secret_path, "r", encoding="utf-8") as fh:
                k = fh.read().strip()
                if k:
                    return k
        except OSError:
            pass
    key = secrets.token_hex(32)
    try:
        with open(secret_path, "w", encoding="utf-8") as fh:
            fh.write(key)
    except OSError:
        pass
    return key


app = Flask(
    __name__,
    template_folder=os.path.join(BASE_DIR, "templates"),
    static_folder=os.path.join(BASE_DIR, "static"),
)
app.config["MAX_CONTENT_LENGTH"] = 1_000_000
app.secret_key = _load_secret_key()
init_db()

ART = joblib.load(MODEL)
PIPE = ART["model"]
EXPL = shap.TreeExplainer(PIPE.named_steps["clf"]) if hasattr(PIPE.named_steps["clf"], "estimators_") else None
ALLOWED = {".cpp", ".cc", ".cxx", ".c", ".qasm", ".qasm3"}

SAMPLE_PROGRAMS = [
    {"name": "matmul.cpp", "label": "matmul.cpp", "defs": "N=64", "kind": "C++"},
    {"name": "stencil.cpp", "label": "stencil.cpp", "defs": "N=1024 T=50", "kind": "C++"},
    {"name": "bfs.cpp", "label": "bfs.cpp", "defs": "N=64", "kind": "C++ (unreliable)"},
    {"name": "insertion_sort.cpp", "label": "insertion_sort.cpp", "defs": "N=64", "kind": "C++ (unreliable)"},
    {"name": "ghz_5.qasm", "label": "ghz_5.qasm", "defs": "", "kind": "OpenQASM"},
    {"name": "qft_8.qasm", "label": "qft_8.qasm", "defs": "", "kind": "OpenQASM"},
    {"name": "layered_10x20.qasm", "label": "layered_10x20.qasm", "defs": "", "kind": "OpenQASM"},
]

FEATURE_META = [
    {
        "key": "input_size",
        "label": "Input Size",
        "unit": "",
        "is_int": True,
        "tooltip": "C++: leading dimension shared by static/stack arrays (N). OpenQASM: total declared qubits.",
    },
    {
        "key": "operation_count",
        "label": "Operation Count",
        "unit": "ops",
        "is_int": True,
        "tooltip": "C++: estimated dynamic compute ops (static ops x enclosing loop trip counts). OpenQASM: gate count excluding measure/barrier/reset.",
    },
    {
        "key": "loop_count",
        "label": "Loop / Depth",
        "unit": "",
        "is_int": True,
        "tooltip": "C++: natural loops recovered from MLIR LLVM-dialect CFG back edges. OpenQASM: circuit depth.",
    },
    {
        "key": "branch_count",
        "label": "Branch / 2Q Gates",
        "unit": "",
        "is_int": True,
        "tooltip": "C++: non-loop conditional branches (data-dependent ifs). OpenQASM: two-qubit gate count.",
    },
    {
        "key": "memory_usage_mb",
        "label": "Memory Footprint",
        "unit": "MiB",
        "is_int": False,
        "tooltip": "C++: total static/stack array bytes / 2^20. OpenQASM: assumed full statevector (2^n x 16 B / 2^20).",
    },
]


def _fmt_num(val, is_int=False):
    """Format a numeric feature value with thousands separators for display."""
    if val is None or (isinstance(val, float) and (math.isnan(val) or math.isinf(val))):
        return "—"
    if is_int:
        return f"{int(round(float(val))):,}"
    v = float(val)
    if v == 0:
        return "0"
    if abs(v) >= 1000:
        return f"{v:,.2f}"
    if abs(v) >= 1:
        return f"{v:,.4g}"
    return f"{v:.6g}"


def _raw_num(val):
    """Return compact unformatted representation for data attributes / exact DOM assertions."""
    if val is None:
        return ""
    v = float(val)
    if v.is_integer():
        return str(int(v))
    return f"{v:.6g}"


def _honest_backend_badge(backend):
    """Return an honest, accurate label + tone for the backend output."""
    status = (backend or {}).get("status", "UNKNOWN")
    kind = (backend or {}).get("kind")
    if status == "REAL" and kind == "LLVM":
        if backend.get("runtime_ms") is not None:
            return {"label": "Real LLVM (executed)", "tone": "cpu", "status": status}
        return {"label": "Real LLVM (compiled, not run)", "tone": "cpu", "status": status}
    if status == "REAL" and kind == "OpenQASM":
        if backend.get("counts_top5") is not None:
            return {"label": "Real OpenQASM (Aer simulator)", "tone": "quantum", "status": status}
        return {"label": "Real OpenQASM 3 (not simulated)", "tone": "quantum", "status": status}
    if status == "REAL" and kind == "CUDA":
        return {"label": "Real CUDA (executed)", "tone": "gpu", "status": status}
    if status == "TEMPLATE" and kind == "CUDA":
        return {"label": "CUDA template (not compiled)", "tone": "gpu", "status": status}
    if status == "FAILED":
        return {"label": "LLVM build failed", "tone": "danger", "status": status}
    if status == "UNSUPPORTED":
        return {"label": "Unsupported lowering", "tone": "warn", "status": status}
    if status == "SKIPPED":
        return {"label": "Backend skipped", "tone": "neutral", "status": status}
    return {"label": f"{status} {kind or ''}".strip(), "tone": "neutral", "status": status}


def _compute_shap(feats, target_name):
    """Compute SHAP contributions toward target_name, sorted by absolute magnitude descending."""
    if EXPL is None or target_name not in ART["class_names"]:
        return []
    target_idx = list(ART["class_names"]).index(target_name)
    row = pd.DataFrame([build_model_features(feats)])[ART["feature_names"]]
    X = np.asarray(PIPE.named_steps["preprocess"].transform(row))
    sv = EXPL.shap_values(X)
    sv = np.stack(sv, axis=-1) if isinstance(sv, list) else np.asarray(sv)
    vals = sv[0, :, target_idx]
    names = list(PIPE.named_steps["preprocess"].get_feature_names_out())
    vmax = max(float(np.abs(vals).max()), 1e-9)
    label_map = {m["key"]: m["label"] for m in FEATURE_META}
    label_map.update({
        "is_qasm": "OpenQASM Domain",
        "has_external_io": "External / Host I/O",
        "ops_per_byte": "Arithmetic Intensity",
    })
    items = []
    for raw_name, v in sorted(zip(names, vals), key=lambda t: -abs(float(t[1]))):
        fv = float(v)
        clean_key = raw_name.split("__", 1)[-1]
        pct = min(100.0, abs(fv) / vmax * 100.0)
        items.append({
            "key": raw_name,
            "label": label_map.get(clean_key, clean_key),
            "value": fv,
            "formatted": f"{fv:+.3f}",
            "width_pct": round(pct, 1),
            "positive": fv >= 0,
        })
    return items


def _read_artifacts(backend):
    """Read generated code/IR artifacts safely for tabbed display."""
    out = []
    max_lines = 250
    for a in (backend or {}).get("artifacts", []):
        if not a.endswith((".ll", ".cu", ".qasm3", ".mlir")):
            continue
        ext = os.path.splitext(a)[1].lstrip(".")
        try:
            with open(a, "r", encoding="utf-8", errors="replace") as fh:
                all_lines = fh.readlines()
            truncated = len(all_lines) > max_lines
            shown = all_lines[:max_lines]
            out.append({
                "filename": os.path.basename(a),
                "ext": ext,
                "lines": [line.rstrip("\r\n") for line in shown],
                "total_lines": len(all_lines),
                "truncated": truncated,
                "raw_text": "".join(shown),
            })
        except OSError:
            continue
    return out


def _build_analysis_view(report, filename, defs_raw):
    """Prepare sanitized view model for the Analyse tab result."""
    pred = report["prediction"]
    backend = report.get("backend", {})
    rel = report.get("reliability", "OK") or "OK"
    ext_conf = report.get("extraction_confidence", "unknown")

    if ext_conf == "low" or rel.startswith("UNRELIABLE"):
        rel_banner = {"level": "danger", "title": "Unreliable Static Extraction", "text": rel}
    elif rel.startswith("CAUTION") or ext_conf == "medium":
        rel_banner = {"level": "warn", "title": "Extraction Caution", "text": rel}
    else:
        rel_banner = None

    features_cards = []
    for meta in FEATURE_META:
        val = report["features"].get(meta["key"])
        features_cards.append({
            "key": meta["key"],
            "label": meta["label"],
            "unit": meta["unit"],
            "tooltip": meta["tooltip"],
            "formatted": _fmt_num(val, is_int=meta["is_int"]),
            "raw": _raw_num(val),
        })

    probs = []
    for cls_name in ("CPU", "GPU", "Quantum"):
        p_val = float(pred.get("probabilities", {}).get(cls_name, 0.0))
        probs.append({
            "name": cls_name,
            "prob": p_val,
            "pct": round(p_val * 100, 1),
            "tone": cls_name.lower(),
            "is_winner": cls_name == pred["predicted_target"],
        })

    shap_items = _compute_shap(report.get("model_features") or report["features"], pred["predicted_target"])
    conf = float(pred.get("confidence", 0.0))
    circumference = 2 * math.pi * 38
    dash_offset = circumference * (1.0 - max(0.0, min(1.0, conf)))

    counts_top5 = []
    if backend.get("counts_top5"):
        shots = max(int(backend.get("shots") or 1024), 1)
        for state, cnt in backend["counts_top5"]:
            counts_top5.append({
                "state": str(state),
                "count": int(cnt),
                "pct": round(int(cnt) / shots * 100, 1),
            })

    return {
        "filename": filename,
        "defs": defs_raw,
        "predicted_target": pred["predicted_target"],
        "target_tone": pred["predicted_target"].lower(),
        "backend_name": pred.get("backend", ""),
        "confidence": conf,
        "confidence_pct": round(conf * 100, 1),
        "gauge_circ": round(circumference, 2),
        "gauge_offset": round(dash_offset, 2),
        "extraction_confidence": ext_conf,
        "rel_banner": rel_banner,
        "features": features_cards,
        "probabilities": probs,
        "shap": shap_items,
        "warnings": list(report.get("warnings") or []),
        "backend_badge": _honest_backend_badge(backend),
        "backend_notes": backend.get("notes", ""),
        "runtime_ms": backend.get("runtime_ms"),
        "e2e_ms": backend.get("e2e_ms"),
        "gpu_name": backend.get("gpu_name"),
        "stdout": backend.get("stdout"),
        "qpu_meta": {
            "qubits": backend.get("qubits"),
            "gates": backend.get("gates"),
            "depth": backend.get("depth"),
            "shots": backend.get("shots"),
        } if backend.get("qubits") is not None else None,
        "counts_top5": counts_top5,
        "artifacts": _read_artifacts(backend),
    }


def _load_experiments():
    """Read results_pipeline.csv safely."""
    path = os.path.join(BASE_DIR, "results_pipeline.csv")
    if not os.path.exists(path):
        return {"missing": True, "error": "results_pipeline.csv was not found.", "rows": [], "summary": {}}
    try:
        rows = []
        with open(path, "r", encoding="utf-8", newline="") as fh:
            for r in csv.DictReader(fh):
                is_int_mem = False
                mem_val = float(r["memory_usage_mb"]) if r.get("memory_usage_mb") else None
                conf_val = float(r["model_confidence"]) if r.get("model_confidence") else None
                rt_val = float(r["cpu_runtime_ms"]) if r.get("cpu_runtime_ms") else None
                rows.append({
                    "program": r.get("program", ""),
                    "defines": r.get("defines", "") or "—",
                    "input_size": int(float(r["input_size"])) if r.get("input_size") else 0,
                    "operation_count": int(float(r["operation_count"])) if r.get("operation_count") else 0,
                    "loop_count": int(float(r["loop_count"])) if r.get("loop_count") else 0,
                    "branch_count": int(float(r["branch_count"])) if r.get("branch_count") else 0,
                    "memory_usage_mb": mem_val,
                    "memory_fmt": _fmt_num(mem_val, is_int=is_int_mem),
                    "extraction_confidence": r.get("extraction_confidence", ""),
                    "reliability": r.get("reliability", "OK"),
                    "predicted_target": r.get("predicted_target", ""),
                    "model_confidence": conf_val,
                    "backend_status": r.get("backend_status", ""),
                    "backend_kind": r.get("backend_kind", ""),
                    "cpu_runtime_ms": rt_val,
                    "ok": r.get("ok", "").lower() == "true",
                    "error": r.get("error", ""),
                })
        summary = {
            "total": len(rows),
            "ok_count": sum(1 for x in rows if x["reliability"] == "OK"),
            "unreliable_count": sum(1 for x in rows if x["reliability"].startswith("UNRELIABLE")),
            "cpu_count": sum(1 for x in rows if x["predicted_target"] == "CPU"),
            "gpu_count": sum(1 for x in rows if x["predicted_target"] == "GPU"),
            "quantum_count": sum(1 for x in rows if x["predicted_target"] == "Quantum"),
        }
        return {"missing": False, "error": None, "rows": rows, "summary": summary}
    except Exception as exc:
        return {"missing": True, "error": f"Could not load results_pipeline.csv: {exc}", "rows": [], "summary": {}}


def _predict_cpu_gpu(df):
    """Replicate compare_with_model.py CPU-vs-GPU projection using loaded ART model."""
    p = ART["model"].predict_proba(df[ART["feature_names"]])
    classes = list(ART["class_names"])
    idx = [classes.index("CPU"), classes.index("GPU")]
    sub = p[:, idx]
    pred = np.where(sub[:, 0] >= sub[:, 1], "CPU", "GPU")
    p_gpu = sub[:, 1] / np.clip(sub.sum(axis=1), 1e-12, None)
    return pred, p_gpu


def _benchmark_mode_stats(df, label_col):
    """Build per-workload comparison grid and summary metrics for e2e or kernel labels."""
    decided = df[df[label_col] != "TIE"]
    total = len(df)
    n_decided = len(decided)
    n_tie = total - n_decided
    acc = float((decided["pred"] == decided[label_col]).mean()) if n_decided else 0.0
    cpu_wins = int((decided[label_col] == "CPU").sum())
    gpu_wins = int((decided[label_col] == "GPU").sum())
    maj_base = max(cpu_wins, gpu_wins) / n_decided if n_decided else 0.0
    maj_label = "CPU" if cpu_wins >= gpu_wins else "GPU"

    workloads = []
    for name, grp in df.sort_values(["workload", "size_param"]).groupby("workload", sort=False):
        g_dec = grp[grp[label_col] != "TIE"]
        w_acc = float((g_dec["pred"] == g_dec[label_col]).mean()) if len(g_dec) else None
        cells = []
        for _, row in grp.iterrows():
            measured = row[label_col]
            predicted = row["pred"]
            is_tie = measured == "TIE"
            match = None if is_tie else (measured == predicted)
            speedup = row["speedup_e2e"] if label_col == "label_e2e" else row["speedup_kernel"]
            gpu_ms = row["gpu_e2e_ms_median"] if label_col == "label_e2e" else row["gpu_kernel_ms_median"]
            cells.append({
                "size_param": int(row["size_param"]),
                "measured": measured,
                "measured_short": {"CPU": "C", "GPU": "G", "TIE": "TIE"}[measured],
                "predicted": predicted,
                "predicted_short": {"CPU": "C", "GPU": "G"}[predicted],
                "match": match,
                "cpu_ms": round(float(row["cpu_ms_median"]), 4),
                "gpu_ms": round(float(gpu_ms), 4),
                "speedup": round(float(speedup), 2),
                "p_gpu": round(float(row["p_gpu"]) * 100, 1),
                "mem_mb": round(float(row["memory_usage_mb"]), 4),
            })
        workloads.append({
            "name": name,
            "cells": cells,
            "decided": len(g_dec),
            "total": len(grp),
            "agreement_pct": round(w_acc * 100, 1) if w_acc is not None else None,
        })

    return {
        "total": total,
        "decided": n_decided,
        "ties": n_tie,
        "cpu_wins": cpu_wins,
        "gpu_wins": gpu_wins,
        "accuracy_pct": round(acc * 100, 1),
        "majority_pct": round(maj_base * 100, 1),
        "majority_label": maj_label,
        "workloads": workloads,
    }


def _load_benchmark():
    """Read measured_env.json and measured_results.csv safely."""
    env_path = os.path.join(BASE_DIR, "measured_env.json")
    csv_path = os.path.join(BASE_DIR, "measured_results.csv")
    env_data, env_err = None, None
    if os.path.exists(env_path):
        try:
            with open(env_path, "r", encoding="utf-8") as fh:
                env_data = json.load(fh)
        except Exception as exc:
            env_err = f"Could not parse measured_env.json: {exc}"
    else:
        env_err = "measured_env.json was not found."

    res_data, res_err = None, None
    if os.path.exists(csv_path):
        try:
            df = pd.read_csv(csv_path)
            need = {"workload", "size_param", "input_size", "operation_count", "loop_count",
                    "branch_count", "memory_usage_mb", "label_e2e", "label_kernel"}
            if need - set(df.columns):
                res_err = f"measured_results.csv missing columns: {sorted(need - set(df.columns))}"
            else:
                pred, p_gpu = _predict_cpu_gpu(df)
                df = df.assign(pred=pred, p_gpu=p_gpu)
                res_data = {
                    "e2e": _benchmark_mode_stats(df, "label_e2e"),
                    "kernel": _benchmark_mode_stats(df, "label_kernel"),
                }
        except Exception as exc:
            res_err = f"Could not load measured_results.csv: {exc}"
    else:
        res_err = "measured_results.csv was not found."

    return {"env": env_data, "env_error": env_err, "results": res_data, "results_error": res_err}


def _load_one_sched(filename):
    """Read one scheduling JSON file and add chart percentages."""
    path = os.path.join(BASE_DIR, filename)
    if not os.path.exists(path):
        return {"missing": True, "error": f"{filename} was not found.", "data": None}
    try:
        with open(path, "r", encoding="utf-8") as fh:
            d = json.load(fh)
        policies = d.get("policies", {})
        max_mk = max((float(v.get("makespan_ms_mean", 0.0)) for v in policies.values()), default=1.0) or 1.0
        rows = []
        for pol in ("FIFO", "RR", "SJF", "LPT"):
            if pol not in policies:
                continue
            p = policies[pol]
            mk = float(p.get("makespan_ms_mean", 0.0))
            util = float(p.get("utilisation_mean", 0.0))
            chg = float(p.get("makespan_change_vs_FIFO_pct", 0.0))
            ci = float(p.get("change_95ci_pct", 0.0))
            rows.append({
                "policy": pol,
                "makespan_ms_mean": mk,
                "makespan_fmt": f"{mk:,.1f}" if mk >= 1000 else f"{mk:,.3f}",
                "bar_pct": round(mk / max_mk * 100.0, 1),
                "utilisation_pct": round(util * 100.0, 2),
                "change_pct": chg,
                "ci_pct": ci,
            })
        return {
            "missing": False,
            "error": None,
            "data": {
                "excluded_pct": round(float(d.get("excluded_misrouted_fraction", 0.0)) * 100.0, 2),
                "batches": d.get("batches", 0),
                "batch_size": d.get("batch_size", 0),
                "assumptions": d.get("assumptions", {}),
                "rows": rows,
            },
        }
    except Exception as exc:
        return {"missing": True, "error": f"Could not load {filename}: {exc}", "data": None}


def _load_scheduling():
    return {
        "full": _load_one_sched("scheduling_results_full.json"),
        "filtered": _load_one_sched("scheduling_results_filtered.json"),
    }


def _available_samples():
    prog_dir = os.path.join(BASE_DIR, "programs")
    return [s for s in SAMPLE_PROGRAMS if os.path.isfile(os.path.join(prog_dir, s["name"]))]


def _list_hybrid_examples():
    hdir = os.path.join(BASE_DIR, "programs", "hybrid")
    if not os.path.isdir(hdir):
        return []
    files = sorted(f for f in os.listdir(hdir) if f.endswith(".hybrid.cpp"))
    return [{"name": f, "relpath": os.path.join("programs", "hybrid", f)} for f in files]


def _build_hybrid_view(res):
    """Prepare SVG task graph geometry + timeline table view model for Hybrid tab."""
    pl = res["placement"]
    ex = res.get("execution")
    ex_map = {t["segment"]: t for t in ex["hybrid"]["timeline"]} if ex else {}

    placements = pl["placements"]
    node_w, node_h, gap = 210, 86, 90
    pad_x, pad_y = 24, 24
    nodes = []
    pos_by_name = {}
    for idx, p in enumerate(placements):
        x = pad_x + idx * (node_w + gap)
        y = pad_y
        dev = p["assigned_device"]
        tone = dev.lower()
        t_info = ex_map.get(p["segment"])
        actual_dev = t_info["actual_device"] if t_info else None
        nodes.append({
            "name": p["segment"],
            "kind": p["kind"],
            "repeat": p["repeat"],
            "device": dev,
            "tone": tone,
            "actual_device": actual_dev,
            "est_ms": p["estimated_total_ms"],
            "wall_ms": t_info["measured_wall_ms"] if t_info else None,
            "x": x,
            "y": y,
            "w": node_w,
            "h": node_h,
        })
        pos_by_name[p["segment"]] = (x, y)

    edges = []
    for e in pl.get("edge_transfers", []):
        if e["src"] not in pos_by_name or e["dst"] not in pos_by_name:
            continue
        x1, y1 = pos_by_name[e["src"]]
        x2, y2 = pos_by_name[e["dst"]]
        sx, sy = x1 + node_w, y1 + node_h // 2
        dx, dy = x2, y2 + node_h // 2
        edges.append({
            "x1": sx,
            "y1": sy,
            "x2": dx,
            "y2": dy,
            "mx": (sx + dx) // 2,
            "my": sy - 10,
            "label": f"{e['item']} ({e['nbytes']} B)",
            "ms_label": f"{e['total_transfer_ms']:.3f} ms",
        })

    svg_w = max(480, pad_x * 2 + len(nodes) * node_w + max(0, len(nodes) - 1) * gap)
    svg_h = pad_y * 2 + node_h + 18

    timeline_rows = []
    for p in placements:
        t_info = ex_map.get(p["segment"])
        timeline_rows.append({
            **p,
            "tone": p["assigned_device"].lower(),
            "rf_tone": p["rf_recommended_target"].lower(),
            "actual_device": t_info["actual_device"] if t_info else None,
            "actual_tone": t_info["actual_device"].lower() if t_info else None,
            "measured_wall_ms": t_info["measured_wall_ms"] if t_info else None,
            "fallback": t_info["fallback"] if t_info else False,
            "fallback_reason": t_info["fallback_reason"] if t_info else "",
            "status": t_info["status"] if t_info else "PLANNED",
            "counts_top5": t_info.get("counts_top5") if t_info else None,
        })

    return {
        "source": res["source"],
        "algorithm": pl["algorithm"],
        "svg_w": svg_w,
        "svg_h": svg_h,
        "nodes": nodes,
        "edges": edges,
        "rows": timeline_rows,
        "placement": pl,
        "execution": ex,
    }


def _current_user():
    uid = session.get("user_id")
    if not uid:
        return None
    user = get_user(int(uid))
    if user is None:
        session.pop("user_id", None)
    return user


def _login_gate(message="Please sign in first to access the dashboard and upload files."):
    """Return None if authenticated, else redirect (GET) or 401 login page (POST)."""
    if _current_user() is not None:
        return None
    if request.method == "GET":
        return redirect("/login")
    return render_template("login.html", error=message, identifier=""), 401


@app.route("/sample/<path:filename>", methods=["GET"])
def sample_file(filename):
    """Serve whitelisted read-only sample inputs from programs/ for one-click loading."""
    gate = _login_gate()
    if gate is not None:
        return gate
    allowed_names = {s["name"] for s in SAMPLE_PROGRAMS}
    if filename not in allowed_names:
        abort(404)
    prog_dir = os.path.join(BASE_DIR, "programs")
    if not os.path.isfile(os.path.join(prog_dir, filename)):
        abort(404)
    return send_from_directory(prog_dir, filename, as_attachment=False, mimetype="text/plain")


def _base_context(active_tab="home"):
    hybrid_examples = _list_hybrid_examples()
    user = _current_user()
    saved_runs = list_user_runs(user["id"]) if user else []
    return {
        "active_tab": active_tab,
        "error": None,
        "result": None,
        "last_defs": "",
        "last_run": False,
        "experiments": _load_experiments(),
        "benchmark": _load_benchmark(),
        "scheduling": _load_scheduling(),
        "samples": _available_samples(),
        "hybrid_examples": hybrid_examples,
        "selected_hybrid": hybrid_examples[0]["name"] if hybrid_examples else "",
        "hybrid_result": None,
        "hybrid_error": None,
        "dash_port": int(os.environ.get("PORT_DASH", 5003)),
        "current_user": user,
        "saved_runs": saved_runs,
    }


@app.route("/login", methods=["GET", "POST"])
def login():
    if _current_user() is not None and request.method == "GET":
        return redirect("/?tab=home")
    if request.method == "GET":
        return render_template("login.html", error=None, identifier="")
    identifier = request.form.get("identifier", "")
    password = request.form.get("password", "")
    user, err = authenticate_user(identifier, password)
    if err:
        return render_template("login.html", error=err, identifier=identifier), 401
    session["user_id"] = user["id"]
    return redirect("/?tab=home")


@app.route("/register", methods=["GET", "POST"])
def register():
    if _current_user() is not None and request.method == "GET":
        return redirect("/?tab=home")
    if request.method == "GET":
        return render_template("register.html", error=None, username="", email="")
    username = request.form.get("username", "")
    email = request.form.get("email", "")
    password = request.form.get("password", "")
    confirm = request.form.get("confirm_password", "")
    if password != confirm:
        return render_template("register.html", error="Passwords do not match.", username=username, email=email), 400
    user, err = create_user(username, email, password)
    if err:
        return render_template("register.html", error=err, username=username, email=email), 400
    session["user_id"] = user["id"]
    return redirect("/?tab=home")


@app.route("/logout", methods=["POST"])
def logout():
    session.clear()
    return redirect("/login")


@app.route("/history/delete/<int:run_id>", methods=["POST"])
def history_delete(run_id):
    gate = _login_gate()
    if gate is not None:
        return gate
    user = _current_user()
    if user:
        delete_user_run(user["id"], run_id)
    return redirect("/?tab=home")


@app.route("/", methods=["GET", "POST"])
def index():
    gate = _login_gate("Please sign in first before uploading or analysing files.")
    if gate is not None:
        return gate
    ctx = _base_context(active_tab="home")

    if request.method == "GET":
        tab = request.args.get("tab", "home")
        if tab in ("home", "analyse", "experiments", "benchmark", "scheduling", "hybrid", "about"):
            ctx["active_tab"] = tab
        return render_template("index.html", **ctx)

    ctx["active_tab"] = "analyse"
    f = request.files.get("src")
    defs_raw = request.form.get("defs", "")
    run_bin = bool(request.form.get("run"))
    ctx["last_defs"] = defs_raw
    ctx["last_run"] = run_bin

    ext = os.path.splitext(f.filename or "")[1].lower() if f else ""
    if not f or ext not in ALLOWED:
        ctx["error"] = f"Please upload one of: {', '.join(sorted(ALLOWED))}"
        return render_template("index.html", **ctx), 400

    try:
        defs = dict(x.split("=", 1) for x in defs_raw.split() if "=" in x)
        tmp = tempfile.mkdtemp(prefix="dash_")
        safe_name = secure_filename(f.filename) or f"upload{ext}"
        path = os.path.join(tmp, safe_name)
        f.save(path)
        report = run_pipeline(path, defs, outdir=os.path.join(tmp, "out"), run_binary=run_bin)
        ctx["result"] = _build_analysis_view(report, f.filename or safe_name, defs_raw)
        if ctx["current_user"]:
            save_single_run(ctx["current_user"]["id"], ctx["result"])
            ctx["saved_runs"] = list_user_runs(ctx["current_user"]["id"])
    except Exception as exc:
        ctx["error"] = f"Error: {str(exc)[:600]}"
        return render_template("index.html", **ctx), 400

    return render_template("index.html", **ctx)


@app.route("/hybrid", methods=["GET", "POST"])
def hybrid_tab():
    gate = _login_gate("Please sign in first before running hybrid partitioning.")
    if gate is not None:
        return gate
    ctx = _base_context(active_tab="hybrid")

    if request.method == "GET":
        return render_template("index.html", **ctx)

    execute = request.form.get("action") == "execute"
    allow_gpu = not bool(request.form.get("no_gpu"))
    chosen_example = request.form.get("hybrid_example", "").strip()
    ctx["selected_hybrid"] = chosen_example
    upload = request.files.get("hybrid_src")

    try:
        tmp = tempfile.mkdtemp(prefix="dash_hyb_")
        if upload and upload.filename:
            text = upload.read().decode("utf-8", errors="replace")
            res = run_hybrid_source(
                text,
                base_dir=os.path.join(BASE_DIR, "programs", "hybrid"),
                execute=execute,
                allow_gpu=allow_gpu,
                outdir=tmp,
            )
            res["source"] = upload.filename
        else:
            allowed_ex = {e["name"]: e["relpath"] for e in ctx["hybrid_examples"]}
            if chosen_example not in allowed_ex:
                raise ValueError(f"Unknown hybrid example '{chosen_example}'")
            ex_path = os.path.join(BASE_DIR, allowed_ex[chosen_example])
            res = run_hybrid(ex_path, execute=execute, allow_gpu=allow_gpu, outdir=tmp)
        ctx["hybrid_result"] = _build_hybrid_view(res)
        if ctx["current_user"]:
            save_hybrid_run(ctx["current_user"]["id"], ctx["hybrid_result"])
            ctx["saved_runs"] = list_user_runs(ctx["current_user"]["id"])
    except Exception as exc:
        ctx["hybrid_error"] = str(exc)[:600]
        return render_template("index.html", **ctx), 400

    return render_template("index.html", **ctx)


if __name__ == "__main__":
    port = int(os.environ.get("PORT_DASH", 5003))
    app.run(host="127.0.0.1", port=port)
