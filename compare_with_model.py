#!/usr/bin/env python3
"""Compare the model's recommended target with the MEASURED CPU-vs-GPU winner from the Step 9 notebook.

    python compare_with_model.py --csv measured_results.csv
    python compare_with_model.py --csv measured_results.csv --label kernel      # kernel-only labels instead of end-to-end
"""
import argparse
import os
import sys

import joblib
import numpy as np
import pandas as pd

DEFAULT_MODEL = os.path.join(os.path.dirname(os.path.abspath(__file__)), "model", "workload_partitioning_best_model.joblib")


def predict_cpu_gpu(art, X):
    p = art["model"].predict_proba(X[art["feature_names"]])
    classes = list(art["class_names"])
    idx = [classes.index("CPU"), classes.index("GPU")]
    sub = p[:, idx]
    pred = np.where(sub[:, 0] >= sub[:, 1], "CPU", "GPU")
    raw = np.array([classes[k] for k in p.argmax(axis=1)])
    return pred, sub[:, 1] / sub.sum(axis=1), raw


def agreement_report(df, label_col, art, mem_scale):
    X = df.copy()
    X["memory_usage_mb"] = X["memory_usage_mb"] * mem_scale
    pred, p_gpu, raw = predict_cpu_gpu(art, X)
    d = df.assign(pred=pred, p_gpu=p_gpu, raw_pred=raw)
    m = d[d[label_col] != "TIE"]
    print(f"\n=== memory feature x{mem_scale} | label = {label_col} ===")
    print(f"points: {len(d)} total, {len(m)} with a decided winner, {len(d) - len(m)} TIE (excluded)")
    if (d.raw_pred == "Quantum").any():
        print(f"note: raw model output was Quantum for {(d.raw_pred == 'Quantum').sum()} point(s); CPU/GPU compared only")
    if m.empty:
        print("no decided points to compare")
        return d
    acc = (m.pred == m[label_col]).mean()
    base = {k: (m[label_col] == k).mean() for k in ("CPU", "GPU")}
    print(f"measured winners: {m[label_col].value_counts().to_dict()}")
    print(f"model agreement with measured winner: {acc:.3f}  "
          f"| always-CPU {base['CPU']:.3f} | always-GPU {base['GPU']:.3f} | majority {max(base.values()):.3f}")
    print(pd.crosstab(m[label_col].rename("measured"), m.pred.rename("model")).to_string())
    print("\nper workload (sizes ascending; M = measured, P = model):")
    for name, g in d.sort_values(["workload", "size_param"]).groupby("workload", sort=False):
        mm = "".join({"CPU": "C", "GPU": "G", "TIE": "."}[x] for x in g[label_col])
        pp = "".join({"CPU": "C", "GPU": "G"}[x] for x in g.pred)
        dec = g[g[label_col] != "TIE"]
        a = f"{(dec.pred == dec[label_col]).mean():.2f}" if len(dec) else " n/a"
        print(f"  {name:14s} M {mm}   P {pp}   agreement {a} ({len(dec)} decided)")
    return d


def pilot_lowo(df, label_col, mem_scale):
    from sklearn.tree import DecisionTreeClassifier
    F = ["input_size", "operation_count", "loop_count", "branch_count", "memory_usage_mb"]
    d = df[df[label_col] != "TIE"].copy()
    d["memory_usage_mb"] = d["memory_usage_mb"] * mem_scale
    print(f"\n=== pilot leave-one-workload-out on MEASURED labels (memory x{mem_scale}) ===")
    if d[label_col].nunique() < 2 or d.workload.nunique() < 3:
        print("skipped: need both classes and at least 3 workloads with decided points")
        return
    accs, bases = [], []
    for g in d.workload.unique():
        tr, te = d[d.workload != g], d[d.workload == g]
        if tr[label_col].nunique() < 2:
            continue
        clf = DecisionTreeClassifier(max_depth=3, random_state=0).fit(tr[F], tr[label_col])
        accs.append((clf.predict(te[F]) == te[label_col]).mean())
        bases.append((te[label_col] == tr[label_col].mode()[0]).mean())
    print(f"held-out workloads scored: {len(accs)} | mean accuracy {np.mean(accs):.3f} | majority baseline {np.mean(bases):.3f}")
    print("CAUTION: a handful of workloads and nominal loop/branch counts. This shows the method, not a validated classifier.")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--csv", required=True)
    ap.add_argument("--model", default=os.environ.get("MODEL_PATH", DEFAULT_MODEL))
    ap.add_argument("--label", choices=["e2e", "kernel"], default="e2e")
    ap.add_argument("--no-pilot", action="store_true")
    a = ap.parse_args()
    df = pd.read_csv(a.csv)
    need = {"workload", "size_param", "input_size", "operation_count", "loop_count", "branch_count", "memory_usage_mb",
            "label_e2e", "label_kernel"}
    if need - set(df.columns):
        sys.exit(f"ERROR: CSV is missing columns {sorted(need - set(df.columns))}")
    art = joblib.load(a.model)
    col = "label_" + a.label
    for scale in (1, 2):
        agreement_report(df, col, art, scale)
    if not a.no_pilot:
        pilot_lowo(df, col, 1)


if __name__ == "__main__":
    main()
