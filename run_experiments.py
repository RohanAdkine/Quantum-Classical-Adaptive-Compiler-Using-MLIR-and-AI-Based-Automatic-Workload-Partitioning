"""Run the full pipeline over many programs and save results_pipeline.csv (for the report)."""
import csv, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from compile_and_recommend import run_pipeline

RUNS = ([("programs/matmul.cpp", {"N": n}) for n in (16, 32, 64, 128, 256)] +
        [("programs/stencil.cpp", {"N": n, "T": t}) for n, t in ((1024, 50), (4096, 100), (65536, 100))] +
        [("programs/insertion_sort.cpp", {"N": n}) for n in (64, 256)] +
        [("programs/bfs.cpp", {"N": n}) for n in (64, 256)] +
        [("programs/ghz_5.qasm", {}), ("programs/qft_8.qasm", {}), ("programs/layered_10x20.qasm", {})])

rows = []
for path, d in RUNS:
    try:
        r = run_pipeline(path, d, outdir="out/experiments")
        f, p, b = r["features"], r["prediction"], r["backend"]
        rows.append(dict(program=os.path.basename(path), defines=" ".join(f"{k}={v}" for k, v in d.items()), **f,
                         extraction_confidence=r["extraction_confidence"], reliability=r["reliability"].split(":")[0], predicted_target=p["predicted_target"],
                         model_confidence=p["confidence"], backend_status=b["status"], backend_kind=b.get("kind"),
                         cpu_runtime_ms=b.get("runtime_ms"), ok=True, error=""))
    except Exception as e:
        rows.append(dict(program=os.path.basename(path), defines=str(d), ok=False, error=str(e)[:200]))
cols = ["program", "defines", "input_size", "operation_count", "loop_count", "branch_count", "memory_usage_mb",
        "extraction_confidence", "reliability", "predicted_target", "model_confidence", "backend_status", "backend_kind",
        "cpu_runtime_ms", "ok", "error"]
with open("results_pipeline.csv", "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=cols); w.writeheader(); w.writerows(rows)
print(f"{sum(r['ok'] for r in rows)}/{len(rows)} programs ran end to end -> results_pipeline.csv")
for r in rows:
    print(f"{r['program']:22s} {r.get('defines',''):14s} -> {r.get('predicted_target','ERR'):8s} "
          f"conf={r.get('extraction_confidence','-'):4s} backend={r.get('backend_status','-')}")
