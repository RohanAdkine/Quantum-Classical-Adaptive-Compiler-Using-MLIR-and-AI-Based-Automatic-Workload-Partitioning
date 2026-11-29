#!/usr/bin/env python3
"""Step 9 pilot: measured CPU vs GPU winner per workload (script version of the Colab notebook).

    python step9_benchmark.py            # real run, needs an NVIDIA GPU + CuPy
    python step9_benchmark.py --dry-run  # logic test only, numpy stands in for cupy, numbers are meaningless

Outputs: measured_results.csv, measured_env.json, measured_plot.png in the current folder.
"""
import sys
# ---------------- configuration ----------------
DRY_RUN = "--dry-run" in sys.argv   # True only to test the notebook logic on a machine without a GPU. Numbers are then meaningless.
MARGIN  = 0.20       # a device must be at least 20% faster, with the 95% CI clear of that band, to win; otherwise TIE
MIN_REPS, MAX_REPS, BUDGET_MS = 7, 30, 4000
OUT_CSV = "measured_results.csv"

import os, sys, time, json, platform, warnings
import numpy as np, pandas as pd
import scipy, scipy.sparse as sp

HAVE_GPU = False
try:
    import cupy as cp
    import cupyx.scipy.sparse as cpsp
    HAVE_GPU = cp.cuda.runtime.getDeviceCount() > 0
except Exception as e:
    print("CuPy not usable:", repr(e)[:120])

if not HAVE_GPU:
    if not DRY_RUN:
        raise RuntimeError("No CUDA GPU found. In Colab: Runtime > Change runtime type > T4 GPU, then run all again. "
                           "(If CuPy is missing: !pip install cupy-cuda12x)")
    print("DRY_RUN: numpy stands in for cupy. Timings are NOT GPU timings.")
    cp, cpsp = np, sp

def to_dev(a):  return cp.asarray(a) if HAVE_GPU else a.copy()
def to_host(a): return cp.asnumpy(a) if HAVE_GPU else np.asarray(a)
def sync():
    if HAVE_GPU: cp.cuda.Device().synchronize()
def free_gpu():
    if HAVE_GPU:
        cp.get_default_memory_pool().free_all_blocks()
        cp.get_default_pinned_memory_pool().free_all_blocks()

ENV = {"dry_run": DRY_RUN, "have_gpu": HAVE_GPU, "python": platform.python_version(), "numpy": np.__version__,
       "scipy": scipy.__version__, "cpu_count": os.cpu_count(), "platform": platform.platform()}
if HAVE_GPU:
    props = cp.cuda.runtime.getDeviceProperties(0)
    name = props["name"]; ENV["gpu"] = name.decode() if isinstance(name, bytes) else str(name)
    ENV["cupy"] = cp.__version__; ENV["cuda_runtime"] = cp.cuda.runtime.runtimeGetVersion()
print(json.dumps(ENV, indent=2))

# ---------------- timing and statistics helpers ----------------
def _gpu_kernel_once(fn, args):
    # kernel-only: inputs already on the device; CUDA events around the call
    if HAVE_GPU:
        s, e = cp.cuda.Event(), cp.cuda.Event()
        s.record(); fn(*args); e.record(); e.synchronize()
        return cp.cuda.get_elapsed_time(s, e)
    t = time.perf_counter(); fn(*args); return (time.perf_counter() - t) * 1e3

def _e2e_once(w, host):
    # end-to-end: host->device copy of inputs + kernel + device->host copy of the result
    t = time.perf_counter()
    dev = w.upload(host); w.download(w.gpu(*dev)); sync()
    return (time.perf_counter() - t) * 1e3

def time_interleaved(w, host, dev, reps):
    # CPU, GPU-kernel and GPU-end-to-end are timed back to back inside each repeat, so slow drift on a shared
    # machine (clock changes, noisy neighbours) hits all three equally instead of biasing one block of runs.
    for _ in range(3): w.gpu(*dev)
    sync()
    for _ in range(2): _e2e_once(w, host)
    cpu, ker, e2e = [], [], []
    for _ in range(reps):
        t = time.perf_counter(); w.cpu(*host); cpu.append((time.perf_counter() - t) * 1e3)
        ker.append(_gpu_kernel_once(w.gpu, dev))
        e2e.append(_e2e_once(w, host))
    return np.array(cpu), np.array(ker), np.array(e2e)

def choose_reps(first_ms):
    return int(min(MAX_REPS, max(MIN_REPS, BUDGET_MS / max(first_ms, 1e-3))))

def boot_speedup(cpu, gpu, B=2000, seed=0):
    # speedup = median(cpu time) / median(gpu time); >1 means GPU is faster. Independent bootstrap over repeats.
    r = np.random.default_rng(seed)
    c = np.median(r.choice(cpu, (B, len(cpu))), axis=1)
    g = np.median(r.choice(gpu, (B, len(gpu))), axis=1)
    ratio = c / g
    lo, hi = np.percentile(ratio, [2.5, 97.5])
    return float(np.median(cpu) / np.median(gpu)), float(lo), float(hi)

def label(lo, hi, margin=None):
    margin = MARGIN if margin is None else margin
    if lo > 1 + margin:  return "GPU"
    if hi < 1 / (1 + margin): return "CPU"
    return "TIE"

# ---------------- workloads ----------------
# `nominal` loop/branch counts are what you would feed the model for a comparable C++ kernel. They are ASSUMPTIONS:
# edit them to match what your MLIR extractor gives for your own versions. The model is sensitive to branch_count.
rng = np.random.default_rng(12345)
F32 = np.float32
T_STEPS = 50

class W:
    def __init__(self, name, sizes, make, cpu, gpu, feats, upload=None, download=None, rtol=None):
        self.name, self.sizes, self.make, self.cpu, self.gpu, self.feats = name, sizes, make, cpu, gpu, feats
        self.upload   = upload   or (lambda host: tuple(to_dev(x) for x in host))
        self.download = download or to_host
        self.rtol = rtol            # None -> exact equality

pow2 = lambda lo, hi, step=2: [2 ** k for k in range(lo, hi + 1, step)]
MB = 1 << 20

def f_stream(ops_per_elem, arrays, loops=1, branches=0):
    return lambda n, host: dict(input_size=n, operation_count=int(ops_per_elem * n),
                                memory_usage_mb=arrays * n * 4 / MB, loop_count=loops, branch_count=branches)

def stencil(xp, a):
    cur = a.copy(); nxt = xp.empty_like(a); nxt[0] = cur[0]; nxt[-1] = cur[-1]
    for _ in range(T_STEPS):
        nxt[1:-1] = 0.25 * cur[:-2] + 0.5 * cur[1:-1] + 0.25 * cur[2:]
        cur, nxt = nxt, cur
    return cur

def make_spmv(n, nnz_row=16):
    rows = np.repeat(np.arange(n, dtype=np.int32), nnz_row)
    cols = rng.integers(0, n, n * nnz_row, dtype=np.int32)
    data = rng.random(n * nnz_row, dtype=F32)
    return sp.csr_matrix((data, (rows, cols)), shape=(n, n), dtype=F32), rng.random(n, dtype=F32)

def f_spmv(n, host):
    A, x = host
    return dict(input_size=n, operation_count=int(2 * A.nnz),
                memory_usage_mb=(A.data.nbytes + A.indices.nbytes + A.indptr.nbytes + 2 * n * 4) / MB,
                loop_count=2, branch_count=1)

WORKLOADS = [
    W("vector_add", pow2(10, 26), lambda n: (rng.random(n, dtype=F32), rng.random(n, dtype=F32)),
      lambda a, b: a + b, lambda a, b: a + b, f_stream(1, 3), rtol=1e-6),
    W("matmul", [16, 32, 64, 128, 256, 512, 1024, 2048, 4096],
      lambda n: (rng.random((n, n), dtype=F32), rng.random((n, n), dtype=F32)),
      lambda a, b: a @ b, lambda a, b: a @ b,
      lambda n, h: dict(input_size=n, operation_count=2 * n ** 3, memory_usage_mb=3 * n * n * 4 / MB,
                        loop_count=3, branch_count=0), rtol=1e-3),
    W("stencil_1d", pow2(10, 24), lambda n: (rng.random(n, dtype=F32),),
      lambda a: stencil(np, a), lambda a: stencil(cp, a),
      lambda n, h: dict(input_size=n, operation_count=5 * (n - 2) * T_STEPS, memory_usage_mb=2 * n * 4 / MB,
                        loop_count=2, branch_count=0), rtol=1e-4),
    W("reduction_sum", pow2(10, 26), lambda n: (rng.random(n, dtype=F32),),
      lambda a: a.sum(), lambda a: a.sum(), f_stream(1, 1), rtol=1e-3),
    W("sort", pow2(10, 24), lambda n: (rng.random(n, dtype=F32),),
      lambda a: np.sort(a), lambda a: cp.sort(a),
      lambda n, h: dict(input_size=n, operation_count=int(n * np.log2(n)), memory_usage_mb=2 * n * 4 / MB,
                        loop_count=3, branch_count=2)),
    W("histogram", pow2(10, 26), lambda n: (rng.integers(0, 256, n, dtype=np.int32),),
      lambda a: np.bincount(a, minlength=256), lambda a: cp.bincount(a, minlength=256),
      lambda n, h: dict(input_size=n, operation_count=n, memory_usage_mb=(n * 4 + 256 * 8) / MB,
                        loop_count=1, branch_count=0)),
    W("prefix_sum", pow2(10, 26), lambda n: (rng.random(n, dtype=F32),),
      lambda a: np.cumsum(a), lambda a: cp.cumsum(a), f_stream(1, 2), rtol=5e-3),
    W("spmv", pow2(8, 20), make_spmv,
      lambda A, x: A @ x, lambda A, x: A @ x, f_spmv,
      upload=lambda host: (cpsp.csr_matrix(host[0]), to_dev(host[1])), rtol=1e-3),
]
if DRY_RUN:
    for w in WORKLOADS: w.sizes = w.sizes[:3]
print({w.name: len(w.sizes) for w in WORKLOADS})

# ---------------- run the benchmark ----------------
def matches(w, cpu_res, gpu_res):
    c, g = np.asarray(cpu_res), np.asarray(gpu_res)
    if c.shape != g.shape: return False
    if w.rtol is None: return bool(np.array_equal(c, g))
    return bool(np.allclose(g, c, rtol=w.rtol, atol=w.rtol * max(1.0, float(np.abs(c).max()))))

rows = []
for w in WORKLOADS:
    for n in w.sizes:
        host = w.make(n)
        t0 = time.perf_counter(); cpu_res = w.cpu(*host); first_ms = (time.perf_counter() - t0) * 1e3   # also warms caches
        reps = choose_reps(first_ms)

        dev = w.upload(host); sync()
        ok = matches(w, cpu_res, w.download(w.gpu(*dev)))
        cpu_t, ker_t, e2e_t = time_interleaved(w, host, dev, reps)

        sk, klo, khi = boot_speedup(cpu_t, ker_t)
        se, elo, ehi = boot_speedup(cpu_t, e2e_t)
        f = w.feats(n, host)
        rows.append(dict(workload=w.name, size_param=n, **f, reps=reps,
                         cpu_ms_median=np.median(cpu_t), cpu_ms_q25=np.percentile(cpu_t, 25), cpu_ms_q75=np.percentile(cpu_t, 75),
                         gpu_kernel_ms_median=np.median(ker_t), gpu_e2e_ms_median=np.median(e2e_t),
                         speedup_kernel=sk, kernel_ci_lo=klo, kernel_ci_hi=khi, label_kernel=label(klo, khi),
                         speedup_e2e=se, e2e_ci_lo=elo, e2e_ci_hi=ehi, label_e2e=label(elo, ehi), results_match=ok))
        r = rows[-1]
        print(f"{w.name:14s} n={n:<9d} cpu={r['cpu_ms_median']:9.3f}ms gpu_kernel={r['gpu_kernel_ms_median']:9.3f}ms "
              f"gpu_e2e={r['gpu_e2e_ms_median']:9.3f}ms  kernel:{r['label_kernel']:4s} e2e:{r['label_e2e']:4s} "
              f"match={ok} reps={reps}", flush=True)
        if not ok: warnings.warn(f"{w.name} n={n}: GPU result differs from CPU result beyond tolerance")
        del host, dev, cpu_res; free_gpu()
    pd.DataFrame(rows).to_csv(OUT_CSV, index=False)      # saved after every workload so a crash loses little

df = pd.DataFrame(rows); df.to_csv(OUT_CSV, index=False)
json.dump(ENV | {"margin": MARGIN, "float_dtype": "float32", "stencil_steps": T_STEPS}, open("measured_env.json", "w"), indent=2)
print("\nsaved", OUT_CSV, "and measured_env.json;", len(df), "points")

# ---------------- summary ----------------
if DRY_RUN: print("DRY RUN: the tables and plot below are not real measurements.\n")
print("Mismatching CPU/GPU results:", int((~df.results_match).sum()), "of", len(df), "points (should be 0)\n")
order = {w.name: i for i, w in enumerate(WORKLOADS)}
for lab in ("label_e2e", "label_kernel"):
    print(lab, "(sizes ascending):")
    for name, g in sorted(df.groupby("workload"), key=lambda kv: order[kv[0]]):
        g = g.sort_values("size_param")
        print(f"  {name:14s}", " ".join(f"{x:4s}" for x in g[lab]))
    print()
print("Label counts, end-to-end:", df.label_e2e.value_counts().to_dict())
print("Label counts, kernel-only:", df.label_kernel.value_counts().to_dict())

import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
fig, axes = plt.subplots(2, 4, figsize=(18, 8)); axes = axes.ravel()
for ax, w in zip(axes, WORKLOADS):
    g = df[df.workload == w.name].sort_values("size_param")
    ax.loglog(g.size_param, g.cpu_ms_median, "o-", label="CPU")
    ax.loglog(g.size_param, g.gpu_kernel_ms_median, "s-", label="GPU kernel")
    ax.loglog(g.size_param, g.gpu_e2e_ms_median, "^-", label="GPU end-to-end")
    ax.set_title(w.name); ax.set_xlabel("size parameter"); ax.set_ylabel("median time (ms)"); ax.grid(True, which="both", alpha=.3)
axes[0].legend(); fig.tight_layout(); fig.savefig("measured_plot.png", dpi=130)
print("saved measured_plot.png")
