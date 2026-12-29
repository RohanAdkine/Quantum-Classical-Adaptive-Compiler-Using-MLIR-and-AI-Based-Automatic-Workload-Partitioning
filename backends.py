"""Backend prototypes. Each returns {status, kind, artifacts, notes, ...}.

status values:
  REAL      - produced and executed with real tools here (CPU/LLVM, GPU/CuPy NVRTC, QPU simulator)
  TEMPLATE  - source emitted from a template, NOT compiled (dependent/non-parallel C++ or no GPU available)
  UNSUPPORTED - no lowering exists for this input/target pair
"""
import json
import os
import re
import subprocess
import tempfile
import time

from frontend import LLVM_BIN, _tool, cpp_to_mlir, mlir_to_llvm_ir

BACKEND_NAME = {"CPU": "LLVM", "GPU": "CUDA", "Quantum": "OpenQASM"}

DRIVER = r'''#include <chrono>
#include <cstdio>
extern "C" void kernel();
int main() {
  auto t0 = std::chrono::steady_clock::now();
  kernel();
  auto t1 = std::chrono::steady_clock::now();
  std::printf("%.6f\n", std::chrono::duration<double, std::milli>(t1 - t0).count());
  return 0;
}
'''

SAFE_MATH_CALLS = {
    "sin", "sinf", "cos", "cosf", "tan", "tanf", "sqrt", "sqrtf", "fabs", "fabsf", "abs",
    "exp", "expf", "log", "logf", "log2", "log2f", "log10", "log10f", "pow", "powf",
    "fmax", "fmaxf", "fmin", "fminf", "floor", "floorf", "ceil", "ceilf", "round", "roundf",
    "fma", "fmaf", "min", "max",
}


def cpu_backend(src, defines, outdir, run=True):
    """C++ -> MLIR -> LLVM IR (via mlir-translate) -> native binary -> run. REAL."""
    os.makedirs(outdir, exist_ok=True)
    mlir, _ = cpp_to_mlir(src, defines, workdir=tempfile.mkdtemp(prefix="cpu_"))
    ll = mlir_to_llvm_ir(mlir)
    stem = os.path.splitext(os.path.basename(src))[0]
    p_mlir, p_ll = os.path.join(outdir, f"{stem}.mlir"), os.path.join(outdir, f"{stem}.from_mlir.ll")
    open(p_mlir, "w").write(mlir)
    open(p_ll, "w").write(ll)
    drv = os.path.join(outdir, "driver.cpp")
    open(drv, "w").write(DRIVER)
    exe = os.path.join(outdir, f"{stem}.cpu.bin")
    clang = os.path.join(LLVM_BIN, "clang++")
    has_main = bool(re.search(r"define\b.*@main\(", ll)) and not bool(re.search(r"define\b.*@kernel\(", ll))
    cmd = [clang, "-O0", p_ll, "-o", exe] if has_main else [clang, "-O0", drv, p_ll, "-o", exe]
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode != 0:
        return dict(status="FAILED", kind="LLVM", artifacts=[p_mlir, p_ll], notes=r.stderr[-600:])
    ms = None
    stdout_txt = None
    if run:
        if has_main:
            t0 = time.perf_counter()
            proc = subprocess.run([exe], input="", capture_output=True, text=True, timeout=15)
            ms = round((time.perf_counter() - t0) * 1e3, 3) if proc.returncode == 0 else None
            stdout_txt = proc.stdout[:1000] if proc.stdout else None
        else:
            proc = subprocess.run([exe], capture_output=True, text=True, timeout=120)
            ms = float(proc.stdout.strip()) if proc.returncode == 0 else None
    res = dict(status="REAL", kind="LLVM", artifacts=[p_mlir, p_ll, exe], runtime_ms=ms,
               notes="MLIR -> LLVM IR (mlir-translate) -> clang -O0 -> executed once on this CPU. Built at -O0 on purpose: the "
                     "standalone kernel has no observable output, so -O2 deletes it as dead code. Timing = unoptimised baseline, indicative only")
    if stdout_txt is not None:
        res["stdout"] = stdout_txt
    return res


CUDA_MATMUL_KERNEL = r'''#define N {N}
extern "C" __global__ void matmul(const double* A, const double* B, double* C) {{
  int i = blockIdx.y * blockDim.y + threadIdx.y;
  int j = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < N && j < N) {{
    double s = 0.0;
    for (int k = 0; k < N; k++) s += A[i * N + k] * B[k * N + j];
    C[i * N + j] = s;
  }}
}}
'''

CUDA_MATMUL = r'''// Dense CUDA matmul for N = {N} (compiled & executed via CuPy NVRTC when GPU is available)
#include <cuda_runtime.h>
''' + CUDA_MATMUL_KERNEL + r'''void run(const double* hA, const double* hB, double* hC) {{
  double *dA, *dB, *dC; size_t bytes = (size_t)N * N * sizeof(double);
  cudaMalloc(&dA, bytes); cudaMalloc(&dB, bytes); cudaMalloc(&dC, bytes);
  cudaMemcpy(dA, hA, bytes, cudaMemcpyHostToDevice); cudaMemcpy(dB, hB, bytes, cudaMemcpyHostToDevice);
  dim3 block(16, 16), grid((N + 15) / 16, (N + 15) / 16);
  matmul<<<grid, block>>>(dA, dB, dC);
  cudaMemcpy(hC, dC, bytes, cudaMemcpyDeviceToHost);
  cudaFree(dA); cudaFree(dB); cudaFree(dC);
}}
'''

CUDA_STENCIL_KERNEL = r'''#define N {N}
extern "C" __global__ void stencil_1d_step(const float* in, float* out) {{
  int i = blockIdx.x * blockDim.x + threadIdx.x + 1;
  if (i < N - 1) {{
    out[i] = 0.25f * in[i - 1] + 0.5f * in[i] + 0.25f * in[i + 1];
  }}
}}
'''

CUDA_STENCIL = r'''// 1D 3-point stencil for N = {N}, T = {T} (compiled & executed via CuPy NVRTC when GPU is available)
#include <cuda_runtime.h>
''' + CUDA_STENCIL_KERNEL + r'''void run(const float* hIn, float* hOut) {{
  float *dIn, *dOut; size_t bytes = (size_t)N * sizeof(float);
  cudaMalloc(&dIn, bytes); cudaMalloc(&dOut, bytes);
  cudaMemcpy(dIn, hIn, bytes, cudaMemcpyHostToDevice); cudaMemcpy(dOut, hIn, bytes, cudaMemcpyHostToDevice);
  dim3 block(256), grid((N - 2 + 255) / 256);
  for (int t = 0; t < {T}; t++) {{
    stencil_1d_step<<<grid, block>>>(dIn, dOut);
    float* tmp = dIn; dIn = dOut; dOut = tmp;
  }}
  cudaMemcpy(hOut, dIn, bytes, cudaMemcpyDeviceToHost);
  cudaFree(dIn); cudaFree(dOut);
}}
'''

CUDA_SKELETON = r'''// TEMPLATE / SKELETON (not compiled here): the outermost loop of `kernel()` mapped to GPU threads.
// {reason}
#include <cuda_runtime.h>
#define N {N}
__global__ void kernel_gpu(/* device pointers to the arrays used by kernel() */) {{
  int idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx < N) {{
    // TODO: body of the outermost loop iteration `idx` goes here
  }}
}}
// launch: kernel_gpu<<<(N + 255) / 256, 256>>>(...);
'''


def _gpu_name(cp):
    name = cp.cuda.runtime.getDeviceProperties(0)["name"]
    return name.decode() if isinstance(name, bytes) else str(name)


def _run_cuda_matmul(n):
    import cupy as cp
    import numpy as np
    if cp.cuda.runtime.getDeviceCount() < 1:
        raise RuntimeError("no CUDA GPU device detected")
    if n > 4096:
        raise RuntimeError(f"N={n} skipped for safety (>4096)")
    kern = cp.RawKernel(CUDA_MATMUL_KERNEL.format(N=n), "matmul")
    block = (16, 16)
    grid = ((n + 15) // 16, (n + 15) // 16)
    hA = np.ones((n, n), dtype=np.float64)
    hB = np.ones((n, n), dtype=np.float64)
    dA, dB, dC = cp.asarray(hA), cp.asarray(hB), cp.zeros((n, n), dtype=cp.float64)
    kern(grid, block, (dA, dB, dC))
    cp.cuda.Device().synchronize()
    t0 = time.perf_counter()
    dA, dB, dC = cp.asarray(hA), cp.asarray(hB), cp.zeros((n, n), dtype=cp.float64)
    ev0, ev1 = cp.cuda.Event(), cp.cuda.Event()
    ev0.record()
    kern(grid, block, (dA, dB, dC))
    ev1.record()
    ev1.synchronize()
    kernel_ms = float(cp.cuda.get_elapsed_time(ev0, ev1))
    _ = cp.asnumpy(dC)
    e2e_ms = (time.perf_counter() - t0) * 1e3
    gpu_name = _gpu_name(cp)
    del dA, dB, dC
    cp.get_default_memory_pool().free_all_blocks()
    return kernel_ms, e2e_ms, gpu_name


def _run_cuda_stencil(n, t_steps):
    import cupy as cp
    import numpy as np
    if cp.cuda.runtime.getDeviceCount() < 1:
        raise RuntimeError("no CUDA GPU device detected")
    if n > 16_777_216 or t_steps > 10_000:
        raise RuntimeError(f"N={n}, T={t_steps} skipped for safety")
    kern = cp.RawKernel(CUDA_STENCIL_KERNEL.format(N=n), "stencil_1d_step")
    block = (256,)
    grid = ((n - 2 + 255) // 256,)
    hIn = np.ones(n, dtype=np.float32)
    dIn, dOut = cp.asarray(hIn), cp.asarray(hIn)
    kern(grid, block, (dIn, dOut))
    cp.cuda.Device().synchronize()
    t0 = time.perf_counter()
    dIn, dOut = cp.asarray(hIn), cp.asarray(hIn)
    ev0, ev1 = cp.cuda.Event(), cp.cuda.Event()
    ev0.record()
    for _ in range(t_steps):
        kern(grid, block, (dIn, dOut))
        dIn, dOut = dOut, dIn
    ev1.record()
    ev1.synchronize()
    kernel_ms = float(cp.cuda.get_elapsed_time(ev0, ev1))
    _ = cp.asnumpy(dIn)
    e2e_ms = (time.perf_counter() - t0) * 1e3
    gpu_name = _gpu_name(cp)
    del dIn, dOut
    cp.get_default_memory_pool().free_all_blocks()
    return kernel_ms, e2e_ms, gpu_name


# ----------------------------------------------------------------------------- Clang-AST auto-CUDA lowering
_ARRAY_TY_RE = re.compile(r"^(?:const\s+)?(double|float|int|long|unsigned int|unsigned long|short|char|bool)\s*((?:\[\d+\])+)$")
_SCALAR_NP = {"double": "float64", "float": "float32", "int": "int32", "long": "int64",
              "unsigned int": "uint32", "unsigned long": "uint64", "short": "int16", "char": "int8", "bool": "bool_"}


def _unwrap(node):
    while isinstance(node, dict) and node.get("kind") in ("ImplicitCastExpr", "ParenExpr", "ConstantExpr", "ExprWithCleanups"):
        inner = node.get("inner") or []
        if not inner:
            break
        node = inner[0]
    return node


def _eval_int(node):
    node = _unwrap(node)
    if not isinstance(node, dict):
        return None
    k = node.get("kind")
    if k == "IntegerLiteral":
        return int(node["value"])
    if k == "UnaryOperator":
        v = _eval_int((node.get("inner") or [None])[0])
        if v is None:
            return None
        op = node.get("opcode")
        return -v if op == "-" else (v if op == "+" else None)
    if k == "BinaryOperator":
        ch = node.get("inner") or []
        if len(ch) != 2:
            return None
        a, b = _eval_int(ch[0]), _eval_int(ch[1])
        if a is None or b is None:
            return None
        op = node.get("opcode")
        if op == "+": return a + b
        if op == "-": return a - b
        if op == "*": return a * b
        if op == "/" and b != 0: return int(a / b)
    return None


def _parse_for_header(for_node):
    """Extract (idx_var, lo, step, n_iters) from a canonical constant-bound ForStmt, or None."""
    ch = for_node.get("inner") or []
    if len(ch) < 4:
        return None
    init, _, cond, inc, body = ch[0], ch[1], ch[2], ch[3], ch[4] if len(ch) > 4 else None
    if body is None:
        return None

    idx_name, lo = None, None
    if init.get("kind") == "DeclStmt" and len(init.get("inner") or []) == 1:
        vd = init["inner"][0]
        if vd.get("kind") == "VarDecl" and vd.get("inner"):
            idx_name = vd.get("name")
            lo = _eval_int(vd["inner"][0])
    elif init.get("kind") == "BinaryOperator" and init.get("opcode") == "=":
        lhs, rhs = _unwrap(init["inner"][0]), init["inner"][1]
        if lhs.get("kind") == "DeclRefExpr":
            idx_name = (lhs.get("referencedDecl") or {}).get("name")
            lo = _eval_int(rhs)
    if not idx_name or lo is None:
        return None

    step = None
    inc_u = _unwrap(inc)
    if inc_u.get("kind") == "UnaryOperator":
        ref = _unwrap((inc_u.get("inner") or [None])[0])
        if ref.get("kind") == "DeclRefExpr" and (ref.get("referencedDecl") or {}).get("name") == idx_name:
            if inc_u.get("opcode") == "++": step = 1
            elif inc_u.get("opcode") == "--": step = -1
    elif inc_u.get("kind") == "CompoundAssignOperator":
        ref = _unwrap((inc_u.get("inner") or [None])[0])
        val = _eval_int((inc_u.get("inner") or [None, None])[1])
        if ref.get("kind") == "DeclRefExpr" and (ref.get("referencedDecl") or {}).get("name") == idx_name and val:
            if inc_u.get("opcode") == "+=": step = val
            elif inc_u.get("opcode") == "-=": step = -val
    if not step:
        return None

    cond_u = _unwrap(cond)
    if cond_u.get("kind") != "BinaryOperator" or len(cond_u.get("inner") or []) != 2:
        return None
    lhs_c, rhs_c = _unwrap(cond_u["inner"][0]), cond_u["inner"][1]
    if lhs_c.get("kind") != "DeclRefExpr" or (lhs_c.get("referencedDecl") or {}).get("name") != idx_name:
        return None
    hi = _eval_int(rhs_c)
    op = cond_u.get("opcode")
    if hi is None:
        return None

    n_iters = None
    if op == "<" and step > 0:
        n_iters = max(0, (hi - lo + step - 1) // step)
    elif op == "<=" and step > 0:
        n_iters = max(0, (hi - lo) // step + 1)
    elif op == ">" and step < 0:
        n_iters = max(0, (lo - hi + (-step) - 1) // (-step))
    elif op == ">=" and step < 0:
        n_iters = max(0, (lo - hi) // (-step) + 1)
    elif op == "!=" and (hi - lo) % step == 0 and (hi - lo) // step >= 0:
        n_iters = (hi - lo) // step
    if n_iters is None or n_iters <= 0:
        return None
    return idx_name, lo, step, n_iters, body


def _subscript_chain(node):
    """Return (base_var_name, [idx_expr_nodes...]) if node is arr[e0][e1]..., else None."""
    idxs = []
    cur = _unwrap(node)
    while isinstance(cur, dict) and cur.get("kind") == "ArraySubscriptExpr":
        ch = cur.get("inner") or []
        if len(ch) != 2:
            return None
        idxs.append(ch[1])
        cur = _unwrap(ch[0])
    if isinstance(cur, dict) and cur.get("kind") == "DeclRefExpr":
        return (cur.get("referencedDecl") or {}).get("name"), list(reversed(idxs))
    return None


def _is_affine_of_idx(expr, idx_name):
    """Return (True, offset) if expr is `idx_name` or `idx_name +/- const`, else (False, None)."""
    e = _unwrap(expr)
    if not isinstance(e, dict):
        return False, None
    if e.get("kind") == "DeclRefExpr" and (e.get("referencedDecl") or {}).get("name") == idx_name:
        return True, 0
    if e.get("kind") == "BinaryOperator" and e.get("opcode") in ("+", "-"):
        ch = e.get("inner") or []
        if len(ch) == 2:
            ok_l, _ = _is_affine_of_idx(ch[0], idx_name)
            c_r = _eval_int(ch[1])
            if ok_l and c_r is not None:
                return True, (c_r if e.get("opcode") == "+" else -c_r)
    return False, None


def _analyse_parallel_body(body_node, idx_name, global_arrays):
    """Verify loop body is race-free under parallelizing `idx_name`. Returns (ok, reason, used_arrays)."""
    locals_set = {idx_name}
    written = {}   # array -> set of (dim_pos, offset)
    reads = {}     # array -> list of [expr_nodes...]
    used_arrays = set()

    def walk(node, loop_depth=0):
        if not isinstance(node, dict):
            return None
        k = node.get("kind")
        if k in ("WhileStmt", "DoStmt", "GotoStmt", "ReturnStmt", "LabelStmt", "CXXThrowExpr"):
            return f"contains unsupported control flow ({k})"
        if k in ("BreakStmt", "ContinueStmt") and loop_depth == 0:
            return f"outer loop contains {k}"
        if k == "VarDecl" and node.get("name"):
            locals_set.add(node["name"])
        if k == "CallExpr":
            ch = node.get("inner") or []
            fn = _unwrap(ch[0]) if ch else {}
            fname = (fn.get("referencedDecl") or {}).get("name", "") if fn.get("kind") == "DeclRefExpr" else ""
            if fname not in SAFE_MATH_CALLS and not fname.startswith("__builtin_"):
                return f"calls non-device function '{fname or '?'}'"

        # Detect writes
        if k == "BinaryOperator" and node.get("opcode") == "=" or k == "CompoundAssignOperator":
            lhs = (node.get("inner") or [None])[0]
            sub = _subscript_chain(lhs)
            if sub:
                arr, idxs = sub
                if arr in global_arrays:
                    used_arrays.add(arr)
                    match = [(d, _is_affine_of_idx(ex, idx_name)) for d, ex in enumerate(idxs)]
                    valid = [(d, off) for d, (ok, off) in match if ok]
                    if not valid:
                        return f"write to '{arr}' does not partition across '{idx_name}'"
                    written.setdefault(arr, set()).update(valid)
            else:
                lu = _unwrap(lhs)
                if lu.get("kind") == "DeclRefExpr":
                    vname = (lu.get("referencedDecl") or {}).get("name")
                    if vname not in locals_set:
                        return f"writes shared variable '{vname}'"
            rhs = (node.get("inner") or [None, None])[1]
            if k == "CompoundAssignOperator" and sub and sub[0] in global_arrays:
                reads.setdefault(sub[0], []).append(sub[1])
            err = walk(rhs, loop_depth)
            if err:
                return err
            if sub:
                for ex in sub[1]:
                    err = walk(ex, loop_depth)
                    if err:
                        return err
            return None

        if k == "UnaryOperator" and node.get("opcode") in ("++", "--"):
            arg = (node.get("inner") or [None])[0]
            sub = _subscript_chain(arg)
            if sub and sub[0] in global_arrays:
                arr, idxs = sub
                used_arrays.add(arr)
                valid = [(d, off) for d, ex in enumerate(idxs) for ok, off in [_is_affine_of_idx(ex, idx_name)] if ok]
                if not valid:
                    return f"in-place update on '{arr}' does not partition across '{idx_name}'"
                written.setdefault(arr, set()).update(valid)
                reads.setdefault(arr, []).append(idxs)
                return None
            au = _unwrap(arg)
            if au.get("kind") == "DeclRefExpr":
                vname = (au.get("referencedDecl") or {}).get("name")
                if vname not in locals_set:
                    return f"updates shared variable '{vname}'"

        if k == "ArraySubscriptExpr":
            sub = _subscript_chain(node)
            if sub and sub[0] in global_arrays:
                used_arrays.add(sub[0])
                reads.setdefault(sub[0], []).append(sub[1])
                for ex in sub[1]:
                    err = walk(ex, loop_depth)
                    if err:
                        return err
                return None

        if k == "DeclRefExpr":
            vname = (node.get("referencedDecl") or {}).get("name")
            if vname in global_arrays:
                used_arrays.add(vname)

        nxt_depth = loop_depth + (1 if k == "ForStmt" else 0)
        for ch in node.get("inner") or []:
            err = walk(ch, nxt_depth)
            if err:
                return err
        return None

    err = walk(body_node, 0)
    if err:
        return False, err, set()
    if not written:
        return False, "loop performs no global array writes", set()

    # Race check: any array that is BOTH read and written must only be read at the same (dim, off) as it is written
    for arr, w_locs in written.items():
        if len(w_locs) > 1:
            return False, f"multiple write patterns on '{arr}'", set()
        w_dim, w_off = next(iter(w_locs))
        for r_idxs in reads.get(arr, []):
            if w_dim >= len(r_idxs):
                return False, f"inconsistent dimensions on '{arr}'", set()
            ok, r_off = _is_affine_of_idx(r_idxs[w_dim], idx_name)
            if not ok or r_off != w_off:
                return False, f"loop-carried read/write dependency on '{arr}'", set()

    return True, "ok", used_arrays


def _ast_span_text(node, pre_text):
    r = node.get("range") or {}
    b, e = r.get("begin") or {}, r.get("end") or {}
    bo, eo, tl = b.get("offset"), e.get("offset"), e.get("tokLen", 0)
    if bo is None or eo is None:
        return None
    return pre_text[bo:eo + tl]


def _collect_top_decls(tu_node):
    decls = []
    for ch in tu_node.get("inner") or []:
        if ch.get("kind") == "LinkageSpecDecl":
            decls.extend(ch.get("inner") or [])
        else:
            decls.append(ch)
    return decls


def _try_auto_cuda_from_cpp(src, defines):
    """Attempt general Clang-AST -> CUDA lowering for data-parallel C++ kernels.

    Returns dict(cuda_source, kernels=[(name, n_iters, arrays)], arrays=global_arrays) or (None, reason).
    """
    clang = _tool("clang++")
    def_flags = [f"-D{k}={v}" for k, v in (defines or {}).items()]
    pre = subprocess.run([clang, "-E", "-P"] + def_flags + [src], capture_output=True, text=True)
    if pre.returncode != 0:
        return None, "preprocess failed"
    pre_text = pre.stdout

    with tempfile.NamedTemporaryFile("w", suffix=".cpp", delete=False) as tf:
        tf.write(pre_text)
        pre_path = tf.name
    try:
        dump = subprocess.run([clang, "-fsyntax-only", "-Xclang", "-ast-dump=json", pre_path],
                              capture_output=True, text=True)
    finally:
        os.unlink(pre_path)
    if dump.returncode != 0 or not dump.stdout.strip():
        return None, "AST parse failed"

    tu = json.loads(dump.stdout)
    decls = _collect_top_decls(tu)
    global_arrays = {}
    kernel_fn = None
    for d in decls:
        if d.get("kind") == "VarDecl" and d.get("name"):
            m = _ARRAY_TY_RE.match(d.get("type", {}).get("qualType", ""))
            if m:
                ctype, dims_s = m.group(1), m.group(2)
                dims = [int(x) for x in re.findall(r"\[(\d+)\]", dims_s)]
                if ctype in _SCALAR_NP and dims:
                    global_arrays[d["name"]] = {"ctype": ctype, "np_dtype": _SCALAR_NP[ctype], "dims": dims}
        elif d.get("kind") == "FunctionDecl" and d.get("name") == "kernel" and d.get("inner"):
            kernel_fn = d

    if not kernel_fn:
        return None, "no kernel() function found"
    comp = next((c for c in kernel_fn.get("inner") or [] if c.get("kind") == "CompoundStmt"), None)
    if not comp:
        return None, "kernel() has no compound body"

    preamble_lines = []
    for_stmts = []
    for stmt in comp.get("inner") or []:
        if stmt.get("kind") == "DeclStmt" and not for_stmts:
            txt = _ast_span_text(stmt, pre_text)
            if txt:
                preamble_lines.append(txt if txt.rstrip().endswith(";") else txt + ";")
        elif stmt.get("kind") == "ForStmt":
            for_stmts.append(stmt)
        else:
            return None, f"unsupported top-level statement ({stmt.get('kind')}) in kernel()"

    if not for_stmts:
        return None, "no top-level parallel for-loop found"

    kernels_spec = []
    cu_parts = [
        "// AUTO-GENERATED CUDA KERNELS from C++ AST (compiled & executed via CuPy NVRTC)",
        "#include <cuda_runtime.h>",
        "",
    ]
    for k_idx, fstmt in enumerate(for_stmts):
        hdr = _parse_for_header(fstmt)
        if not hdr:
            return None, "loop bounds are data-dependent or non-canonical"
        idx_name, lo, step, n_iters, body = hdr
        ok, reason, used_arrays = _analyse_parallel_body(body, idx_name, global_arrays)
        if not ok:
            return None, reason
        body_txt = _ast_span_text(body, pre_text)
        if not body_txt:
            return None, "could not extract loop body source"
        if body.get("kind") != "CompoundStmt":
            body_txt = "{\n    " + body_txt.rstrip(";") + ";\n  }"

        arr_list = sorted(used_arrays)
        params = ", ".join(f"{global_arrays[a]['ctype']}* {a}_raw" for a in arr_list)
        k_name = f"kernel_gpu_{k_idx}"
        idx_expr = f"{lo} + _tid" if step == 1 else f"{lo} + _tid * ({step})"
        decls_cuda = []
        for a in arr_list:
            info = global_arrays[a]
            if len(info["dims"]) == 1:
                decls_cuda.append(f"  {info['ctype']}* {a} = {a}_raw;")
            else:
                tail = "".join(f"[{d}]" for d in info["dims"][1:])
                decls_cuda.append(f"  {info['ctype']} (*{a}){tail} = ({info['ctype']} (*){tail}){a}_raw;")
        pre_block = "\n  ".join(preamble_lines)
        cu_parts.append(
            f'extern "C" __global__ void {k_name}({params}) {{\n'
            f"  int _tid = blockIdx.x * blockDim.x + threadIdx.x;\n"
            f"  if (_tid >= {n_iters}) return;\n"
            f"  int {idx_name} = {idx_expr};\n"
            + ("\n".join(decls_cuda) + "\n" if decls_cuda else "")
            + (f"  {pre_block}\n" if pre_block else "")
            + f"  {body_txt}\n"
            f"}}\n"
        )
        kernels_spec.append({"name": k_name, "n_iters": n_iters, "arrays": arr_list})

    return {"cuda_source": "\n".join(cu_parts), "kernels": kernels_spec, "arrays": global_arrays}, "ok"


def _run_auto_cuda(plan):
    import cupy as cp
    import numpy as np
    if cp.cuda.runtime.getDeviceCount() < 1:
        raise RuntimeError("no CUDA GPU device detected")
    total_bytes = sum(int(np.prod(info["dims"])) * np.dtype(info["np_dtype"]).itemsize for info in plan["arrays"].values())
    if total_bytes > 1_000_000_000:
        raise RuntimeError(f"footprint {total_bytes / (1 << 20):.1f} MiB exceeds 1 GiB safety cap")

    mod = cp.RawModule(code=plan["cuda_source"])
    compiled = [(mod.get_function(k["name"]), ((k["n_iters"] + 255) // 256,), (256,), k["arrays"]) for k in plan["kernels"]]

    host_bufs = {a: np.ones(info["dims"], dtype=getattr(np, info["np_dtype"])) for a, info in plan["arrays"].items()}
    # Warmup
    dev_bufs = {a: cp.asarray(arr) for a, arr in host_bufs.items()}
    for fn, grid, block, arrs in compiled:
        fn(grid, block, tuple(dev_bufs[a] for a in arrs))
    cp.cuda.Device().synchronize()

    # Timed kernel + e2e
    t0 = time.perf_counter()
    dev_bufs = {a: cp.asarray(arr) for a, arr in host_bufs.items()}
    ev0, ev1 = cp.cuda.Event(), cp.cuda.Event()
    ev0.record()
    for fn, grid, block, arrs in compiled:
        fn(grid, block, tuple(dev_bufs[a] for a in arrs))
    ev1.record()
    ev1.synchronize()
    kernel_ms = float(cp.cuda.get_elapsed_time(ev0, ev1))
    for a in dev_bufs:
        _ = cp.asnumpy(dev_bufs[a])
    e2e_ms = (time.perf_counter() - t0) * 1e3
    gpu_name = _gpu_name(cp)
    del dev_bufs
    cp.get_default_memory_pool().free_all_blocks()
    return kernel_ms, e2e_ms, gpu_name


def gpu_backend(src, defines, outdir, features):
    os.makedirs(outdir, exist_ok=True)
    stem = os.path.splitext(os.path.basename(src))[0]
    path = os.path.join(outdir, f"{stem}.gpu.cu")
    n = features["input_size"]
    ops = features["operation_count"]
    is_matmul = features["loop_count"] == 3 and features["branch_count"] == 0 and ops == 2 * n ** 3
    is_stencil = features["loop_count"] == 2 and features["branch_count"] == 0 and n > 2 and ops > 0 and ops % (5 * (n - 2)) == 0

    if is_matmul:
        open(path, "w").write(CUDA_MATMUL.format(N=n))
        try:
            kms, ems, gname = _run_cuda_matmul(n)
            return dict(status="REAL", kind="CUDA", artifacts=[path], runtime_ms=kms, e2e_ms=ems, gpu_name=gname,
                        notes=f"recognised as dense matmul -> compiled with CuPy NVRTC and executed on {gname}")
        except Exception as exc:
            return dict(status="TEMPLATE", kind="CUDA", artifacts=[path],
                        notes=f"recognised as dense matmul -> full CUDA kernel template; not executed ({str(exc)[:180]})")

    if is_stencil:
        t_steps = ops // (5 * (n - 2))
        open(path, "w").write(CUDA_STENCIL.format(N=n, T=t_steps))
        try:
            kms, ems, gname = _run_cuda_stencil(n, t_steps)
            return dict(status="REAL", kind="CUDA", artifacts=[path], runtime_ms=kms, e2e_ms=ems, gpu_name=gname,
                        notes=f"recognised as 1D 3-point stencil (T={t_steps}) -> compiled with CuPy NVRTC and executed on {gname}")
        except Exception as exc:
            return dict(status="TEMPLATE", kind="CUDA", artifacts=[path],
                        notes=f"recognised as 1D 3-point stencil -> full CUDA kernel template; not executed ({str(exc)[:180]})")

    plan, reason = _try_auto_cuda_from_cpp(src, defines)
    if plan is not None:
        open(path, "w").write(plan["cuda_source"])
        try:
            kms, ems, gname = _run_auto_cuda(plan)
            k_count = len(plan["kernels"])
            return dict(status="REAL", kind="CUDA", artifacts=[path], runtime_ms=kms, e2e_ms=ems, gpu_name=gname,
                        notes=f"auto-lowered {k_count} data-parallel C++ loop(s) via Clang AST -> compiled with CuPy NVRTC and executed on {gname}")
        except Exception as exc:
            return dict(status="TEMPLATE", kind="CUDA", artifacts=[path],
                        notes=f"auto-lowered CUDA kernel generated, but not executed ({str(exc)[:180]})")

    open(path, "w").write(CUDA_SKELETON.format(N=n, reason=f"Auto-parallelization skipped: {reason}"))
    return dict(status="TEMPLATE", kind="CUDA", artifacts=[path],
                notes=f"thread-mapped CUDA skeleton only; not compiled ({reason})")


def qpu_backend(qasm_text, outdir, name="circuit", shots=1024):
    """Validate with Qiskit, export OpenQASM 3, run on the Aer simulator. REAL (simulator, not hardware)."""
    os.makedirs(outdir, exist_ok=True)
    from qiskit import QuantumCircuit, qasm3, transpile
    from qiskit_aer import AerSimulator
    from qasm_features import qasm3_to_qasm2_fallback

    is_qasm3 = "OPENQASM 3" in qasm_text or bool(re.search(r"^\s*(qubit|bit)\b", qasm_text, re.M))
    if is_qasm3:
        try:
            qc = qasm3.loads(qasm_text)
        except Exception:
            qc = QuantumCircuit.from_qasm_str(qasm3_to_qasm2_fallback(qasm_text))
    else:
        qc = QuantumCircuit.from_qasm_str(qasm_text)
    p3 = os.path.join(outdir, f"{name}.qasm3")
    open(p3, "w").write(qasm3.dumps(qc))
    res = dict(status="REAL", kind="OpenQASM", artifacts=[p3], qubits=qc.num_qubits, gates=qc.size(), depth=qc.depth())
    if qc.num_qubits <= 20:
        sim = AerSimulator()
        run_qc = qc.copy()
        if not run_qc.num_clbits:
            run_qc.measure_all()
        counts = sim.run(transpile(run_qc, sim), shots=shots).result().get_counts()
        top = sorted(counts.items(), key=lambda kv: -kv[1])[:5]
        res.update(counts_top5=top, shots=shots, notes="executed on qiskit-aer simulator (no real quantum hardware)")
    else:
        res["notes"] = "circuit >20 qubits: exported to OpenQASM 3 but not simulated"
    return res


def unsupported(reason):
    return dict(status="UNSUPPORTED", kind=None, artifacts=[], notes=reason)
