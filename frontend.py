"""C++ -> MLIR frontend.

Pipeline (all real tools, nothing mocked):
    clang++ -O0 (no optnone)  ->  LLVM IR
    opt mem2reg,instcombine,simplifycfg  ->  clean SSA LLVM IR
    mlir-translate --import-llvm  ->  MLIR (LLVM dialect)

NOTE: this is the "LLVM dialect" route, not Polygeist/affine. Loops are therefore recovered from the CFG
(see features.py) instead of being explicit affine.for / scf.for ops.
"""
import os
import shutil
import subprocess
import tempfile

LLVM_BIN = os.environ.get("LLVM_BIN", "/usr/lib/llvm-18/bin")


def _tool(name):
    p = os.path.join(LLVM_BIN, name)
    if os.path.exists(p):
        return p
    found = shutil.which(name)
    if not found:
        raise RuntimeError(f"required tool '{name}' not found (set LLVM_BIN, see setup steps)")
    return found


def _run(cmd, **kw):
    r = subprocess.run(cmd, capture_output=True, text=True, **kw)
    if r.returncode != 0:
        raise RuntimeError(f"command failed: {' '.join(cmd)}\n{r.stderr.strip()}")
    return r


def cpp_to_llvm_ir(src, defines=None, workdir=None):
    """C++ source -> cleaned LLVM IR text."""
    workdir = workdir or tempfile.mkdtemp(prefix="frontend_")
    raw, clean = os.path.join(workdir, "raw.ll"), os.path.join(workdir, "clean.ll")
    cmd = [_tool("clang++"), "-O0", "-Xclang", "-disable-O0-optnone", "-S", "-emit-llvm", "-o", raw]
    cmd += [f"-D{k}={v}" for k, v in (defines or {}).items()]
    _run(cmd + [src])
    try:
        _run([_tool("opt"), "-passes=mem2reg,instcombine,simplifycfg", "-S", raw, "-o", clean])
    except RuntimeError as exc:
        if "Instruction Combining did not reach a fixpoint" not in str(exc):
            raise
        # LLVM 18 opt occasionally aborts on STL-heavy C++ (e.g. std::vector/std::sort) inside instcombine;
        # retrying without instcombine preserves valid SSA IR without altering CFG structure.
        _run([_tool("opt"), "-passes=mem2reg,simplifycfg", "-S", raw, "-o", clean])
    return open(clean).read(), clean


def cpp_to_mlir(src, defines=None, workdir=None):
    """C++ source -> (MLIR text in LLVM dialect, path of the clean .ll used)."""
    ll_text, ll_path = cpp_to_llvm_ir(src, defines, workdir)
    r = _run([_tool("mlir-translate"), "--import-llvm", ll_path])
    return r.stdout, ll_path


def mlir_to_llvm_ir(mlir_text):
    """MLIR (LLVM dialect) -> LLVM IR text, via mlir-translate (round trip proves the MLIR is real)."""
    with tempfile.NamedTemporaryFile("w", suffix=".mlir", delete=False) as f:
        f.write(mlir_text)
        path = f.name
    try:
        return _run([_tool("mlir-translate"), "--mlir-to-llvmir", path]).stdout
    finally:
        os.unlink(path)
