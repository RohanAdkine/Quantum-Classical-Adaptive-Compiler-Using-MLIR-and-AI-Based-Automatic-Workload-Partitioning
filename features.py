"""Static feature extraction from MLIR (LLVM dialect text).

Produces the same 5 features the classifier was trained on:
  input_size, operation_count, loop_count, branch_count, memory_usage_mb

FEATURE DEFINITIONS (calibrated against the 3 dataset rows visible in the notebook head:
matrix_multiplication n64 -> ops 524288 (=2*n^3), loops 3, branches 0, mem 0.09375 MiB (=3*n^2*8 B)):
  loop_count       natural loops found in the CFG (back edges).
  branch_count     conditional branches that are NOT the exit test of a detected loop header
                   (i.e. data-dependent `if`s).
  operation_count  ESTIMATED DYNAMIC compute ops = sum over blocks of (static compute ops in block) x
                   (product of trip counts of enclosing loops). fmuladd counts 2. Loop-control
                   (induction update + exit compare) and address arithmetic are excluded.
  memory_usage_mb  total bytes of global/static arrays (+ stack arrays) / 2^20.
  input_size       the leading dimension shared by most arrays (the problem size N).

LIMITS (reported in `warnings` / `confidence`):
  * Trip counts must be compile-time constants. Data-dependent loops (while, CSR graph traversal)
    fall back to `default_trip` and confidence becomes "low".
  * The dataset's operation_count for data-dependent workloads (quicksort, bfs) is an analytic
    cost-model value, which a static pass cannot reproduce exactly.
"""
import re
from collections import Counter, defaultdict

SIZEOF = {"i1": 1, "i8": 1, "i16": 2, "i32": 4, "i64": 8, "f16": 2, "bf16": 2, "f32": 4, "f64": 8, "ptr": 8,
          "!llvm.ptr": 8, "i128": 16}

ARITH = {"add", "sub", "mul", "sdiv", "udiv", "srem", "urem", "shl", "lshr", "ashr", "and", "or", "xor",
         "fadd", "fsub", "fmul", "fdiv", "frem", "fneg", "icmp", "fcmp", "select"}
INTR_ONE = {"sqrt", "exp", "exp2", "log", "log2", "log10", "sin", "cos", "pow", "fabs", "maxnum", "minnum",
            "smax", "smin", "umax", "umin", "abs", "floor", "ceil", "round", "trunc"}
INTR_TWO = {"fmuladd", "fma"}
ADDR_OK_USERS = {"zext", "sext", "trunc", "bitcast", "getelementptr", "inttoptr", "ptrtoint"}
CAST = ADDR_OK_USERS - {"getelementptr"}


# ----------------------------------------------------------------------------- parsing
def _type_bytes(t):
    t = t.strip()
    m = re.match(r"(?:!llvm\.)?array<(\d+) x (.+)>$", t)
    if m:
        return int(m.group(1)) * _type_bytes(m.group(2))
    return SIZEOF.get(t, 8)


def _leading_dim(t):
    m = re.match(r"!llvm\.array<(\d+) x ", t.strip())
    return int(m.group(1)) if m else None


def _split_ops(s):
    return [x.strip() for x in s.split(",") if x.strip()]


SUCC_RE = re.compile(r"\^(bb\d+)(?:\(([^)]*)\))?")


def _parse_succs(line):
    out = []
    for m in SUCC_RE.finditer(line):
        args = []
        if m.group(2):
            left = m.group(2).split(" : ")[0]
            args = _split_ops(left)
        out.append((m.group(1), args))
    return out


class Func:
    def __init__(self, name):
        self.name = name
        self.blocks = {}       # name -> dict(args=[..], ops=[..], term=..., succs=[(blk,[operands])])
        self.order = []
        self.consts = {}       # %v -> python number
        self.defs = {}         # %v -> op dict
        self.uses = defaultdict(list)  # %v -> [op dict]


def parse_module(text):
    funcs, globals_ = [], []
    lines = text.splitlines()
    i = 0
    while i < len(lines):
        ln = lines[i]
        if "llvm.mlir.global" in ln and " : " in ln and "external" not in ln.split("@")[0]:
            m = re.search(r"@([\w$.]+)", ln)
            ty = ln.rsplit(" : ", 1)[1].strip()
            globals_.append((m.group(1) if m else "?", ty))
        m = re.match(r"\s*llvm\.func @([\w$.]+)\(", ln)
        if m and ln.rstrip().endswith("{"):
            f = Func(m.group(1))
            cur = None
            i += 1
            while i < len(lines) and not re.match(r"^  \}\s*$", lines[i]):
                s = lines[i].strip()
                bm = re.match(r"\^(bb\d+)(?:\(([^)]*)\))?:", s)
                if bm:
                    args = [a.split(":")[0].strip() for a in _split_ops(bm.group(2) or "")]
                    cur = dict(name=bm.group(1), args=args, ops=[], succs=[], cond=None)
                    f.blocks[cur["name"]] = cur
                    f.order.append(cur["name"])
                elif s and not s.startswith("//"):
                    if cur is None:
                        cur = dict(name="bb0", args=[], ops=[], succs=[], cond=None)
                        f.blocks["bb0"] = cur
                        f.order.append("bb0")
                    _parse_op(f, cur, s)
                i += 1
            funcs.append(f)
        i += 1
    return funcs, globals_


def _parse_op(f, blk, s):
    s = re.sub(r"\s*//.*$", "", s)
    res, rest = None, s
    m = re.match(r"(%[\w#]+)\s*=\s*(.*)$", s)
    if m:
        res, rest = m.group(1), m.group(2)
    om = re.match(r"llvm\.(?:intr\.)?([\w.]+)", rest)
    if not om:
        return
    name = om.group(1)
    is_intr = rest.startswith("llvm.intr.")
    op = dict(res=res, name=name, intr=is_intr, text=rest, block=blk["name"],
              operands=re.findall(r"%[\w#]+", rest.split("//")[0]))
    if name == "mlir.constant":
        cm = re.match(r"llvm\.mlir\.constant\(([-\w.+e]+)\s*:\s*(\w+)\)", rest)
        if cm:
            try:
                v = float(cm.group(1)) if cm.group(2).startswith("f") else int(cm.group(1))
                f.consts[res] = v
            except ValueError:
                pass
    if name in ("br", "cond_br", "switch"):
        blk["succs"] = _parse_succs(rest)
        op["operands"] = []
        if name == "cond_br":
            blk["cond"] = re.match(r"llvm\.cond_br\s+(%[\w#]+)", rest).group(1)
        blk["term"] = name
    elif name == "return":
        blk["term"] = "return"
    blk["ops"].append(op)
    if res:
        f.defs[res] = op
    for o in op["operands"]:
        f.uses[o].append(op)


# ----------------------------------------------------------------------------- CFG analysis
def find_loops(f):
    """Natural loops from DFS back edges. Returns list of dict(header, latches, body)."""
    entry = f.order[0]
    color, back = {}, []

    def dfs(u):
        color[u] = 1
        for v, _ in f.blocks[u]["succs"]:
            if color.get(v) == 1:
                back.append((u, v))
            elif v not in color:
                dfs(v)
        color[u] = 2

    import sys
    sys.setrecursionlimit(10000)
    dfs(entry)
    preds = defaultdict(set)
    for u, b in f.blocks.items():
        for v, _ in b["succs"]:
            preds[v].add(u)
    loops = {}
    for latch, header in back:
        body = {header, latch}
        stack = [latch]
        while stack:
            x = stack.pop()
            for p in preds[x]:
                if p not in body:
                    body.add(p)
                    stack.append(p)
        L = loops.setdefault(header, dict(header=header, latches=[], body=set()))
        L["latches"].append(latch)
        L["body"] |= body
    return sorted(loops.values(), key=lambda L: -len(L["body"])), preds


def _trip_count(f, L):
    """Constant trip count of a canonical `for` loop, else None."""
    h = f.blocks[L["header"]]
    if h.get("term") != "cond_br" or not h["cond"] or not h["args"]:
        return None, None
    cmp_op = f.defs.get(h["cond"])
    if not cmp_op or cmp_op["name"] != "icmp":
        return None, None
    pm = re.match(r'llvm\.icmp\s+"(\w+)"\s+(%[\w#]+),\s*(%[\w#]+)', cmp_op["text"])
    if not pm:
        return None, cmp_op
    pred, lhs, rhs = pm.groups()
    if lhs not in h["args"] or rhs not in f.consts:
        return None, cmp_op
    k = h["args"].index(lhs)
    bound = f.consts[rhs]
    init, step = None, None
    for u, b in f.blocks.items():
        for v, ops in b["succs"]:
            if v != L["header"] or k >= len(ops):
                continue
            if u in L["body"]:   # back edge
                d = f.defs.get(ops[k])
                if d and d["name"] in ("add", "sub"):
                    mm = re.match(r"llvm\.(add|sub)\s+(%[\w#]+),\s*(%[\w#]+)", d["text"])
                    if mm and mm.group(2) == lhs and mm.group(3) in f.consts:
                        step = f.consts[mm.group(3)] * (1 if mm.group(1) == "add" else -1)
            else:                # entry edge
                if ops[k] in f.consts:
                    init = f.consts[ops[k]]
    if init is None or not step:
        return None, cmp_op
    # which successor is the loop continuation?
    cont_true = h["succs"][0][0] in L["body"]
    p = pred if cont_true else {"slt": "sge", "sle": "sgt", "sgt": "sle", "sge": "slt", "ult": "uge", "ule": "ugt",
                                "ugt": "ule", "uge": "ult", "ne": "eq", "eq": "ne"}.get(pred)
    n = None
    if p in ("slt", "ult") and step > 0:
        n = max(0, -(-(bound - init) // step))
    elif p in ("sle", "ule") and step > 0:
        n = max(0, (bound - init) // step + 1)
    elif p in ("sgt", "ugt") and step < 0:
        n = max(0, -(-(init - bound) // -step))
    elif p in ("sge", "uge") and step < 0:
        n = max(0, (init - bound) // -step + 1)
    elif p == "ne" and step and (bound - init) % step == 0:
        n = max(0, (bound - init) // step)
    return n, cmp_op


def _control_ops(f, loops):
    """ids of ops that are loop control: exit compare + induction update(s) feeding the header."""
    ctl = set()
    for L in loops:
        h = f.blocks[L["header"]]
        if h.get("cond") and h["cond"] in f.defs:
            ctl.add(id(f.defs[h["cond"]]))
        for u, b in f.blocks.items():
            if u in L["body"]:
                for v, ops in b["succs"]:
                    if v == L["header"]:
                        for o in ops:
                            d = f.defs.get(o)
                            if d and d["name"] in ("add", "sub"):
                                ctl.add(id(d))
    return ctl


def _address_ops(f):
    """int arithmetic whose results only feed casts / GEP / other address arithmetic."""
    addr = set()
    changed = True
    cand = [op for b in f.blocks.values() for op in b["ops"] if op["name"] in ARITH and op["res"]]
    while changed:
        changed = False
        for op in cand:
            if id(op) in addr:
                continue
            us = f.uses.get(op["res"], [])
            if us and all(u["name"] in ADDR_OK_USERS or id(u) in addr for u in us):
                addr.add(id(op))
                changed = True
    return addr


# ----------------------------------------------------------------------------- main API
def extract_features(mlir_text, entry="kernel", default_trip=None):
    funcs, globals_ = parse_module(mlir_text)
    warnings = []
    cands = [f for f in funcs if f.name == entry] or [f for f in funcs if f.blocks]
    if not cands:
        raise ValueError("no function with a body found in MLIR")
    f = cands[0]
    if any(op["name"] == "call" and not op["intr"] for b in f.blocks.values() for op in b["ops"]):
        warnings.append("function calls present (not inlined): their cost is not counted")

    # ---- memory + input_size
    arr = [(n, t) for n, t in globals_ if t.startswith("!llvm.array")]
    mem_bytes = sum(_type_bytes(t) for _, t in globals_)
    for b in f.blocks.values():
        for op in b["ops"]:
            if op["name"] == "alloca":
                m = re.search(r"x\s+(!llvm\.array<[^{]+?>|\w+)\s*(?:\{|:)", op["text"])
                if m and m.group(1).startswith("!llvm.array"):
                    mem_bytes += _type_bytes(m.group(1))
    dims = [d for d in (_leading_dim(t) for _, t in arr) if d]
    input_size = Counter(dims).most_common(1)[0][0] if dims else None
    # (mode of leading dims; for ties prefer the larger one)
    if dims:
        top = Counter(dims).most_common()
        best = max(c for _, c in top)
        input_size = max(d for d, c in top if c == best)

    # ---- loops, trips
    loops, preds = find_loops(f)
    trips, unknown = {}, 0
    for L in loops:
        n, _ = _trip_count(f, L)
        trips[L["header"]] = n
        if n is None:
            unknown += 1
    if input_size is None:
        known = [n for n in trips.values() if n]
        input_size = max(known) if known else 1
        warnings.append("no arrays found: input_size taken from the largest loop trip count")
    if default_trip is None:
        default_trip = input_size
    if unknown:
        warnings.append(f"{unknown} loop(s) have data-dependent/unknown trip counts; assumed {default_trip} "
                        f"iterations each -> operation_count is an estimate (confidence=low)")

    def weight(block):
        w = 1
        for L in loops:
            if block in L["body"]:
                w *= trips[L["header"]] if trips[L["header"]] is not None else default_trip
        return w

    # ---- ops
    ctl = _control_ops(f, loops)
    addr = _address_ops(f)
    ops_total, branches = 0, 0
    headers = {L["header"] for L in loops}
    for bname, b in f.blocks.items():
        w = weight(bname)
        n_here = 0
        for op in b["ops"]:
            nm = op["name"]
            if id(op) in ctl or id(op) in addr:
                continue
            if nm in ARITH:
                n_here += 1
            elif op["intr"] and nm in INTR_TWO:
                n_here += 2
            elif op["intr"] and nm in INTR_ONE:
                n_here += 1
        ops_total += n_here * w
        if b.get("term") == "cond_br" and bname not in headers:
            branches += 1

    confidence = "high" if unknown == 0 else "low"
    return {
        "features": {
            "input_size": int(input_size),
            "operation_count": int(ops_total),
            "loop_count": len(loops),
            "branch_count": int(branches),
            "memory_usage_mb": mem_bytes / 1048576.0,
        },
        "confidence": confidence,
        "warnings": warnings,
        "details": {"function": f.name, "trip_counts": {h: t for h, t in trips.items()},
                    "arrays": arr, "memory_bytes": mem_bytes},
    }
