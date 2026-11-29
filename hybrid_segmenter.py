"""Parse explicit @region/@endregion/@loop hybrid files into a dependency TaskGraph.

Reuses the existing frontend (cpp_to_mlir), C++ feature extractor (features.extract_features),
and OpenQASM feature extractor (qasm_features.extract_qasm_features).
"""
from dataclasses import asdict, dataclass, field
import os
import re
import tempfile
from typing import Any, Dict, List, Optional, Tuple

from features import extract_features
from frontend import cpp_to_mlir
from qasm_features import extract_qasm_features

DTYPE_BYTES = {
    "double": 8,
    "float": 4,
    "int": 4,
    "int32": 4,
    "int64": 8,
    "long": 8,
    "uint32": 4,
    "bool": 1,
    "char": 1,
}

DTYPE_C = {
    "double": "double",
    "float": "float",
    "int": "int",
    "int32": "int",
    "int64": "long long",
    "long": "long",
    "uint32": "unsigned int",
    "bool": "bool",
    "char": "char",
}

VALID_KINDS = {"cpp", "qasm"}
VALID_HINTS = {"auto", "cpu", "gpu", "qpu"}
_ITEM_RE = re.compile(r"^([A-Za-z_]\w*):([A-Za-z0-9_]+)(?:\[(\d+)\])?$")
_NAME_RE = re.compile(r"^[A-Za-z_]\w*$")
_ATTR_RE = re.compile(r"([A-Za-z_]\w*)=([^\s]+)")


class HybridParseError(ValueError):
    """Raised when a .hybrid.cpp file has invalid directives or a dependency cycle."""

    def __init__(self, message: str, line: Optional[int] = None):
        full = f"line {line}: {message}" if line is not None else message
        super().__init__(full)
        self.line = line


@dataclass
class DataItem:
    name: str
    dtype: str
    count: int
    nbytes: int
    is_array: bool = True

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class Segment:
    name: str
    kind: str
    source: str
    device_hint: str
    inputs: List[DataItem]
    outputs: List[DataItem]
    line_start: int
    line_end: int
    file_ref: Optional[str] = None
    repeat: int = 1
    features: Dict[str, Any] = field(default_factory=dict)
    extraction_confidence: str = "high"
    reliability: str = "OK"
    warnings: List[str] = field(default_factory=list)
    cpp_wrapper_source: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        d = asdict(self)
        d.pop("cpp_wrapper_source", None)
        return d


@dataclass
class Edge:
    src: str
    dst: str
    item: str
    nbytes: int

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class TaskGraph:
    source_path: str
    segments: List[Segment]
    edges: List[Edge]
    topo_order: List[str]
    loops: List[Dict[str, Any]] = field(default_factory=list)

    def segment_map(self) -> Dict[str, Segment]:
        return {s.name: s for s in self.segments}

    def to_dict(self) -> Dict[str, Any]:
        return {
            "source_path": self.source_path,
            "segments": [s.to_dict() for s in self.segments],
            "edges": [e.to_dict() for e in self.edges],
            "topo_order": list(self.topo_order),
            "loops": list(self.loops),
        }


def _parse_items(spec: str, line_no: int) -> List[DataItem]:
    spec = spec.strip()
    if not spec or spec == "-":
        return []
    out: List[DataItem] = []
    for tok in spec.split(","):
        tok = tok.strip()
        m = _ITEM_RE.match(tok)
        if not m:
            raise HybridParseError(f"malformed data item '{tok}' (expected name:type[count])", line_no)
        vname, dtype, cnt_s = m.groups()
        if dtype not in DTYPE_BYTES:
            raise HybridParseError(f"unknown element type '{dtype}' in '{tok}'", line_no)
        cnt = int(cnt_s) if cnt_s else 1
        if cnt <= 0:
            raise HybridParseError(f"array size must be > 0 in '{tok}'", line_no)
        out.append(DataItem(name=vname, dtype=dtype, count=cnt, nbytes=cnt * DTYPE_BYTES[dtype], is_array=(cnt_s is not None)))
    return out


def _parse_attrs(rest: str, line_no: int) -> Dict[str, str]:
    attrs: Dict[str, str] = {}
    for k, v in _ATTR_RE.findall(rest):
        if k in attrs:
            raise HybridParseError(f"duplicate attribute '{k}'", line_no)
        attrs[k] = v
    cleaned = _ATTR_RE.sub("", rest).strip()
    if cleaned:
        raise HybridParseError(f"unexpected directive token '{cleaned}'", line_no)
    return attrs


def _reliability_from_confidence(conf: str) -> str:
    if conf == "low":
        return ("UNRELIABLE: data-dependent control flow; extracted loop/branch/op counts do not "
                "match the dataset's feature definitions, so treat this segment target as unverified")
    if conf == "medium":
        return "CAUTION: some features use definitions not verified against the dataset"
    return "OK"


def _build_cpp_wrapper(seg: Segment, preamble_lines: List[str]) -> str:
    """Wrap a C++ region body into a standalone translation unit with `extern "C" void kernel()`."""
    body = seg.source.strip()
    if re.search(r"\bvoid\s+kernel\s*\(", body):
        pre = "\n".join(preamble_lines)
        return f"{pre}\n{body}\n"

    declared = set()
    for it in seg.inputs + seg.outputs:
        if it.name in declared:
            continue
        # Only skip declaration if the region or preamble already declares the variable
        pat = rf"\b(?:double|float|int|long|char|bool|unsigned)\s+{re.escape(it.name)}\b"
        if re.search(pat, body) or any(re.search(pat, ln) for ln in preamble_lines):
            continue
        declared.add(it.name)

    decls = []
    for it in seg.inputs + seg.outputs:
        if it.name not in declared:
            continue
        declared.remove(it.name)
        c_ty = DTYPE_C[it.dtype]
        if it.is_array or it.count > 1:
            decls.append(f"static {c_ty} {it.name}[{it.count}];")
        else:
            decls.append(f"static {c_ty} {it.name};")

    body_lines = []
    hoisted_statics = []
    for ln in body.splitlines():
        if re.match(r"^\s*static\s+(?:double|float|int|long|char|bool|unsigned)\b.*\[", ln) and not body_lines:
            hoisted_statics.append(ln.strip())
        else:
            body_lines.append(ln)

    indented = "\n".join(f"  {ln}" if ln.strip() else "" for ln in body_lines)
    parts = []
    if preamble_lines:
        parts.extend(preamble_lines)
    if decls:
        parts.extend(decls)
    if hoisted_statics:
        parts.extend(hoisted_statics)
    parts.append('extern "C" void kernel() {')
    parts.append(indented)
    parts.append("}")
    return "\n".join(parts) + "\n"


def _extract_segment_features(seg: Segment, preamble_lines: List[str], defines: Dict[str, str], workdir: str) -> None:
    if seg.kind == "cpp":
        wrapper = _build_cpp_wrapper(seg, preamble_lines)
        seg.cpp_wrapper_source = wrapper
        seg_cpp = os.path.join(workdir, f"{seg.name}.cpp")
        with open(seg_cpp, "w", encoding="utf-8") as fh:
            fh.write(wrapper)
        mlir_dir = os.path.join(workdir, f"mlir_{seg.name}")
        os.makedirs(mlir_dir, exist_ok=True)
        mlir, _ = cpp_to_mlir(seg_cpp, defines, workdir=mlir_dir)
        ex = extract_features(mlir)
    elif seg.kind == "qasm":
        ex = extract_qasm_features(seg.source)
    else:
        raise HybridParseError(f"unsupported kind '{seg.kind}'", seg.line_start)

    seg.features = dict(ex["features"])
    seg.extraction_confidence = ex["confidence"]
    seg.warnings = list(ex["warnings"])
    seg.reliability = _reliability_from_confidence(ex["confidence"])


def parse_hybrid_source(source_text: str, base_dir: str = ".") -> Tuple[List[Segment], List[Dict[str, Any]], List[str]]:
    """Parse @region/@endregion/@loop directives. Raises HybridParseError with line numbers."""
    lines = source_text.splitlines()
    preamble: List[str] = []
    segments: List[Segment] = []
    loops: List[Dict[str, Any]] = []
    seen_names = set()
    cur: Optional[Dict[str, Any]] = None

    for idx, raw in enumerate(lines, start=1):
        stripped = raw.strip()
        if stripped.startswith("// @region"):
            if cur is not None:
                raise HybridParseError(f"nested @region inside '{cur['name']}' (opened at line {cur['line_start']})", idx)
            attrs = _parse_attrs(stripped[len("// @region"):].strip(), idx)
            name = attrs.get("name")
            if not name or not _NAME_RE.match(name):
                raise HybridParseError("@region missing valid 'name=<identifier>'", idx)
            if name in seen_names:
                raise HybridParseError(f"duplicate region name '{name}'", idx)
            seen_names.add(name)

            kind = attrs.get("kind", "cpp").lower()
            if kind not in VALID_KINDS:
                raise HybridParseError(f"unknown region kind '{kind}' (expected cpp or qasm)", idx)
            hint = attrs.get("device_hint", "auto").lower()
            if hint not in VALID_HINTS:
                raise HybridParseError(f"unknown device_hint '{hint}' (expected auto, cpu, gpu, or qpu)", idx)
            if kind == "qasm" and hint in ("cpu", "gpu"):
                raise HybridParseError(f"qasm region '{name}' cannot have device_hint='{hint}'", idx)
            if kind == "cpp" and hint == "qpu":
                raise HybridParseError(f"cpp region '{name}' cannot have device_hint='qpu'", idx)

            inputs = _parse_items(attrs.get("inputs", "-"), idx)
            outputs = _parse_items(attrs.get("outputs", "-"), idx)
            file_ref = attrs.get("file")
            cur = {
                "name": name,
                "kind": kind,
                "hint": hint,
                "inputs": inputs,
                "outputs": outputs,
                "file_ref": file_ref,
                "line_start": idx,
                "body": [],
            }
        elif stripped.startswith("// @endregion"):
            if cur is None:
                raise HybridParseError("@endregion without matching @region", idx)
            body_text = "\n".join(cur["body"]).strip()
            if cur["kind"] == "qasm" and cur["file_ref"]:
                qpath = os.path.join(base_dir, cur["file_ref"])
                if not os.path.isfile(qpath):
                    raise HybridParseError(f"referenced QASM file not found: '{cur['file_ref']}'", cur["line_start"])
                with open(qpath, "r", encoding="utf-8") as qf:
                    body_text = qf.read()
            if not body_text:
                raise HybridParseError(f"region '{cur['name']}' has empty body", cur["line_start"])
            segments.append(
                Segment(
                    name=cur["name"],
                    kind=cur["kind"],
                    source=body_text,
                    device_hint=cur["hint"],
                    inputs=cur["inputs"],
                    outputs=cur["outputs"],
                    line_start=cur["line_start"],
                    line_end=idx,
                    file_ref=cur["file_ref"],
                )
            )
            cur = None
        elif stripped.startswith("// @loop"):
            if cur is not None:
                raise HybridParseError("@loop directive cannot appear inside an open @region", idx)
            attrs = _parse_attrs(stripped[len("// @loop"):].strip(), idx)
            cnt_s = attrs.get("count")
            regs_s = attrs.get("regions")
            if not cnt_s or not cnt_s.isdigit() or int(cnt_s) < 1:
                raise HybridParseError("@loop requires integer count >= 1", idx)
            if not regs_s:
                raise HybridParseError("@loop requires regions=<r1,r2,...>", idx)
            reg_names = [r.strip() for r in regs_s.split(",") if r.strip()]
            loops.append({"count": int(cnt_s), "regions": reg_names, "line": idx})
        elif cur is not None:
            cur["body"].append(raw)
        else:
            if stripped.startswith(("#include", "#define", "#ifndef", "#ifdef", "#endif")):
                preamble.append(raw)

    if cur is not None:
        raise HybridParseError(f"missing @endregion for region '{cur['name']}' opened at line {cur['line_start']}", cur["line_start"])
    if not segments:
        raise HybridParseError("no @region directives found in hybrid source", 1)

    seg_names = {s.name for s in segments}
    for lp in loops:
        for rname in lp["regions"]:
            if rname not in seg_names:
                raise HybridParseError(f"@loop references unknown region '{rname}'", lp["line"])

    return segments, loops, preamble


def _build_dag(segments: List[Segment], loops: List[Dict[str, Any]]) -> Tuple[List[Edge], List[str]]:
    """Infer data-flow edges from outputs->inputs and topologically sort segments."""
    # Map segment order index for handling iterative loop-back outputs cleanly
    order_idx = {s.name: i for i, s in enumerate(segments)}
    loop_groups = [set(lp["regions"]) for lp in loops]

    def same_loop(a: str, b: str) -> bool:
        return any(a in g and b in g for g in loop_groups)

    producers: Dict[str, List[Segment]] = {}
    for s in segments:
        for out in s.outputs:
            producers.setdefault(out.name, []).append(s)

    edges: List[Edge] = []
    seen_edges = set()
    for dst in segments:
        for inp in dst.inputs:
            cands = producers.get(inp.name, [])
            if not cands:
                continue
            # Prefer nearest prior producer; only take a later producer if NOT inside a shared @loop
            prior = [p for p in cands if order_idx[p.name] < order_idx[dst.name]]
            chosen = prior[-1] if prior else cands[0]
            if chosen.name == dst.name:
                raise HybridParseError(f"self-dependency on item '{inp.name}' in region '{dst.name}'", dst.line_start)
            if order_idx[chosen.name] > order_idx[dst.name] and same_loop(chosen.name, dst.name):
                # Iteration carry-over inside a @loop, not an intra-iteration DAG cycle
                continue
            key = (chosen.name, dst.name, inp.name)
            if key not in seen_edges:
                seen_edges.add(key)
                edges.append(Edge(src=chosen.name, dst=dst.name, item=inp.name, nbytes=inp.nbytes))

    # Topological sort (Kahn's algorithm) preserving declaration order
    adj: Dict[str, List[str]] = {s.name: [] for s in segments}
    indeg: Dict[str, int] = {s.name: 0 for s in segments}
    for e in edges:
        if e.dst not in adj[e.src]:
            adj[e.src].append(e.dst)
            indeg[e.dst] += 1

    queue = [s.name for s in segments if indeg[s.name] == 0]
    topo: List[str] = []
    while queue:
        u = queue.pop(0)
        topo.append(u)
        for v in adj[u]:
            indeg[v] -= 1
            if indeg[v] == 0:
                queue.append(v)

    if len(topo) != len(segments):
        cyc = [s for s in segments if s.name not in topo]
        names = ", ".join(f"{s.name}(line {s.line_start})" for s in cyc)
        raise HybridParseError(f"dependency cycle detected across regions: {names}", cyc[0].line_start)

    # Apply @loop repeat counts
    seg_by_name = {s.name: s for s in segments}
    for lp in loops:
        for rname in lp["regions"]:
            seg_by_name[rname].repeat *= lp["count"]

    return edges, topo


def segment_hybrid_file(path: str, defines: Optional[Dict[str, str]] = None, workdir: Optional[str] = None) -> TaskGraph:
    """Parse a .hybrid.cpp file, extract static features per segment, and return a TaskGraph."""
    if not os.path.isfile(path):
        raise FileNotFoundError(f"hybrid source not found: {path}")
    with open(path, "r", encoding="utf-8") as fh:
        text = fh.read()
    base_dir = os.path.dirname(os.path.abspath(path))
    return segment_hybrid_text(text, source_path=path, base_dir=base_dir, defines=defines, workdir=workdir)


def segment_hybrid_text(
    source_text: str,
    source_path: str = "<memory>.hybrid.cpp",
    base_dir: str = ".",
    defines: Optional[Dict[str, str]] = None,
    workdir: Optional[str] = None,
) -> TaskGraph:
    """Parse hybrid source text, build dependency DAG, and extract features per segment."""
    defines = defines or {}
    workdir = workdir or tempfile.mkdtemp(prefix="hybrid_seg_")
    os.makedirs(workdir, exist_ok=True)
    segments, loops, preamble = parse_hybrid_source(source_text, base_dir=base_dir)
    edges, topo = _build_dag(segments, loops)
    for seg in segments:
        _extract_segment_features(seg, preamble, defines, workdir)
    return TaskGraph(source_path=source_path, segments=segments, edges=edges, topo_order=topo, loops=loops)
