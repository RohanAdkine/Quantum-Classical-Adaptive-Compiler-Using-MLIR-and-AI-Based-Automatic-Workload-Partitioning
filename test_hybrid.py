"""Tests for the hybrid workload partitioning subsystem."""
import io
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
os.environ.setdefault("MODEL_PATH", os.path.join(os.path.dirname(os.path.abspath(__file__)), "model", "workload_partitioning_best_model.joblib"))

from app import app as api_app
from dashboard import app as dash_app
from hybrid_cost_model import allowed_devices_for_segment, estimate_segment_time_ms, transfer_cost_ms
from hybrid_pipeline import run_hybrid
from hybrid_placement import plan_placement
from hybrid_segmenter import DataItem, Edge, HybridParseError, Segment, TaskGraph, parse_hybrid_source, segment_hybrid_file

# 1. Parser tests (valid + line-numbered errors)
valid_txt = open("programs/hybrid/vqe_toy.hybrid.cpp", encoding="utf-8").read()
segs, loops, _ = parse_hybrid_source(valid_txt, base_dir="programs/hybrid")
assert len(segs) == 3 and len(loops) == 1

try:
    parse_hybrid_source("// @region name=a\nint x = 1;\n", base_dir=".")
    raise AssertionError("expected missing @endregion error")
except HybridParseError as exc:
    assert "line 1" in str(exc), exc

try:
    parse_hybrid_source("// @region name=a kind=tpu\nint x = 1;\n// @endregion\n", base_dir=".")
    raise AssertionError("expected unknown kind error")
except HybridParseError as exc:
    assert "line 1" in str(exc) and "tpu" in str(exc), exc

cycle_src = (
    "// @region name=a inputs=y:int[4] outputs=x:int[4]\n"
    "x[0] = y[0] + 1;\n"
    "// @endregion\n"
    "// @region name=b inputs=x:int[4] outputs=y:int[4]\n"
    "y[0] = x[0] + 1;\n"
    "// @endregion\n"
)
try:
    from hybrid_segmenter import _build_dag
    s_cyc, l_cyc, _ = parse_hybrid_source(cycle_src, base_dir=".")
    _build_dag(s_cyc, l_cyc)
    raise AssertionError("expected cycle error")
except HybridParseError as exc:
    assert "cycle" in str(exc).lower() and "line " in str(exc), exc
print("ok  parser (valid, missing @endregion, unknown kind, cycle)")

# 2. Segmenter tests on Example 1
tg = segment_hybrid_file("programs/hybrid/vqe_toy.hybrid.cpp")
assert len(tg.segments) == 3
assert tg.topo_order == ["prep", "circuit", "optimize"], tg.topo_order
for s in tg.segments:
    for fk in ("input_size", "operation_count", "loop_count", "branch_count", "memory_usage_mb"):
        assert fk in s.features, (s.name, fk)
assert tg.segment_map()["circuit"].features["input_size"] == 4
print("ok  segmenter (3 segments, DAG order, features, 4 qubits)")

# 3. Cost model tests
q_seg = tg.segment_map()["circuit"]
assert allowed_devices_for_segment(q_seg) == ["Quantum"]
assert transfer_cost_ms(4096, "CPU", "CPU")[0] == 0.0
assert transfer_cost_ms(4096, "GPU", "GPU")[0] == 0.0
assert transfer_cost_ms(4096, "CPU", "GPU")[0] > 0.0
print("ok  cost model (qasm->Quantum only, same-device transfer=0)")

# 4. Placement brute-force vs independent hand calculation
s1 = Segment(
    name="heavy_mm", kind="cpp", source="", device_hint="auto",
    inputs=[], outputs=[DataItem("M", "double", 64, 512)], line_start=1, line_end=5, repeat=1,
    features={"input_size": 256, "operation_count": 2 * (256 ** 3), "loop_count": 3, "branch_count": 0, "memory_usage_mb": 1.5},
)
s2 = Segment(
    name="tiny_post", kind="cpp", source="", device_hint="auto",
    inputs=[DataItem("M", "double", 64, 512)], outputs=[], line_start=6, line_end=9, repeat=1,
    features={"input_size": 8, "operation_count": 16, "loop_count": 1, "branch_count": 0, "memory_usage_mb": 0.001},
)
hand_tg = TaskGraph(source_path="<hand>", segments=[s1, s2], edges=[Edge("heavy_mm", "tiny_post", "M", 512)], topo_order=["heavy_mm", "tiny_post"])
pl = plan_placement(hand_tg)
# Hand-compute all 4 combinations:
c_s1_cpu = estimate_segment_time_ms(s1, "CPU")["time_ms"]
c_s1_gpu = estimate_segment_time_ms(s1, "GPU")["time_ms"]
c_s2_cpu = estimate_segment_time_ms(s2, "CPU")["time_ms"]
c_s2_gpu = estimate_segment_time_ms(s2, "GPU")["time_ms"]
hand_best = min(
    c_s1_cpu + c_s2_cpu + transfer_cost_ms(512, "CPU", "CPU")[0],
    c_s1_cpu + c_s2_gpu + transfer_cost_ms(512, "CPU", "GPU")[0],
    c_s1_gpu + c_s2_cpu + transfer_cost_ms(512, "GPU", "CPU")[0],
    c_s1_gpu + c_s2_gpu + transfer_cost_ms(512, "GPU", "GPU")[0],
)
assert abs(pl["hybrid_estimated_total_ms"] - hand_best) < 1e-4, (pl["hybrid_estimated_total_ms"], hand_best)
print("ok  placement exhaustive == independent hand calculation")

# 5. Runner end-to-end on Example 1
res = run_hybrid("programs/hybrid/vqe_toy.hybrid.cpp", execute=True, json_out="/tmp/test_hybrid_res.json")
assert os.path.isfile("/tmp/test_hybrid_res.json")
parsed_json = json.load(open("/tmp/test_hybrid_res.json", encoding="utf-8"))
for k in ("source", "task_graph", "placement", "execution"):
    assert k in parsed_json
ex = parsed_json["execution"]
assert len(ex["hybrid"]["timeline"]) == 3
assert ex["hybrid"]["final_data"]["counts"][0] >= 0 and sum(ex["hybrid"]["final_data"]["counts"]) > 0
assert any(abs(v) > 0 for v in ex["hybrid"]["final_data"]["params"])
print("ok  runner end-to-end (CPU + Aer data flow + JSON schema)")

# 6. API and Dashboard tests
ac = api_app.test_client()
r_ok = ac.post("/hybrid-plan", json={"source": valid_txt})
assert r_ok.status_code == 200 and "placement" in r_ok.json, r_ok.get_data(as_text=True)
assert ac.post("/hybrid-plan", json={}).status_code == 400
assert ac.post("/hybrid-plan", json={"source": "// @region name=bad\n"}).status_code == 400

import tempfile
import user_store
tmp_hdb = tempfile.NamedTemporaryFile(suffix=".db", delete=False).name
user_store.DEFAULT_DB_PATH = tmp_hdb
user_store.init_db(tmp_hdb)

try:
    dc = dash_app.test_client()
    assert dc.get("/hybrid").status_code == 302
    assert dc.post("/hybrid", data={"hybrid_example": "vqe_toy.hybrid.cpp", "action": "plan"}).status_code == 401
    assert dc.post("/register", data={"username": "hyb_test", "email": "hyb@test.com", "password": "password123", "confirm_password": "password123"}).status_code == 302

    assert dc.get("/hybrid").status_code == 200
    for ex_name in ("vqe_toy.hybrid.cpp", "qaoa_maxcut.hybrid.cpp", "qml_pipeline.hybrid.cpp"):
        r_d = dc.post("/hybrid", data={"hybrid_example": ex_name, "action": "plan"})
        assert r_d.status_code == 200 and "Task Dependency Graph" in r_d.get_data(as_text=True), ex_name
    r_bad = dc.post("/hybrid", data={"hybrid_src": (io.BytesIO(b"// @region name=oops\n"), "bad.hybrid.cpp"), "action": "plan"}, content_type="multipart/form-data")
    assert r_bad.status_code == 400
finally:
    if os.path.exists(tmp_hdb):
        os.unlink(tmp_hdb)
print("ok  API (/hybrid-plan) & Dashboard (/hybrid) for all 3 examples")
print("All hybrid tests passed.")
