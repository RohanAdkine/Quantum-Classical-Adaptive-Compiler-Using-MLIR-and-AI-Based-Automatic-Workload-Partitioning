"""Quick API checks. Run after the notebook has produced the .joblib:  python test_api.py"""
from app import app, FEATURES

c = app.test_client()
good = {"input_size": 1024, "operation_count": 50000, "loop_count": 4, "branch_count": 2, "memory_usage_mb": 64}

assert "workload" not in FEATURES

r = c.get("/health"); assert r.status_code == 200 and r.json["status"] == "ok", r.json

r = c.post("/predict", json=good)
assert r.status_code == 200, r.json
assert r.json["predicted_target"] in ("CPU", "GPU", "Quantum")
assert abs(sum(r.json["probabilities"].values()) - 1) < 0.01
print("single :", r.json)

r = c.post("/predict", json={"instances": [good, {**good, "operation_count": 100, "input_size": 4}]})
assert r.status_code == 200 and len(r.json["predictions"]) == 2, r.json
print("batch  :", [p["predicted_target"] for p in r.json["predictions"]])

# a 'workload' field is ignored (never used as a feature)
r = c.post("/predict", json={**good, "workload": "quicksort"}); assert r.status_code == 200

bad = {k: v for k, v in good.items() if k != "loop_count"}
assert c.post("/predict", json=bad).status_code == 400
assert c.post("/predict", json={**good, "input_size": "big"}).status_code == 400
assert c.post("/predict", json={**good, "memory_usage_mb": -1}).status_code == 400
assert c.post("/predict", data="not json", content_type="application/json").status_code == 400
assert c.get("/model-info").status_code == 200
print("All API tests passed.")
