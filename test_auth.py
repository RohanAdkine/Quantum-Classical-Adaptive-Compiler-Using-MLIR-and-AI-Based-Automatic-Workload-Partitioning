"""Tests for login-first gate, Login/Register authentication, Home dashboard, and saved test history."""
import os
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import user_store

tmp_db = tempfile.NamedTemporaryFile(suffix=".db", delete=False).name
user_store.DEFAULT_DB_PATH = tmp_db
user_store.init_db(tmp_db)

import dashboard

try:
    c = dashboard.app.test_client()

    # 1. Login-first gate: unauthenticated users cannot access dashboard or upload
    assert c.get("/").status_code == 302
    assert c.get("/hybrid").status_code == 302
    assert c.get("/sample/matmul.cpp").status_code == 302
    assert c.post("/", data={"src": (open("programs/matmul.cpp", "rb"), "matmul.cpp")}, content_type="multipart/form-data").status_code == 401
    assert c.post("/hybrid", data={"hybrid_example": "vqe_toy.hybrid.cpp", "action": "plan"}).status_code == 401

    assert c.get("/login").status_code == 200
    assert c.get("/register").status_code == 200

    # 2. Register validation errors
    assert c.post("/register", data={"username": "ab", "email": "x@y.com", "password": "secret1", "confirm_password": "secret1"}).status_code == 400
    assert c.post("/register", data={"username": "rohan_t", "email": "bad", "password": "secret1", "confirm_password": "secret1"}).status_code == 400
    assert c.post("/register", data={"username": "rohan_t", "email": "rohan@test.com", "password": "secret1", "confirm_password": "mismatch"}).status_code == 400

    # 3. Valid register -> logged in and sees Home dashboard
    r_reg = c.post("/register", data={
        "username": "rohan_t",
        "email": "rohan@test.com",
        "password": "password123",
        "confirm_password": "password123",
    }, follow_redirects=True)
    t_reg = r_reg.get_data(as_text=True)
    assert r_reg.status_code == 200 and "@rohan_t" in t_reg and "My Saved Test History" in t_reg and "No saved tests yet" in t_reg

    # 4. Run single-file Analyse & Hybrid while logged in -> both auto-saved
    r_single = c.post("/", data={"src": (open("programs/matmul.cpp", "rb"), "matmul.cpp"), "defs": "N=64"}, content_type="multipart/form-data")
    assert r_single.status_code == 200 and "Recommendation:" in r_single.get_data(as_text=True)

    r_hyb = c.post("/hybrid", data={"hybrid_example": "vqe_toy.hybrid.cpp", "action": "plan"})
    assert r_hyb.status_code == 200 and "Task Dependency Graph" in r_hyb.get_data(as_text=True)

    t_hist = c.get("/?tab=home").get_data(as_text=True)
    assert "2 saved runs for @rohan_t" in t_hist
    assert "matmul.cpp" in t_hist and "vqe_toy.hybrid.cpp" in t_hist

    # 5. Logout -> blocked again; Login checks
    r_out = c.post("/logout", follow_redirects=False)
    assert r_out.status_code == 302 and "/login" in r_out.headers["Location"]
    assert c.get("/").status_code == 302

    assert c.post("/login", data={"identifier": "rohan_t", "password": "wrong"}).status_code == 401
    r_in = c.post("/login", data={"identifier": "rohan@test.com", "password": "password123"}, follow_redirects=True)
    assert r_in.status_code == 200 and "@rohan_t" in r_in.get_data(as_text=True) and "matmul.cpp" in r_in.get_data(as_text=True)

    # 6. Ownership check & delete
    runs = user_store.list_user_runs(1)
    assert len(runs) == 2
    u2, _ = user_store.create_user("other_user", "other@test.com", "password123")
    assert not user_store.delete_user_run(u2["id"], runs[0]["id"])
    r_del = c.post(f"/history/delete/{runs[0]['id']}", follow_redirects=True)
    assert r_del.status_code == 200 and "1 saved run for @rohan_t" in r_del.get_data(as_text=True)

    print("All auth & login-gate tests passed.")
finally:
    if os.path.exists(tmp_db):
        os.unlink(tmp_db)
