"""Tests for Home dashboard, Login/Register authentication, and saved test history."""
import os
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import dashboard
import user_store

# Use an isolated temporary SQLite DB for tests so user data is untouched
tmp_db = tempfile.NamedTemporaryFile(suffix=".db", delete=False).name
user_store.DEFAULT_DB_PATH = tmp_db
# Rebind default arg in user_store functions by patching module global + init
for fn_name in ("init_db", "create_user", "authenticate_user", "get_user", "save_single_run", "save_hybrid_run", "list_user_runs", "delete_user_run"):
    fn = getattr(user_store, fn_name)
    if fn.__defaults__ and isinstance(fn.__defaults__[-1], str):
        fn.__defaults__ = fn.__defaults__[:-1] + (tmp_db,)
user_store.init_db(tmp_db)

try:
    c = dashboard.app.test_client()

    # 1. Public pages
    r_home = c.get("/")
    assert r_home.status_code == 200 and "My Saved Test History" in r_home.get_data(as_text=True)
    assert c.get("/login").status_code == 200
    assert c.get("/register").status_code == 200

    # 2. Register validation errors
    assert c.post("/register", data={"username": "ab", "email": "x@y.com", "password": "secret1", "confirm_password": "secret1"}).status_code == 400
    assert c.post("/register", data={"username": "rohan_t", "email": "bad", "password": "secret1", "confirm_password": "secret1"}).status_code == 400
    assert c.post("/register", data={"username": "rohan_t", "email": "rohan@test.com", "password": "secret1", "confirm_password": "mismatch"}).status_code == 400

    # 3. Valid register -> logged in
    r_reg = c.post("/register", data={
        "username": "rohan_t",
        "email": "rohan@test.com",
        "password": "password123",
        "confirm_password": "password123",
    }, follow_redirects=True)
    t_reg = r_reg.get_data(as_text=True)
    assert r_reg.status_code == 200 and "@rohan_t" in t_reg and "No saved tests yet" in t_reg

    # Duplicate username rejected
    assert c.post("/register", data={
        "username": "rohan_t", "email": "other@test.com", "password": "password123", "confirm_password": "password123"
    }).status_code == 400

    # 4. Run single-file Analyse & Hybrid while logged in -> both auto-saved
    r_single = c.post("/", data={"src": (open("programs/matmul.cpp", "rb"), "matmul.cpp"), "defs": "N=64"}, content_type="multipart/form-data")
    assert r_single.status_code == 200 and "Recommendation:" in r_single.get_data(as_text=True)

    r_hyb = c.post("/hybrid", data={"hybrid_example": "vqe_toy.hybrid.cpp", "action": "plan"})
    assert r_hyb.status_code == 200 and "Task Dependency Graph" in r_hyb.get_data(as_text=True)

    t_hist = c.get("/?tab=home").get_data(as_text=True)
    assert "2 saved runs for @rohan_t" in t_hist
    assert "matmul.cpp" in t_hist and "vqe_toy.hybrid.cpp" in t_hist

    # 5. Logout & Login checks
    r_out = c.post("/logout", follow_redirects=True)
    assert r_out.status_code == 200 and "@rohan_t" not in r_out.get_data(as_text=True)

    assert c.post("/login", data={"identifier": "rohan_t", "password": "wrong"}).status_code == 401
    r_in = c.post("/login", data={"identifier": "rohan@test.com", "password": "password123"}, follow_redirects=True)
    assert r_in.status_code == 200 and "@rohan_t" in r_in.get_data(as_text=True) and "matmul.cpp" in r_in.get_data(as_text=True)

    # 6. Ownership check & delete
    runs = user_store.list_user_runs(1, db_path=tmp_db)
    assert len(runs) == 2
    u2, _ = user_store.create_user("other_user", "other@test.com", "password123", db_path=tmp_db)
    assert not user_store.delete_user_run(u2["id"], runs[0]["id"], db_path=tmp_db)
    r_del = c.post(f"/history/delete/{runs[0]['id']}", follow_redirects=True)
    assert r_del.status_code == 200 and "1 saved run for @rohan_t" in r_del.get_data(as_text=True)

    print("All auth & saved-history tests passed.")
finally:
    if os.path.exists(tmp_db):
        os.unlink(tmp_db)
