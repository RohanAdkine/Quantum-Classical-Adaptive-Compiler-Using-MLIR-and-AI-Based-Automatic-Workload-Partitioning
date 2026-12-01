import io, os, sys, tempfile
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import user_store
tmp_db = tempfile.NamedTemporaryFile(suffix=".db", delete=False).name
user_store.DEFAULT_DB_PATH = tmp_db
user_store.init_db(tmp_db)

from dashboard import app

try:
    c = app.test_client()
    assert c.get("/").status_code == 302
    assert c.post("/", data={"src": (open("programs/matmul.cpp", "rb"), "matmul.cpp"), "defs": "N=64"}, content_type="multipart/form-data").status_code == 401
    r_reg = c.post("/register", data={"username": "dash_test", "email": "dash@test.com", "password": "password123", "confirm_password": "password123"})
    assert r_reg.status_code == 302

    assert c.get("/").status_code == 200
    r = c.post("/", data={"src": (open("programs/matmul.cpp", "rb"), "matmul.cpp"), "defs": "N=64"}, content_type="multipart/form-data")
    t = r.get_data(as_text=True); assert r.status_code == 200 and "Recommendation:" in t and "SHAP" in t and "524288" in t
    r = c.post("/", data={"src": (open("programs/ghz_5.qasm", "rb"), "ghz_5.qasm")}, content_type="multipart/form-data")
    assert r.status_code == 200 and "Quantum" in r.get_data(as_text=True)
    r = c.post("/", data={"src": (io.BytesIO(b"x"), "evil.sh")}, content_type="multipart/form-data"); assert r.status_code == 400
    r = c.post("/", data={"src": (io.BytesIO(b"int main(){ syntax error"), "bad.cpp")}, content_type="multipart/form-data"); assert r.status_code == 400
    print("Dashboard tests passed.")
finally:
    if os.path.exists(tmp_db):
        os.unlink(tmp_db)
