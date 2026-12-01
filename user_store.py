"""SQLite persistence for user accounts and saved single/hybrid test runs."""
import json
import os
import re
import sqlite3
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Tuple

from werkzeug.security import check_password_hash, generate_password_hash

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DEFAULT_DB_PATH = os.path.join(BASE_DIR, "dashboard_history.db")
_EMAIL_RE = re.compile(r"^[^@\s]+@[^@\s]+\.[^@\s]+$")
_USER_RE = re.compile(r"^[A-Za-z0-9_.-]{3,32}$")


def _connect(db_path: Optional[str] = None) -> sqlite3.Connection:
    conn = sqlite3.connect(db_path or DEFAULT_DB_PATH)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")
    return conn


def init_db(db_path: Optional[str] = None) -> None:
    with _connect(db_path) as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS users (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                username TEXT UNIQUE NOT NULL,
                email TEXT UNIQUE NOT NULL,
                password_hash TEXT NOT NULL,
                created_at TEXT NOT NULL
            )
            """
        )
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS test_runs (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                user_id INTEGER NOT NULL,
                mode TEXT NOT NULL,
                program_name TEXT NOT NULL,
                defines TEXT NOT NULL DEFAULT '',
                target_summary TEXT NOT NULL,
                score_summary TEXT NOT NULL,
                reliability TEXT NOT NULL,
                runtime_summary TEXT NOT NULL,
                details_json TEXT NOT NULL,
                created_at TEXT NOT NULL,
                FOREIGN KEY (user_id) REFERENCES users (id) ON DELETE CASCADE
            )
            """
        )


def _now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")


def create_user(
    username: str,
    email: str,
    password: str,
    db_path: Optional[str] = None,
) -> Tuple[Optional[Dict[str, Any]], Optional[str]]:
    uname = (username or "").strip()
    mail = (email or "").strip().lower()
    if not _USER_RE.match(uname):
        return None, "Username must be 3–32 characters (letters, digits, _, ., -)."
    if not _EMAIL_RE.match(mail):
        return None, "Please enter a valid email address."
    if not password or len(password) < 6:
        return None, "Password must be at least 6 characters."

    pw_hash = generate_password_hash(password)
    now = _now_iso()
    try:
        with _connect(db_path) as conn:
            cur = conn.execute(
                "INSERT INTO users (username, email, password_hash, created_at) VALUES (?, ?, ?, ?)",
                (uname, mail, pw_hash, now),
            )
            uid = cur.lastrowid
        return {"id": uid, "username": uname, "email": mail, "created_at": now}, None
    except sqlite3.IntegrityError as exc:
        msg = str(exc).lower()
        if "username" in msg:
            return None, "That username is already registered."
        if "email" in msg:
            return None, "That email address is already registered."
        return None, "Account already exists."


def authenticate_user(
    identifier: str,
    password: str,
    db_path: Optional[str] = None,
) -> Tuple[Optional[Dict[str, Any]], Optional[str]]:
    ident = (identifier or "").strip()
    if not ident or not password:
        return None, "Username/email and password are required."
    with _connect(db_path) as conn:
        row = conn.execute(
            "SELECT id, username, email, password_hash, created_at FROM users WHERE username = ? OR email = ?",
            (ident, ident.lower()),
        ).fetchone()
    if row is None or not check_password_hash(row["password_hash"], password):
        return None, "Invalid username/email or password."
    return {
        "id": row["id"],
        "username": row["username"],
        "email": row["email"],
        "created_at": row["created_at"],
    }, None


def get_user(user_id: int, db_path: Optional[str] = None) -> Optional[Dict[str, Any]]:
    with _connect(db_path) as conn:
        row = conn.execute(
            "SELECT id, username, email, created_at FROM users WHERE id = ?",
            (user_id,),
        ).fetchone()
    return dict(row) if row else None


def save_single_run(user_id: int, result_view: Dict[str, Any], db_path: Optional[str] = None) -> int:
    """Persist a single-file Analyse result for a logged-in user."""
    target = f"{result_view['predicted_target']} → {result_view['backend_badge']['label']}"
    score = f"{result_view['confidence_pct']}% conf"
    rel = result_view["rel_banner"]["title"] if result_view.get("rel_banner") else "OK"
    rt = f"{result_view['runtime_ms']:.3f} ms" if result_view.get("runtime_ms") is not None else "—"
    details = {
        "features": {f["key"]: f["raw"] for f in result_view.get("features", [])},
        "probabilities": {p["name"]: p["pct"] for p in result_view.get("probabilities", [])},
        "warnings": result_view.get("warnings", []),
        "backend_notes": result_view.get("backend_notes", ""),
    }
    with _connect(db_path) as conn:
        cur = conn.execute(
            """
            INSERT INTO test_runs
              (user_id, mode, program_name, defines, target_summary, score_summary, reliability, runtime_summary, details_json, created_at)
            VALUES (?, 'single', ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                user_id,
                result_view.get("filename", "upload"),
                result_view.get("defs", "") or "—",
                target,
                score,
                rel,
                rt,
                json.dumps(details),
                _now_iso(),
            ),
        )
        return int(cur.lastrowid)


def save_hybrid_run(user_id: int, hybrid_view: Dict[str, Any], db_path: Optional[str] = None) -> int:
    """Persist a Hybrid tab Plan / Plan+Execute result for a logged-in user."""
    pl = hybrid_view["placement"]
    ex = hybrid_view.get("execution")
    devs = " → ".join(f"{p['segment']}:{p['assigned_device']}" for p in pl["placements"])
    if ex:
        score = f"Est {pl['estimated_speedup_vs_all_cpu']:.2f}x | Meas {ex['measured_speedup_vs_all_cpu']:.2f}x"
        rt = f"{ex['hybrid']['total_ms']:.2f} ms (All-CPU {ex['all_cpu_baseline']['total_ms']:.2f} ms)"
    else:
        score = f"Est {pl['estimated_speedup_vs_all_cpu']:.2f}x (plan only)"
        rt = f"Est {pl['hybrid_estimated_total_ms']:.2f} ms"

    rels = [p["extraction_confidence"] for p in pl["placements"]]
    rel = "UNRELIABLE" if "low" in rels else ("CAUTION" if "medium" in rels else "OK")
    details = {
        "algorithm": pl["algorithm"],
        "disagreements": len(pl["disagreements"]),
        "placements": [
            {"segment": p["segment"], "device": p["assigned_device"], "rf": p["rf_recommended_target"], "est_ms": p["estimated_total_ms"]}
            for p in pl["placements"]
        ],
    }
    with _connect(db_path) as conn:
        cur = conn.execute(
            """
            INSERT INTO test_runs
              (user_id, mode, program_name, defines, target_summary, score_summary, reliability, runtime_summary, details_json, created_at)
            VALUES (?, 'hybrid', ?, '—', ?, ?, ?, ?, ?, ?)
            """,
            (
                user_id,
                os.path.basename(hybrid_view.get("source", "hybrid.cpp")),
                devs,
                score,
                rel,
                rt,
                json.dumps(details),
                _now_iso(),
            ),
        )
        return int(cur.lastrowid)


def list_user_runs(user_id: int, limit: int = 50, db_path: Optional[str] = None) -> List[Dict[str, Any]]:
    with _connect(db_path) as conn:
        rows = conn.execute(
            """
            SELECT id, mode, program_name, defines, target_summary, score_summary, reliability, runtime_summary, details_json, created_at
            FROM test_runs
            WHERE user_id = ?
            ORDER BY id DESC
            LIMIT ?
            """,
            (user_id, limit),
        ).fetchall()
    out = []
    for r in rows:
        d = dict(r)
        try:
            d["details"] = json.loads(d["details_json"])
        except Exception:
            d["details"] = {}
        out.append(d)
    return out


def delete_user_run(user_id: int, run_id: int, db_path: Optional[str] = None) -> bool:
    with _connect(db_path) as conn:
        cur = conn.execute("DELETE FROM test_runs WHERE id = ? AND user_id = ?", (run_id, user_id))
        return cur.rowcount > 0
