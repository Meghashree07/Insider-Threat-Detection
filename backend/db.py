
import os
import sqlite3
from pathlib import Path

# DB location can be overridden (used by the automated tests so they
# never touch your real feedback history).
DB_PATH = Path(os.environ.get("INSIDER_DB_PATH", Path(__file__).parent / "data" / "app.db"))

FEATURES = ["login_hour", "files_accessed", "unique_systems", "session_minutes"]


def get_connection():
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn


def init_db():
    
    conn = get_connection()
    conn.execute("""
        CREATE TABLE IF NOT EXISTS user_baseline (
            user TEXT PRIMARY KEY,
            login_hour_min REAL, login_hour_max REAL,
            files_accessed_min REAL, files_accessed_max REAL,
            unique_systems_min REAL, unique_systems_max REAL,
            session_minutes_min REAL, session_minutes_max REAL
        )
    """)
    conn.execute("""
        CREATE TABLE IF NOT EXISTS feedback_log (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            user TEXT, date TEXT, verdict TEXT,
            timestamp TEXT DEFAULT CURRENT_TIMESTAMP
        )
    """)
    conn.commit()
    conn.close()


def ensure_baseline_seeded(features_df):
    
    conn = get_connection()
    for user, group in features_df.groupby("user"):
        existing = conn.execute("SELECT 1 FROM user_baseline WHERE user = ?", (user,)).fetchone()
        if existing:
            continue
        conn.execute("""
            INSERT INTO user_baseline (
                user, login_hour_min, login_hour_max,
                files_accessed_min, files_accessed_max,
                unique_systems_min, unique_systems_max,
                session_minutes_min, session_minutes_max
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
        """, (
            user,
            float(group["login_hour"].min()), float(group["login_hour"].max()),
            float(group["files_accessed"].min()), float(group["files_accessed"].max()),
            float(group["unique_systems"].min()), float(group["unique_systems"].max()),
            float(group["session_minutes"].min()), float(group["session_minutes"].max()),
        ))
    conn.commit()
    conn.close()


def get_baseline(user: str) -> dict | None:
    conn = get_connection()
    row = conn.execute("SELECT * FROM user_baseline WHERE user = ?", (user,)).fetchone()
    conn.close()
    return dict(row) if row else None


def update_baseline_on_feedback(user: str, session: dict, verdict: str) -> dict:
    
    conn = get_connection()
    before = dict(conn.execute("SELECT * FROM user_baseline WHERE user = ?", (user,)).fetchone())

    if verdict == "false_alarm":
        updates = {}
        for feature in FEATURES:
            value = float(session[feature])
            min_col, max_col = f"{feature}_min", f"{feature}_max"
            updates[min_col] = min(before[min_col], value)
            updates[max_col] = max(before[max_col], value)

        conn.execute(f"""
            UPDATE user_baseline SET
                login_hour_min=?, login_hour_max=?,
                files_accessed_min=?, files_accessed_max=?,
                unique_systems_min=?, unique_systems_max=?,
                session_minutes_min=?, session_minutes_max=?
            WHERE user=?
        """, (
            updates["login_hour_min"], updates["login_hour_max"],
            updates["files_accessed_min"], updates["files_accessed_max"],
            updates["unique_systems_min"], updates["unique_systems_max"],
            updates["session_minutes_min"], updates["session_minutes_max"],
            user,
        ))
        conn.commit()

    after = dict(conn.execute("SELECT * FROM user_baseline WHERE user = ?", (user,)).fetchone())

    conn.execute(
        "INSERT INTO feedback_log (user, date, verdict) VALUES (?, ?, ?)",
        (user, session.get("date", ""), verdict),
    )
    conn.commit()
    conn.close()

    return {"before": before, "after": after}



def get_all_baselines() -> dict:
    """{user: baseline row dict} for every user -- one query, used when
    filtering the whole flagged list."""
    conn = get_connection()
    rows = conn.execute("SELECT * FROM user_baseline").fetchall()
    conn.close()
    return {r["user"]: dict(r) for r in rows}


def within_baseline(baseline: dict | None, session: dict) -> bool:
    
    if not baseline:
        return False
    for f in FEATURES:
        v = float(session[f])
        if v < baseline[f"{f}_min"] or v > baseline[f"{f}_max"]:
            return False
    return True


def get_verdicts() -> dict:
    
    conn = get_connection()
    rows = conn.execute("SELECT user, date, verdict FROM feedback_log ORDER BY id").fetchall()
    conn.close()
    return {(r["user"], r["date"]): r["verdict"] for r in rows}


def reset_feedback():
    
    conn = get_connection()
    conn.execute("DELETE FROM user_baseline")
    conn.execute("DELETE FROM feedback_log")
    conn.commit()
    conn.close()


def seed_ranges_from(features_df) -> dict:
    
    out = {}
    for user, g in features_df.groupby("user"):
        out[user] = {}
        for f in FEATURES:
            out[user][f"{f}_min"] = float(g[f].min())
            out[user][f"{f}_max"] = float(g[f].max())
    return out


def cleared_by_feedback(seed: dict | None, widened: dict | None, session: dict) -> bool:
    
    return within_baseline(widened, session) and not within_baseline(seed, session)
