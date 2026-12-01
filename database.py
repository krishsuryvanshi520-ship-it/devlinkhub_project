import sqlite3
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path

DB_PATH = Path(__file__).resolve().parent / "grievanceiq.db"


SCHEMA = """
CREATE TABLE IF NOT EXISTS departments (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    name TEXT UNIQUE NOT NULL
);

CREATE TABLE IF NOT EXISTS complaints (
    id TEXT PRIMARY KEY,
    title TEXT NOT NULL,
    description TEXT NOT NULL,
    department TEXT NOT NULL,
    location TEXT NOT NULL,
    complaint_date TEXT NOT NULL,
    status TEXT NOT NULL DEFAULT 'Open',
    priority TEXT NOT NULL DEFAULT 'Medium',
    category TEXT,
    contact TEXT,
    attachment TEXT,
    resolution TEXT,
    resolution_date TEXT,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    is_synthetic INTEGER NOT NULL DEFAULT 0
);

CREATE TABLE IF NOT EXISTS complaint_analysis (
    complaint_id TEXT PRIMARY KEY,
    category TEXT,
    keywords TEXT,
    priority TEXT,
    main_issue TEXT,
    risk_score INTEGER,
    risk_level TEXT,
    risk_reasons TEXT,
    FOREIGN KEY (complaint_id) REFERENCES complaints(id) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS root_causes (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    title TEXT NOT NULL,
    status TEXT NOT NULL DEFAULT 'Hypothesis',
    description TEXT,
    evidence TEXT,
    confidence INTEGER,
    alternative_causes TEXT,
    investigation TEXT,
    cluster_key TEXT,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS complaint_clusters (
    complaint_id TEXT NOT NULL,
    root_cause_id INTEGER,
    cluster_label TEXT,
    similarity_score REAL,
    PRIMARY KEY (complaint_id),
    FOREIGN KEY (complaint_id) REFERENCES complaints(id) ON DELETE CASCADE,
    FOREIGN KEY (root_cause_id) REFERENCES root_causes(id) ON DELETE SET NULL
);

CREATE TABLE IF NOT EXISTS corrective_actions (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    root_cause_id INTEGER,
    title TEXT NOT NULL,
    responsible_department TEXT,
    owner TEXT,
    deadline TEXT,
    status TEXT NOT NULL DEFAULT 'Planned',
    verification_notes TEXT,
    action_start_date TEXT,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    FOREIGN KEY (root_cause_id) REFERENCES root_causes(id) ON DELETE SET NULL
);

CREATE TABLE IF NOT EXISTS action_verifications (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    action_id INTEGER NOT NULL,
    outcome TEXT,
    before_count INTEGER,
    after_count INTEGER,
    observation_start TEXT,
    observation_end TEXT,
    conclusion TEXT,
    notes TEXT,
    created_at TEXT NOT NULL,
    FOREIGN KEY (action_id) REFERENCES corrective_actions(id) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS admin_users (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    name TEXT NOT NULL,
    username TEXT UNIQUE NOT NULL,
    role TEXT NOT NULL DEFAULT 'Administrator'
);
"""


@contextmanager
def get_connection(db_path=None):
    conn = sqlite3.connect(str(db_path or DB_PATH), timeout=10)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")
    try:
        yield conn
    finally:
        conn.close()


def initialize_database(db_path=None, reset=False):
    path = db_path or DB_PATH
    if reset and Path(path).exists():
        Path(path).unlink()
    with get_connection(path) as conn:
        conn.executescript(SCHEMA)
        departments = [
            "IT and Network", "Finance and Fee Payment", "Hostel Maintenance",
            "Scholarship", "Library", "Transportation", "Administration",
            "Infrastructure",
        ]
        conn.executemany(
            "INSERT OR IGNORE INTO departments(name) VALUES (?)",
            [(name,) for name in departments],
        )
        conn.execute(
            "INSERT OR IGNORE INTO admin_users(name, username, role) "
            "VALUES ('Demo Administrator', 'admin', 'Administrator')"
        )
        conn.commit()


def insert_complaint(record, db_path=None):
    now = datetime.now().isoformat(timespec="seconds")
    required = ["title", "description", "department", "location", "complaint_date"]
    if any(not str(record.get(field, "")).strip() for field in required):
        raise ValueError("Required complaint fields cannot be empty.")

    with get_connection(db_path) as conn:
        conn.execute(
            """
            INSERT INTO complaints (
                id, title, description, department, location, complaint_date,
                status, priority, category, contact, attachment, resolution,
                resolution_date, created_at, updated_at, is_synthetic
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                record["id"], record["title"].strip(), record["description"].strip(),
                record["department"], record["location"], record["complaint_date"],
                record.get("status", "Open"), record.get("priority", "Medium"),
                record.get("category"), record.get("contact"), record.get("attachment"),
                record.get("resolution"), record.get("resolution_date"),
                record.get("created_at", now), record.get("updated_at", now),
                int(record.get("is_synthetic", 0)),
            ),
        )
        conn.commit()


def fetch_all(query, params=(), db_path=None):
    with get_connection(db_path) as conn:
        return [dict(row) for row in conn.execute(query, params).fetchall()]
