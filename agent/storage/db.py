import sqlite3
from contextlib import contextmanager
from datetime import UTC, datetime

from agent import config

SCHEMA = """
CREATE TABLE IF NOT EXISTS tasks (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    description TEXT NOT NULL,
    source TEXT NOT NULL,
    done INTEGER NOT NULL DEFAULT 0,
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS journal_index (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    entry_date TEXT NOT NULL,
    file_path TEXT NOT NULL,
    source TEXT NOT NULL,
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS conversations (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    role TEXT NOT NULL,
    content TEXT NOT NULL,
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS preferences (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    topic TEXT NOT NULL,
    statement TEXT NOT NULL,
    evidence TEXT NOT NULL DEFAULT '',
    importance INTEGER NOT NULL DEFAULT 2,
    status TEXT NOT NULL,
    reason TEXT NOT NULL DEFAULT '',
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS processed_emails (
    message_id TEXT PRIMARY KEY,
    processed_at TEXT NOT NULL
);
"""


@contextmanager
def get_conn():
    conn = sqlite3.connect(config.DB_PATH)
    conn.row_factory = sqlite3.Row
    try:
        yield conn
        conn.commit()
    finally:
        conn.close()


def init_db() -> None:
    with get_conn() as conn:
        conn.executescript(SCHEMA)


def add_task(description: str, source: str) -> int:
    with get_conn() as conn:
        cur = conn.execute(
            "INSERT INTO tasks (description, source, created_at) VALUES (?, ?, ?)",
            (description, source, datetime.now(UTC).isoformat()),
        )
        return cur.lastrowid


def add_journal_index(entry_date: str, file_path: str, source: str) -> int:
    with get_conn() as conn:
        cur = conn.execute(
            "INSERT INTO journal_index (entry_date, file_path, source, created_at) VALUES (?, ?, ?, ?)",
            (entry_date, file_path, source, datetime.now(UTC).isoformat()),
        )
        return cur.lastrowid


def list_open_tasks() -> list[sqlite3.Row]:
    with get_conn() as conn:
        return conn.execute("SELECT * FROM tasks WHERE done = 0 ORDER BY created_at DESC").fetchall()


def mark_task_done(task_id: int) -> None:
    with get_conn() as conn:
        conn.execute("UPDATE tasks SET done = 1 WHERE id = ?", (task_id,))


def delete_task(task_id: int) -> None:
    with get_conn() as conn:
        conn.execute("DELETE FROM tasks WHERE id = ?", (task_id,))


def add_conversation_turn(role: str, content: str) -> int:
    with get_conn() as conn:
        cur = conn.execute(
            "INSERT INTO conversations (role, content, created_at) VALUES (?, ?, ?)",
            (role, content, datetime.now(UTC).isoformat()),
        )
        return cur.lastrowid


def get_recent_conversation(limit: int = 10) -> list[sqlite3.Row]:
    with get_conn() as conn:
        rows = conn.execute(
            "SELECT * FROM conversations ORDER BY id DESC LIMIT ?", (limit,)
        ).fetchall()
        return list(reversed(rows))
