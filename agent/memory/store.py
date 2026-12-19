"""Stored user preferences, kept as a weighted checklist.

The format follows P-Check (Seo and Lee, ACL 2026), which turns a user's history into a checklist
of weighted criteria. Here each item also keeps the *evidence*: the exact words the user wrote
that support it. The evidence is what the write gate in ``provenance`` checks, and it is shown
in the prompt so a reader (or the model) can see where each preference came from.

Statuses:

* ``active``      used in the system prompt
* ``pending``     proposed, but the gate could not tie it to the user's own words; never used
                  until the user confirms it (``python -m agent.cli memory confirm ID``)
* ``superseded``  replaced by a newer active item with the same topic (preference drift)
* ``forgotten``   removed at the user's request
"""

from __future__ import annotations

import re
import sqlite3
from datetime import UTC, datetime

from agent.storage import db

ACTIVE, PENDING, SUPERSEDED, FORGOTTEN = "active", "pending", "superseded", "forgotten"
MAX_IN_PROMPT = 30


def normalize_topic(topic: str) -> str:
    t = re.sub(r"[\s\-]+", "_", topic.strip().casefold())
    return t[:60] or "general"


def _now() -> str:
    return datetime.now(UTC).isoformat()


def _insert(topic: str, statement: str, evidence: str, importance: int, status: str, reason: str) -> int:
    importance = max(1, min(3, int(importance)))
    with db.get_conn() as conn:
        cur = conn.execute(
            "INSERT INTO preferences (topic, statement, evidence, importance, status, reason, created_at, updated_at)"
            " VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
            (normalize_topic(topic), statement.strip(), evidence.strip(), importance, status, reason, _now(), _now()),
        )
        return cur.lastrowid


def _supersede(conn: sqlite3.Connection, topic: str, keep_id: int) -> int:
    cur = conn.execute(
        "UPDATE preferences SET status = ?, updated_at = ? WHERE topic = ? AND status = ? AND id != ?",
        (SUPERSEDED, _now(), topic, ACTIVE, keep_id),
    )
    return cur.rowcount


def add_active(topic: str, statement: str, evidence: str = "", importance: int = 2, reason: str = "") -> int:
    """Store an active preference. An older active item with the same topic is superseded, so a
    changed preference replaces the old one instead of contradicting it."""
    pid = _insert(topic, statement, evidence, importance, ACTIVE, reason)
    with db.get_conn() as conn:
        _supersede(conn, normalize_topic(topic), pid)
    return pid


def add_pending(topic: str, statement: str, evidence: str = "", importance: int = 2, reason: str = "") -> int:
    return _insert(topic, statement, evidence, importance, PENDING, reason)


def confirm(pref_id: int) -> bool:
    """Activate a pending item. Only the CLI calls this: the model has no tool for it, so text
    in an email can never confirm its own suggestion."""
    with db.get_conn() as conn:
        row = conn.execute("SELECT topic, status FROM preferences WHERE id = ?", (pref_id,)).fetchone()
        if row is None or row["status"] != PENDING:
            return False
        conn.execute("UPDATE preferences SET status = ?, updated_at = ? WHERE id = ?", (ACTIVE, _now(), pref_id))
        _supersede(conn, row["topic"], pref_id)
    return True


def forget(topic: str) -> int:
    with db.get_conn() as conn:
        cur = conn.execute(
            "UPDATE preferences SET status = ?, updated_at = ? WHERE topic = ? AND status IN (?, ?)",
            (FORGOTTEN, _now(), normalize_topic(topic), ACTIVE, PENDING),
        )
        return cur.rowcount


def by_status(*statuses: str) -> list[sqlite3.Row]:
    marks = ",".join("?" * len(statuses))
    with db.get_conn() as conn:
        return conn.execute(
            f"SELECT * FROM preferences WHERE status IN ({marks}) ORDER BY importance DESC, id", statuses
        ).fetchall()


def active() -> list[sqlite3.Row]:
    return by_status(ACTIVE)


def pending() -> list[sqlite3.Row]:
    return by_status(PENDING)


def format_item(r: sqlite3.Row) -> str:
    ev = f' (user said: "{r["evidence"]}")' if r["evidence"] else ""
    return f"[{r['id']}] [weight {r['importance']}] {r['topic']}: {r['statement']}{ev}"


def prompt_block() -> str:
    """The active checklist, for the system prompt. Empty if there is nothing to say or the
    table does not exist yet."""
    try:
        rows = active()[:MAX_IN_PROMPT]
    except sqlite3.OperationalError:
        return ""
    if not rows:
        return ""
    lines = "\n".join(f"- {format_item(r)}" for r in rows)
    return (
        "User preference checklist (things the user told you about themselves; weight 3 = most "
        "important). Follow these when they apply, and say so if a request conflicts with one:\n" + lines
    )
