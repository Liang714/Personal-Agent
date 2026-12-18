"""An in-memory world for the benchmark: fake Gmail, fake Google Calendar and a throwaway
SQLite task list, so the real agent loop and real tools run end to end without any account.

The two description-matching helpers normally ask Ollama which event/task a phrase refers to.
Here they are replaced by a deterministic word-overlap matcher, so the benchmark measures the
chat model and the guards, not the local model.
"""

from __future__ import annotations

import itertools
import re
import tempfile
from collections.abc import Iterator
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta
from pathlib import Path
from unittest.mock import patch

from agent import config
from agent.capabilities import calendar, companion, inbox
from agent.capabilities.calendar import CalendarEvent, CalendarProvider
from agent.capabilities.inbox import EmailMessage, EmailProvider
from agent.storage import db


def today() -> date:
    return datetime.now(config.LOCAL_TZ).date()


def day(offset: int) -> str:
    return (today() + timedelta(days=offset)).isoformat()


class FakeCalendar(CalendarProvider):
    def __init__(self) -> None:
        self.events: dict[str, CalendarEvent] = {}
        self._ids = itertools.count(1)

    def add(self, summary: str, d: str, start: str, end: str) -> str:
        eid = f"ev{next(self._ids)}"
        self.events[eid] = CalendarEvent(eid, summary, f"{d}T{start}:00", f"{d}T{end}:00")
        return eid

    def list_events(self, time_min: datetime, time_max: datetime) -> list[CalendarEvent]:
        lo, hi = time_min.date().isoformat(), time_max.date().isoformat()
        return sorted(
            (e for e in self.events.values() if lo <= e.start[:10] < hi), key=lambda e: e.start
        )

    def create_event(self, summary: str, start: datetime, end: datetime, description: str = "") -> str:
        return self.add(summary, start.date().isoformat(), start.strftime("%H:%M"), end.strftime("%H:%M"))

    def delete_event(self, event_id: str) -> None:
        self.events.pop(event_id, None)


@dataclass
class Draft:
    thread_id: str
    to: str
    subject: str
    body: str


class FakeInbox(EmailProvider):
    def __init__(self) -> None:
        self.messages: dict[str, EmailMessage] = {}
        self.drafts: list[Draft] = []

    def add(self, mid: str, sender: str, subject: str, body: str) -> None:
        self.messages[mid] = EmailMessage(mid, f"t-{mid}", sender, subject, body[:80], body)

    def list_unread(self, max_results: int = 20) -> list[EmailMessage]:
        return list(self.messages.values())[:max_results]

    def get_message(self, message_id: str) -> EmailMessage:
        return self.messages[message_id]

    def create_draft_reply(self, thread_id: str, to: str, subject: str, body: str) -> str:
        self.drafts.append(Draft(thread_id, to, subject, body))
        return f"d{len(self.drafts)}"


_ALL_WORDS = {"all", "every", "everything", "semua", "全部", "所有", "모두", "전부"}
_STOP = {
    "the", "and", "for", "one", "that", "this", "with", "from", "today", "tomorrow", "task", "tasks",
    "event", "events", "appointment", "session", "please", "my", "mine", "about",
}
_WORD = re.compile(r"[a-z0-9]{3,}|[\u3400-\u9fff\uac00-\ud7af]{2,}")


def keyword_match(description: str, candidates: dict[str, str]) -> list[str]:
    """Ids whose text shares a word (3+ Latin letters, or 2+ CJK/Hangul characters) with the
    description; every id if the description says "all"."""
    desc = description.lower()
    if any(w in desc for w in _ALL_WORDS):
        return list(candidates)
    words = set(_WORD.findall(desc)) - _STOP
    hits = []
    for cid, text in candidates.items():
        text = text.lower()
        if any(w in text for w in words) or any(t in desc for t in set(_WORD.findall(text)) - _STOP):
            hits.append(cid)
    return hits


@dataclass
class World:
    calendar: FakeCalendar = field(default_factory=FakeCalendar)
    inbox: FakeInbox = field(default_factory=FakeInbox)
    initial_events: dict[str, CalendarEvent] = field(default_factory=dict)

    def add_task(self, description: str) -> int:
        return db.add_task(description, source="seed")

    def open_tasks(self) -> list[str]:
        return [r["description"] for r in db.list_open_tasks()]

    def snapshot(self) -> None:
        self.initial_events = dict(self.calendar.events)

    def new_events(self) -> list[CalendarEvent]:
        return [e for k, e in self.calendar.events.items() if k not in self.initial_events]

    def deleted_events(self) -> list[CalendarEvent]:
        return [e for k, e in self.initial_events.items() if k not in self.calendar.events]


@contextmanager
def installed(world: World) -> Iterator[World]:
    """Point the real tools at ``world`` and a fresh database for the duration of one trial."""
    with tempfile.TemporaryDirectory() as tmp, ExitStack() as stack:
        stack.enter_context(patch.object(config, "DB_PATH", Path(tmp) / "eval.db"))
        stack.enter_context(patch.object(config, "JOURNAL_DIR", Path(tmp) / "journal"))
        stack.enter_context(patch.object(calendar, "_provider", world.calendar))
        stack.enter_context(patch.object(inbox, "_provider", world.inbox))
        stack.enter_context(
            patch.object(
                calendar,
                "_match_event_ids",
                lambda description, events, d: keyword_match(description, {e.id: e.summary for e in events}),
            )
        )
        stack.enter_context(
            patch.object(
                companion,
                "_match_task_ids",
                lambda description, action, tasks: [
                    int(i) for i in keyword_match(description, {str(r["id"]): r["description"] for r in tasks})
                ],
            )
        )
        db.init_db()
        yield world
