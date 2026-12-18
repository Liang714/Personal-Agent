import tempfile
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, File, HTTPException, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.middleware.trustedhost import TrustedHostMiddleware
from fastapi.responses import JSONResponse
from pydantic import BaseModel

from agent import config
from agent.errors import (
    AgentError,
    ChatModelUnavailableError,
    GoogleApiUnavailableError,
    NotAuthenticatedError,
    ReauthRequiredError,
)
from agent.logging_config import setup_logging
from agent.storage.db import init_db


@asynccontextmanager
async def lifespan(_app: FastAPI):
    config.ensure_dirs()
    setup_logging()
    init_db()
    yield


app = FastAPI(title="personal-agent", lifespan=lifespan)

# Binding to 127.0.0.1 does not stop a web page the user has open in their browser from calling
# this API. Two checks close that:
#  1. CSRF: a page on any site can send "simple" requests (a GET from an <img> tag, a multipart
#     POST from a form) without a CORS preflight, and before this check that was enough to make
#     the agent draft emails (/inbox/scan), spend API credit (/calendar/today) or turn an
#     uploaded file into tasks (/memo). Every request must now carry CLIENT_HEADER. A custom
#     header forces a preflight, and the CORS policy below refuses it for any non-local origin.
#  2. DNS rebinding: a hostile domain re-pointed at 127.0.0.1 is same-origin with itself, so CORS
#     does not apply. TrustedHostMiddleware refuses any Host header but the local names.
CLIENT_HEADER = "X-Personal-Agent"
_OPEN_PATHS = {"/docs", "/openapi.json", "/redoc", "/health"}
MAX_MEMO_BYTES = 50 * 1024 * 1024


@app.middleware("http")
async def require_client_header(request: Request, call_next):
    if request.method != "OPTIONS" and request.url.path not in _OPEN_PATHS and not request.headers.get(CLIENT_HEADER):
        return JSONResponse(status_code=403, content={"error": f"missing {CLIENT_HEADER} header"})
    return await call_next(request)


app.add_middleware(
    CORSMiddleware,
    allow_origin_regex=r"http://(localhost|127\.0\.0\.1):\d+",
    allow_methods=["*"],
    allow_headers=["*"],
)
app.add_middleware(TrustedHostMiddleware, allowed_hosts=["localhost", "127.0.0.1", "testserver"])


@app.get("/health")
def health() -> dict:
    return {"ok": True}


@app.exception_handler(AgentError)
def handle_agent_error(_request, exc: AgentError):
    status = 500
    if isinstance(exc, (ChatModelUnavailableError, GoogleApiUnavailableError)):
        status = 503
    elif isinstance(exc, (NotAuthenticatedError, ReauthRequiredError)):
        status = 401
    return JSONResponse(status_code=status, content={"error": str(exc)})


class ChatRequest(BaseModel):
    message: str


class ChatResponse(BaseModel):
    response: str


@app.post("/chat", response_model=ChatResponse)
def chat(req: ChatRequest) -> ChatResponse:
    from agent.capabilities.companion import load_recent_history, save_turn
    from agent.core.agent_loop import ask

    history = load_recent_history()
    response = ask(req.message, history=history)
    save_turn("user", req.message)
    save_turn("assistant", response)
    return ChatResponse(response=response)


class ChatHistoryTurn(BaseModel):
    role: str
    content: str


@app.get("/chat/history", response_model=list[ChatHistoryTurn])
def chat_history(limit: int = 50) -> list[ChatHistoryTurn]:
    """Past conversation turns, oldest-first, for restoring the chat view on page load."""
    from agent.capabilities.companion import load_recent_history

    return [ChatHistoryTurn(**turn) for turn in load_recent_history(limit=limit)]


@app.post("/memo")
async def memo(file: UploadFile = File(...)) -> dict:
    from agent.capabilities.memos import handle_memo_file

    suffix = Path(file.filename or "").suffix or ".m4a"
    data = await file.read(MAX_MEMO_BYTES + 1)
    if len(data) > MAX_MEMO_BYTES:
        raise HTTPException(status_code=413, detail=f"memo larger than {MAX_MEMO_BYTES // (1024 * 1024)} MB")
    with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tmp:
        tmp.write(data)
        tmp_path = Path(tmp.name)
    try:
        return handle_memo_file(tmp_path)
    finally:
        tmp_path.unlink(missing_ok=True)


@app.get("/inbox/scan")
def inbox_scan(dry_run: bool = False) -> dict:
    from agent.capabilities.inbox import run_scan_and_draft

    return {"result": run_scan_and_draft(dry_run=dry_run)}


@app.get("/calendar/today")
def calendar_today() -> dict:
    from agent.core.agent_loop import ask

    result = ask("What's on my calendar today? Use list_events_on_date. Flag any conflicts or back-to-back meetings.")
    return {"result": result}


class CalendarEventOut(BaseModel):
    id: str
    summary: str
    start: str
    end: str


@app.get("/calendar/events", response_model=list[CalendarEventOut])
def list_calendar_events(date: str = "") -> list[CalendarEventOut]:
    """Real events for the given date ('YYYY-MM-DD', default today), straight from Google
    Calendar — no LLM involved."""
    from agent.capabilities.calendar import _day_range, _get_provider, _resolve_date

    events = _get_provider().list_events(*_day_range(_resolve_date(date)))
    return [CalendarEventOut(id=e.id, summary=e.summary, start=e.start, end=e.end) for e in events]


class CreateEventRequest(BaseModel):
    summary: str
    date: str
    start_time: str
    end_time: str
    description: str = ""


@app.post("/calendar/events")
def create_calendar_event_endpoint(req: CreateEventRequest) -> dict:
    """Create an event directly — no LLM involved, so it can't fail to be called."""
    from agent.capabilities.calendar import create_calendar_event

    result = create_calendar_event(req.summary, req.date, req.start_time, req.end_time, req.description)
    return {"result": result}


@app.delete("/calendar/events/{event_id}")
def delete_calendar_event_endpoint(event_id: str) -> dict:
    """Delete an event by its real id directly — no LLM involved, so it can't fail to be called."""
    from agent.capabilities.calendar import delete_calendar_event

    result = delete_calendar_event(event_id)
    return {"result": result}
