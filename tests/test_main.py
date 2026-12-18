from unittest.mock import patch

from fastapi.testclient import TestClient

from agent.api.main import CLIENT_HEADER, app
from agent.errors import GoogleApiUnavailableError

client = TestClient(app, headers={CLIENT_HEADER: "1"})


@patch("agent.capabilities.calendar._get_provider")
def test_google_api_unavailable_maps_to_503(mock_get_provider):
    mock_get_provider.side_effect = GoogleApiUnavailableError("Couldn't reach Google Calendar")

    response = client.get("/calendar/events")

    assert response.status_code == 503
    assert response.json() == {"error": "Couldn't reach Google Calendar"}


@patch("agent.core.agent_loop.anthropic_client")
def test_chat_model_unavailable_maps_to_503(mock_anthropic_client):
    mock_anthropic_client.messages.create.side_effect = ConnectionError("boom")

    response = client.post("/chat", json={"message": "hi"})

    assert response.status_code == 503
    assert "Anthropic" in response.json()["error"]


def test_requests_without_the_client_header_are_refused():
    """A page on another site can send a GET or a form POST without a preflight (CSRF)."""
    bare = TestClient(app)
    assert bare.get("/inbox/scan").status_code == 403
    assert bare.post("/memo", files={"file": ("a.m4a", b"x")}).status_code == 403
    assert bare.get("/health").status_code == 200


def test_foreign_host_header_is_refused():
    """DNS rebinding: evil.example re-pointed at 127.0.0.1 is same-origin with itself."""
    r = client.get("/health", headers={"host": "evil.example"})
    assert r.status_code == 400


def test_preflight_from_another_site_is_not_allowed():
    r = TestClient(app).options("/chat", headers={
        "origin": "https://evil.example", "access-control-request-method": "POST",
        "access-control-request-headers": CLIENT_HEADER})
    assert "access-control-allow-origin" not in r.headers


def test_oversized_memo_is_refused(monkeypatch):
    import agent.api.main as main

    monkeypatch.setattr(main, "MAX_MEMO_BYTES", 10)
    assert client.post("/memo", files={"file": ("a.m4a", b"x" * 11)}).status_code == 413
