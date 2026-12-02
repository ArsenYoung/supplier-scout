import asyncio
from pathlib import Path
import sys
from types import SimpleNamespace
from unittest.mock import AsyncMock

import httpx

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import main


def request(path):
    async def send():
        transport = httpx.ASGITransport(app=main.app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            return await client.get(path)

    return asyncio.run(send())


def mock_connectivity_client(monkeypatch, fake_get):
    class MockClient:
        async def __aenter__(self):
            return self

        async def __aexit__(self, exc_type, exc, traceback):
            return False

        async def get(self, url, *, timeout):
            return await fake_get(url, timeout=timeout)

    monkeypatch.setattr(
        main,
        "httpx",
        SimpleNamespace(AsyncClient=MockClient, RequestError=httpx.RequestError),
    )


def test_home_page():
    response = request("/")

    assert response.status_code == 200
    assert "text/html" in response.headers["content-type"]
    assert "Supplier Scout Hosting Test" in response.text


def test_health():
    response = request("/health")

    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


def test_slow_uses_asynchronous_sleep(monkeypatch):
    sleep = AsyncMock()
    monkeypatch.setattr(main, "asyncio", SimpleNamespace(sleep=sleep))

    response = request("/slow")

    assert response.status_code == 200
    assert response.json() == {"status": "ok"}
    sleep.assert_awaited_once_with(60)


def test_connectivity_reports_http_responses_and_fixed_targets(monkeypatch):
    calls = []

    async def fake_get(url, *, timeout):
        calls.append((url, timeout))
        return httpx.Response(401 if "tavily" in url else 403)

    mock_connectivity_client(monkeypatch, fake_get)

    response = request("/connectivity?url=https://example.com/")

    assert response.status_code == 200
    assert response.json() == {
        "tavily": {"kind": "http", "status_code": 401},
        "gemini": {"kind": "http", "status_code": 403},
    }
    assert calls == [
        ("https://api.tavily.com/", 10.0),
        ("https://generativelanguage.googleapis.com/", 10.0),
    ]


def test_connectivity_reports_network_errors_separately(monkeypatch):
    async def fake_get(url, *, timeout):
        if "tavily" in url:
            raise httpx.ConnectError("connection failed", request=httpx.Request("GET", url))
        raise httpx.ReadTimeout("timed out", request=httpx.Request("GET", url))

    mock_connectivity_client(monkeypatch, fake_get)

    response = request("/connectivity")

    assert response.status_code == 200
    assert response.json() == {
        "tavily": {
            "kind": "network_error",
            "error": "ConnectError",
            "detail": "connection failed",
        },
        "gemini": {
            "kind": "network_error",
            "error": "ReadTimeout",
            "detail": "timed out",
        },
    }
