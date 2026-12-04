import asyncio
import logging

import httpx


def test_health_without_provider_keys(monkeypatch, tmp_path, caplog):
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("TAVILY_API_KEY", raising=False)
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)
    monkeypatch.delenv("LOG_LEVEL", raising=False)
    caplog.set_level(logging.NOTSET, logger="app")

    from app.main import app

    async def request_health():
        transport = httpx.ASGITransport(app=app)
        async with app.router.lifespan_context(app):
            async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
                return await client.get("/health")

    response = asyncio.run(request_health())

    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


def test_startup_applies_log_level(monkeypatch, tmp_path, caplog):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("LOG_LEVEL", "DEBUG")
    caplog.set_level(logging.NOTSET, logger="app")

    from app.main import app

    async def check_log_level():
        async with app.router.lifespan_context(app):
            assert logging.getLogger("app").getEffectiveLevel() == logging.DEBUG

    asyncio.run(check_log_level())
