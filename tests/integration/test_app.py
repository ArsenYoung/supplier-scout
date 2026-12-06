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


def test_lifespan_shares_and_resets_configured_gemini_limiter(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("GEMINI_REQUESTS_PER_MINUTE", "1")

    from app.clients.gemini_rate_limiter import GeminiRateLimiter
    from app.main import app

    async def scenario():
        async with app.router.lifespan_context(app):
            limiter = getattr(app.state, "gemini_rate_limiter", None)
            assert isinstance(limiter, GeminiRateLimiter)
            assert limiter.try_acquire() is True
            same_limiter = app.state.gemini_rate_limiter
            assert same_limiter is limiter
            assert same_limiter.try_acquire() is False

        async with app.router.lifespan_context(app):
            restarted_limiter = app.state.gemini_rate_limiter
            assert isinstance(restarted_limiter, GeminiRateLimiter)
            assert restarted_limiter is not limiter
            assert restarted_limiter.try_acquire() is True
            assert app.state.gemini_rate_limiter is restarted_limiter
            assert restarted_limiter.try_acquire() is False

    asyncio.run(scenario())
