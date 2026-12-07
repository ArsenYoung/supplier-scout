import asyncio
import logging
from datetime import datetime, timezone
from unittest.mock import AsyncMock, Mock

import httpx
import pytest

from app.models import GeoStatus, RecommendedSupplier, SearchRequest, SearchResult, SearchWarning
from app.services.search import SearchService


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



@pytest.fixture
def web_app(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("TAVILY_API_KEY", raising=False)
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    from app.main import app

    return app


def search_result(status="success", *, suppliers=(), warnings=()):
    return SearchResult(
        status=status,
        suppliers=list(suppliers),
        warnings=list(warnings),
        retrieved_at=datetime(2026, 12, 6, 12, 0, tzinfo=timezone.utc),
        duration_ms=35,
    )


@pytest.fixture
def suppliers():
    first = RecommendedSupplier(
        name="Сырный цех",
        product="Моцарелла",
        product_match="exact",
        is_b2b=True,
        location="Тверь",
        delivery_regions="Москва",
        phone="+7 900 000-00-10",
        email=None,
        website=None,
        price="600 ₽/кг",
        min_order="10 кг",
        delivery_terms="По будням",
        evidence=[],
        sources={"source-1": "https://example.test/cheese"},
        geo_status=GeoStatus.DELIVERY_CONFIRMED,
        contact_available=True,
        recommendation="Начните с этого поставщика. Уточните цену.",
    )
    second = first.model_copy(update={"name": "Второй поставщик"})
    return [first, second]


def test_search_page_is_available_without_provider_keys(web_app):
    async def scenario():
        async with web_app.router.lifespan_context(web_app):
            transport = httpx.ASGITransport(app=web_app)
            async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
                return await client.get("/")

    response = asyncio.run(scenario())

    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/html")


@pytest.mark.parametrize(
    ("status", "with_suppliers", "warnings", "http_status"),
    [
        pytest.param("success", True, (), 200, id="cards"),
        pytest.param("success", False, (), 200, id="empty"),
        pytest.param("partial", True, (SearchWarning.GEMINI_LIMIT,), 200, id="partial-cards"),
        pytest.param("partial", False, (SearchWarning.TAVILY_ERROR,), 200, id="partial-empty"),
        pytest.param("failed", False, (SearchWarning.TAVILY_LIMIT,), 503, id="provider-failure"),
        pytest.param("failed", False, (SearchWarning.DEADLINE_EXCEEDED,), 504, id="deadline"),
    ],
)
def test_search_returns_service_result(
    web_app, monkeypatch, suppliers, status, with_suppliers, warnings, http_status,
):
    expected = search_result(status, suppliers=suppliers if with_suppliers else (), warnings=warnings)
    service = AsyncMock(spec=SearchService)
    service.search.return_value = expected

    async def scenario():
        async with web_app.router.lifespan_context(web_app):
            monkeypatch.setattr(web_app.state, "search_service", service, raising=False)
            transport = httpx.ASGITransport(app=web_app)
            async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
                return await client.post(
                    "/api/search", json={"product": "  Моцарелла  ", "region": " Москва "},
                )

    response = asyncio.run(scenario())

    assert response.status_code == http_status
    service.search.assert_awaited_once_with(SearchRequest(product="Моцарелла", region="Москва"))
    assert response.json() == expected.model_dump(mode="json")


@pytest.mark.parametrize(
    "payload",
    [
        {"product": "   ", "region": "Москва"},
        {"product": "Сыр"},
        {"product": "Сыр", "region": "x" * 201},
    ],
    ids=["blank-product", "missing-region", "overlong-region"],
)
def test_invalid_search_does_not_call_service(web_app, monkeypatch, payload):
    service = AsyncMock(spec=SearchService)

    async def scenario():
        async with web_app.router.lifespan_context(web_app):
            monkeypatch.setattr(web_app.state, "search_service", service, raising=False)
            transport = httpx.ASGITransport(app=web_app)
            async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
                return await client.post("/api/search", json=payload)

    response = asyncio.run(scenario())

    assert response.status_code == 422
    service.search.assert_not_awaited()


def test_busy_search_is_rejected_and_slot_reopens(web_app, monkeypatch):
    service = AsyncMock(spec=SearchService)
    payload = {"product": "Моцарелла", "region": "Москва"}

    async def scenario():
        entered = asyncio.Event()
        release = asyncio.Event()

        async def hold_search(request):
            entered.set()
            await release.wait()
            return search_result()

        service.search.side_effect = hold_search
        async with web_app.router.lifespan_context(web_app):
            monkeypatch.setattr(web_app.state, "search_service", service, raising=False)
            transport = httpx.ASGITransport(app=web_app)
            async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
                first = asyncio.create_task(client.post("/api/search", json=payload))
                started = asyncio.create_task(entered.wait())
                try:
                    completed, _ = await asyncio.wait(
                        {first, started}, timeout=2, return_when=asyncio.FIRST_COMPLETED,
                    )
                    if first in completed:
                        pytest.fail(f"Первый поиск завершился до входа в сервис: HTTP {first.result().status_code}")
                    assert started in completed, "Первый поиск не вошёл в SearchService"
                    second = await asyncio.wait_for(client.post("/api/search", json=payload), timeout=2)
                    assert second.status_code == 429
                    service.search.assert_awaited_once()
                finally:
                    release.set()
                    started.cancel()
                    await asyncio.gather(first, started, return_exceptions=True)

                assert first.result().status_code == 200
                third = await client.post("/api/search", json=payload)
                assert third.status_code == 200
                assert service.search.await_count == 2

    asyncio.run(scenario())


def test_unexpected_search_error_is_safe_and_slot_reopens(web_app, monkeypatch):
    private_detail = "internal provider detail"
    service = AsyncMock(spec=SearchService)
    service.search.side_effect = [RuntimeError(private_detail), search_result()]
    payload = {"product": "Моцарелла", "region": "Москва"}

    async def scenario():
        async with web_app.router.lifespan_context(web_app):
            monkeypatch.setattr(web_app.state, "search_service", service, raising=False)
            transport = httpx.ASGITransport(app=web_app, raise_app_exceptions=False)
            async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
                failed = await client.post("/api/search", json=payload)
                next_result = await client.post("/api/search", json=payload)
                return failed, next_result

    failed, next_result = asyncio.run(scenario())

    assert failed.status_code == 500
    assert private_detail not in failed.text
    assert next_result.status_code == 200
    assert service.search.await_count == 2



def test_lifespan_passes_shared_http_client_and_limiter_to_search_service(web_app, monkeypatch):
    import app.main as main

    monkeypatch.setenv("TAVILY_API_KEY", "test-tavily")
    monkeypatch.setenv("GEMINI_API_KEY", "test-gemini")
    gemini = Mock()
    tavily = Mock()
    search = Mock()
    monkeypatch.setattr(main, "GeminiClient", gemini, raising=False)
    monkeypatch.setattr(main, "TavilyClient", tavily, raising=False)
    monkeypatch.setattr(main, "SearchService", search, raising=False)

    async def scenario():
        async with web_app.router.lifespan_context(web_app):
            gemini.assert_called_once()
            tavily.assert_called_once()
            search.assert_called_once()
            gemini_http = gemini.call_args.args[0]
            assert gemini_http is tavily.call_args.args[0]
            assert not gemini_http.is_closed
            assert gemini.call_args.kwargs["rate_limiter"] is web_app.state.gemini_rate_limiter
            assert search.call_args.args == (tavily.return_value, gemini.return_value)
            assert web_app.state.search_service is search.return_value
        assert gemini_http.is_closed

    asyncio.run(scenario())
