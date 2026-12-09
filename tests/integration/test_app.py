import asyncio
import json
import logging
from datetime import datetime, timezone
from unittest.mock import AsyncMock, Mock

import httpx
import pytest
from pydantic import SecretStr

from app.clients import gemini, tavily
from app.config import Settings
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


@pytest.fixture
def search_with_mocked_providers(web_app, monkeypatch):
    monkeypatch.setenv("TAVILY_API_KEY", "test-tavily-key")
    monkeypatch.setenv("GEMINI_API_KEY", "test-gemini-key")
    monkeypatch.delenv("GEMINI_MAX_SOURCE_CHARS", raising=False)

    def search(respond):
        mock_transport = httpx.MockTransport(respond)

        async def handle_request(_transport, request):
            return await mock_transport.handle_async_request(request)

        monkeypatch.setattr(httpx.AsyncHTTPTransport, "handle_async_request", handle_request)

        async def scenario():
            async with (
                web_app.router.lifespan_context(web_app),
                httpx.AsyncClient(transport=httpx.ASGITransport(app=web_app), base_url="http://test") as client,
            ):
                return await client.post("/api/search", json={"product": "Моцарелла", "region": "Москва"})

        return asyncio.run(scenario())

    return search


def gemini_extraction_response(*suppliers):
    return httpx.Response(200, json={"candidates": [{
        "finishReason": "STOP",
        "content": {"parts": [{"text": json.dumps({"suppliers": suppliers}, ensure_ascii=False)}]},
    }]})


@pytest.mark.parametrize("fallback_status", [200, 429], ids=["fallback-recovers", "partial-on-fallback-limit"])
def test_search_endpoint_runs_experimental_pipeline(search_with_mocked_providers, fallback_status, monkeypatch):
    from experiments.source_text_cleaning import extractor_v2

    local_query = "Моцарелла оптом отдел продаж телефон Москва"
    delivery_query = "Моцарелла оптом условия доставки Москва"
    title = "Моцарелла оптом | Янтарь"
    product_quote = "Моцарелла для пиццы."
    cleaned_excerpt = f"\n{'а' * 12_100}\n{product_quote}"
    raw_content = f"[Войти](/login){cleaned_excerpt}\n{'б' * 2_000}"
    supplier = {
        "name": "Янтарь", "product": "Моцарелла", "product_match": "exact", "is_b2b": True,
        "location": None, "location_matches_region": None, "delivery_regions": None,
        "delivery_to_target": None, "phone": "+7 900 000-00-10", "email": None, "website": None,
        "price": None, "min_order": None, "delivery_terms": None,
        "evidence": [{"field": "name", "quote": title}, {"field": "product", "quote": product_quote},
                     {"field": "product_match", "quote": product_quote}],
    }
    queries = []
    prompts = []
    monkeypatch.setattr(asyncio, "sleep", AsyncMock())

    def respond(request):
        payload = json.loads(request.content)
        if request.url.host == "api.tavily.com":
            query = payload["query"]
            queries.append(query)
            if query == local_query:
                return httpx.Response(200, json={"results": [{
                    "url": "https://amber.test/catalog", "title": title, "raw_content": raw_content,
                }]})
            assert query == delivery_query
            return httpx.Response(200, json={"results": [{
                "url": "https://other.test/catalog", "content": "Другой источник",
            }]})

        assert request.url.host == "generativelanguage.googleapis.com"
        rules, prompt_data = payload["contents"][0]["parts"][0]["text"].rsplit("\n\n", 1)
        source = json.loads(prompt_data)["source"]
        model = request.url.path.removeprefix("/v1beta/models/").removesuffix(":generateContent")
        prompts.append((model, rules, source))
        if source["title"] == title:
            return gemini_extraction_response(supplier)
        if model == "gemini-3.5-flash-lite":
            return httpx.Response(503)
        return gemini_extraction_response() if fallback_status == 200 else httpx.Response(fallback_status)

    response = search_with_mocked_providers(respond)

    assert response.status_code == 200
    assert sorted(queries) == sorted([local_query, delivery_query])
    assert [model for model, _, _ in prompts] == [
        "gemini-3.5-flash-lite", "gemini-3.5-flash-lite", "gemini-3.1-flash-lite",
    ]
    assert prompts[0][2] == {"title": title, "content": cleaned_excerpt}
    assert all(rules == extractor_v2._RULES for _, rules, _ in prompts)
    result = response.json()
    expected = ("success", []) if fallback_status == 200 else ("partial", ["gemini_limit"])
    assert (result["status"], result["warnings"]) == expected
    row, = result["suppliers"]
    assert (row["name"], row["phone"]) == ("Янтарь", None)
    assert list(row["sources"].values()) == ["https://amber.test/catalog"]
    assert {item["quote"] for item in row["evidence"] if item["field"] == "is_b2b"} == {title}


@pytest.mark.parametrize("title", [None, "Моцарелла оптом | Янтарь"], ids=["no-title", "title-only"])
def test_search_endpoint_omits_incomplete_single_line(search_with_mocked_providers, title):
    prompts = []
    long_line = "Моцарелла оптом. " + "а" * 14_000

    def respond(request):
        payload = json.loads(request.content)
        if request.url.host == "api.tavily.com":
            return httpx.Response(200, json={"results": [{
                "url": "https://amber.test/catalog", "title": title, "raw_content": long_line,
            }]})
        assert request.url.host == "generativelanguage.googleapis.com"
        prompt = payload["contents"][0]["parts"][0]["text"]
        prompts.append(json.loads(prompt.rsplit("\n\n", 1)[-1])["source"])
        return gemini_extraction_response()

    response = search_with_mocked_providers(respond)

    assert response.status_code == 200
    result = response.json()
    assert (result["status"], result["suppliers"], result["warnings"]) == ("success", [], [])
    assert prompts == ([] if title is None else [{"title": title, "content": ""}])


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
    web_app, monkeypatch, suppliers, status, with_suppliers, warnings, http_status, caplog,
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
    assert_search_log(caplog, status, http_status, len(expected.suppliers), warnings)


def assert_search_log(caplog, status, http_status, supplier_count=None, warnings=()):
    started = [record for record in caplog.records if getattr(record, "event", None) == "search.started"]
    finished = [record for record in caplog.records if getattr(record, "event", None) == "search.finished"]
    assert len(started) == len(finished) == 1
    start, end = started[0], finished[0]
    assert isinstance(start.request_id, str) and start.request_id.strip()
    assert start.request_id == end.request_id
    assert caplog.records.index(start) < caplog.records.index(end)
    assert end.status == status
    assert getattr(end, "http_status", None) == http_status
    assert end.duration_ms >= 0
    if supplier_count is not None:
        assert end.supplier_count == supplier_count
        assert list(end.warnings) == list(warnings)


@pytest.mark.parametrize(
    "payload",
    [
        {"product": "   ", "region": "Москва"},
        {"product": "Сыр"},
        {"product": "Сыр", "region": "x" * 201},
    ],
    ids=["blank-product", "missing-region", "overlong-region"],
)
def test_invalid_search_does_not_call_service(web_app, monkeypatch, payload, caplog):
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
    assert not any(
        getattr(record, "event", "").startswith("search.") for record in caplog.records
    )


def test_busy_search_is_rejected_and_slot_reopens(web_app, monkeypatch, caplog):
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
    finished = [record for record in caplog.records if getattr(record, "event", None) == "search.finished"]
    assert [(record.status, record.http_status) for record in finished] == [
        ("busy", 429), ("success", 200), ("success", 200),
    ]
    started = [record for record in caplog.records if getattr(record, "event", None) == "search.started"]
    assert len(started) == 3
    assert len({record.request_id for record in started}) == 3
    assert [record.request_id for record in finished] == [
        started[1].request_id, started[0].request_id, started[2].request_id,
    ]


def test_unexpected_search_error_is_safe_and_slot_reopens(web_app, monkeypatch, caplog):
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
    assert private_detail not in caplog.text
    finished = [record for record in caplog.records if getattr(record, "event", None) == "search.finished"]
    assert [(record.status, record.http_status) for record in finished] == [
        ("unexpected_error", 500), ("success", 200),
    ]
    assert finished[0].request_id != finished[1].request_id


@pytest.mark.parametrize("log_level", ["INFO", "WARNING", "DEBUG"])
def test_search_observability_correlates_parallel_calls_and_respects_log_level(
    web_app, monkeypatch, caplog, log_level,
):
    caplog.set_level(logging.DEBUG)
    caplog.set_level(logging.NOTSET, logger="app")
    monkeypatch.setenv("LOG_LEVEL", log_level)
    tavily_url = "https://tavily.test/search"
    gemini_url = "https://gemini.test/generate"
    tavily_url += "?token=private-tavily-url"
    gemini_url += "?token=private-gemini-url"
    monkeypatch.setattr(tavily, "_SEARCH_URL", tavily_url)
    monkeypatch.setattr(gemini, "_GENERATE_URL", gemini_url)
    requests = []

    async def provider_response(request):
        requests.append(request)
        if request.url.host == "tavily.test":
            return httpx.Response(200, json={"results": [{
                "url": "https://supplier.test/path?token=private-source-url",
                "content": "private-source-content",
            }]})
        return httpx.Response(200, json={
            "provider_metadata": "private-gemini-reply",
            "candidates": [{"finishReason": "STOP", "content": {"parts": [
                {"text": '{"suppliers": []}'},
            ]}}],
        })

    async def scenario():
        async with web_app.router.lifespan_context(web_app):
            async with httpx.AsyncClient(transport=httpx.MockTransport(provider_response)) as http:
                tavily_client = tavily.TavilyClient(
                    http, api_key=SecretStr("private-tavily-key"), timeout_s=1, max_results=2,
                )
                service = SearchService(
                    tavily_client,
                    gemini.GeminiClient(http, api_key=SecretStr("private-gemini-key")),
                    settings=Settings(_env_file=None),
                )
                monkeypatch.setattr(web_app.state, "search_service", service)
                async with httpx.AsyncClient(
                    transport=httpx.ASGITransport(app=web_app), base_url="http://test",
                ) as client:
                    response = await client.post("/api/search", json={
                        "product": "private-product", "region": "private-region",
                    })
                    await tavily_client.search("private-product")
                    return response

    response = asyncio.run(scenario())
    assert response.status_code == 200
    assert [request.url.host for request in requests] == [
        "tavily.test", "tavily.test", "gemini.test", "tavily.test",
    ]
    assert response.json()["status"] == "success"
    assert_private_values_absent(caplog, (
        "private-tavily-url", "private-gemini-url", "private-source-url",
        "private-source-content", "private-tavily-key",
        "private-gemini-key", "private-product", "private-region",
        "private-gemini-reply",
    ))

    events = [record for record in caplog.records
              if getattr(record, "event", "").startswith(("search.", "provider."))]
    if log_level == "WARNING":
        assert not events
    else:
        assert_search_log(caplog, response.json()["status"], 200, 0, response.json()["warnings"])
        *search_events, standalone = events
        assert search_events[-1].event == "search.finished"
        assert {record.request_id for record in search_events} == {search_events[0].request_id}
        assert standalone.event == "provider.finished"
        assert getattr(standalone, "request_id", None) is None
        assert [record.provider for record in search_events if record.event == "provider.finished"] == [
            "tavily", "tavily", "gemini",
        ]


@pytest.mark.parametrize(("outcome", "http_status"), [("unavailable", 503), ("disconnected", 499)])
def test_search_logs_early_outcome(web_app, monkeypatch, caplog, outcome, http_status):
    from app.api import routes

    async def scenario():
        entered = asyncio.Event()
        service = AsyncMock(spec=SearchService)

        async def hold_search(_query):
            entered.set()
            await asyncio.Future()

        async def disconnect(_request):
            await entered.wait()

        service.search.side_effect = hold_search
        async with web_app.router.lifespan_context(web_app):
            monkeypatch.setattr(web_app.state, "search_service", service if http_status == 499 else None)
            monkeypatch.setattr(routes, "wait_for_disconnect", disconnect)
            async with httpx.AsyncClient(
                transport=httpx.ASGITransport(app=web_app), base_url="http://test",
            ) as client:
                return await asyncio.wait_for(client.post("/api/search", json={
                    "product": "Моцарелла", "region": "Москва",
                }), timeout=2)

    response = asyncio.run(scenario())
    assert response.status_code == http_status
    assert_search_log(caplog, outcome, http_status)


def test_cancelled_search_logs_no_http_status(web_app, monkeypatch, caplog):
    payload = {"product": "Моцарелла", "region": "Москва"}

    async def scenario():
        entered = asyncio.Event()
        stopped = asyncio.Event()

        async def hold_search(_query):
            entered.set()
            try:
                await asyncio.Event().wait()
            finally:
                stopped.set()

        service = AsyncMock(spec=SearchService)
        service.search.side_effect = hold_search
        async with web_app.router.lifespan_context(web_app):
            monkeypatch.setattr(web_app.state, "search_service", service)
            async with httpx.AsyncClient(
                transport=httpx.ASGITransport(app=web_app), base_url="http://test",
            ) as client:
                task = asyncio.create_task(client.post("/api/search", json=payload))
                try:
                    await asyncio.wait_for(entered.wait(), timeout=2)
                finally:
                    task.cancel()
                    with pytest.raises(asyncio.CancelledError):
                        await task
        assert stopped.is_set()

    asyncio.run(scenario())
    assert_search_log(caplog, "cancelled", None)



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


def assert_private_values_absent(caplog, values):
    diagnostics = repr(caplog.text) + repr([vars(record) for record in caplog.records])
    leaked = [value for value in values if value in diagnostics]
    assert not leaked, f"Synthetic sensitive values in captured records: {leaked}"


@pytest.mark.parametrize("log_level", ["DEBUG", "INFO", "WARNING"])
@pytest.mark.parametrize("explicit_child_level", [False, True], ids=["inherited", "explicit-child"])
def test_standard_http_transport_does_not_log_sensitive_data(
    web_app, monkeypatch, caplog, log_level, explicit_child_level,
):
    monkeypatch.setenv("LOG_LEVEL", log_level)
    caplog.set_level(logging.DEBUG)
    caplog.set_level(logging.NOTSET, logger="app")
    if explicit_child_level:
        caplog.set_level(logging.DEBUG, logger="httpcore.http11")
        caplog.set_level(logging.DEBUG, logger="httpx.transport_probe")
    received = []

    async def respond(reader, writer):
        try:
            headers = await reader.readuntil(b"\r\n\r\n")
            headers_lower = headers.lower().splitlines()
            length = next(int(line.split(b":")[1]) for line in headers_lower
                          if line.startswith(b"content-length:"))
            received.append((headers, await reader.readexactly(length)))
            body = b'{"results": [], "metadata": "synthetic-response-body"}'
            writer.write(
                b"HTTP/1.1 200 OK\r\nConnection: close\r\n"
                b"Set-Cookie: session=synthetic-response-cookie\r\n"
                + f"Content-Length: {len(body)}\r\n\r\n".encode() + body
            )
            await writer.drain()
        finally:
            writer.close()
            await writer.wait_closed()

    async def scenario():
        server = await asyncio.start_server(respond, "127.0.0.1", 0)
        async with server:
            port = server.sockets[0].getsockname()[1]
            monkeypatch.setattr(tavily, "_SEARCH_URL",
                                f"http://127.0.0.1:{port}/search?token=synthetic-loopback-query")
            async with web_app.router.lifespan_context(web_app):
                if explicit_child_level:
                    logging.getLogger("httpx.transport_probe").debug("synthetic-httpx-child")
                async with httpx.AsyncClient(trust_env=False) as http:
                    client = tavily.TavilyClient(
                        http, api_key=SecretStr("synthetic-authorization"), timeout_s=2, max_results=1,
                    )
                    assert await client.search("synthetic-request-body") == []

    asyncio.run(asyncio.wait_for(scenario(), timeout=4))
    (headers, body), = received
    assert b"token=synthetic-loopback-query" in headers
    assert b"authorization: bearer synthetic-authorization" in headers.lower()
    assert b"synthetic-request-body" in body
    assert_private_values_absent(caplog, (
        "synthetic-loopback-query", "synthetic-authorization", "synthetic-request-body",
        "synthetic-response-cookie", "synthetic-response-body", "synthetic-httpx-child",
    ))


@pytest.mark.parametrize("exit_first", [0, 1], ids=["entry-order", "reverse-order"])
@pytest.mark.parametrize("raise_on_exit", [False, True], ids=["normal", "exception"])
def test_transport_logs_stay_suppressed_until_last_lifespan(caplog, monkeypatch, exit_first, raise_on_exit):
    from fastapi import FastAPI
    from app.main import lifespan

    expected_levels = {"httpx": logging.DEBUG, "httpcore": logging.INFO}
    for name, level in expected_levels.items():
        caplog.set_level(level, logger=name)
    caplog.set_level(logging.INFO, logger="observability.probe")
    loggers = [logging.getLogger(name) for name in expected_levels]
    unrelated = logging.getLogger("observability.probe")
    for logger in loggers:
        monkeypatch.setattr(logger, "disabled", False)
    original = [(logger.level, logger.disabled, logger.propagate) for logger in loggers]

    def probe():
        caplog.clear()
        for logger in loggers:
            logger.critical("synthetic-transport-probe")
        unrelated.info("unrelated-probe")
        assert "unrelated-probe" in caplog.messages
        return [record.name for record in caplog.records
                if record.getMessage() == "synthetic-transport-probe"]

    class LifespanError(Exception):
        pass

    async def scenario():
        entered = [asyncio.Event(), asyncio.Event()]
        release = [asyncio.Event(), asyncio.Event()]

        async def run_app(index):
            app = FastAPI()
            async with lifespan(app):
                entered[index].set()
                await release[index].wait()
                if raise_on_exit and index == exit_first:
                    raise LifespanError("synthetic error")

        async def finish(index):
            release[index].set()
            if raise_on_exit and index == exit_first:
                with pytest.raises(LifespanError):
                    await tasks[index]
            else:
                await tasks[index]

        tasks = []
        try:
            for index in range(2):
                tasks.append(asyncio.create_task(run_app(index)))
                await entered[index].wait()
            during_both = probe()
            await finish(exit_first)
            during_remaining = probe()
            await finish(1 - exit_first)
        finally:
            for event in release:
                event.set()
            await asyncio.gather(*tasks, return_exceptions=True)
        assert during_both == []
        assert during_remaining == [], "Transport logs resumed while a lifespan was still active"
        assert [(logger.level, logger.disabled, logger.propagate) for logger in loggers] == original
        assert probe() == list(expected_levels)

    asyncio.run(asyncio.wait_for(scenario(), timeout=4))


def test_overlapping_searches_keep_child_and_standalone_request_ids_isolated(web_app, monkeypatch, caplog):
    from fastapi import FastAPI
    from app.api.routes import router

    caplog.set_level(logging.INFO, logger="app")
    second_app = FastAPI()
    second_app.include_router(router)

    async def scenario():
        entered = {product: asyncio.Event() for product in ("first", "second")}
        release = {product: asyncio.Event() for product in entered}
        calls = dict.fromkeys(entered, 0)

        async def respond(request):
            if request.url.host == "generativelanguage.googleapis.com":
                return httpx.Response(200, json={
                    "candidates": [{"finishReason": "STOP", "content": {"parts": [
                        {"text": '{"suppliers": []}'},
                    ]}}],
                })
            product = json.loads(request.content)["query"].split()[0]
            if product in entered:
                calls[product] += 1
                if calls[product] == 2:
                    entered[product].set()
                await release[product].wait()
            results = []
            if product == "second":
                results = [
                    {"url": f"https://supplier.test/{index}", "content": f"Supplier {index}"}
                    for index in (1, 2)
                ]
            return httpx.Response(200, json={"results": results})

        async with web_app.router.lifespan_context(web_app):
            async with httpx.AsyncClient(transport=httpx.MockTransport(respond)) as http:
                provider = tavily.TavilyClient(http, api_key=SecretStr("test-key"),
                                               timeout_s=4, max_results=2)
                service = SearchService(
                    provider, gemini.GeminiClient(http, api_key=SecretStr("test-key")),
                    settings=Settings(_env_file=None),
                )
                monkeypatch.setattr(web_app.state, "search_service", service)
                # Each app has its own admission lock, as in separate app instances.
                second_app.state.search_lock = asyncio.Lock()
                second_app.state.search_service = service

                async def search(app, product):
                    async with httpx.AsyncClient(
                        transport=httpx.ASGITransport(app=app), base_url="http://test",
                    ) as client:
                        return await client.post("/api/search", json={"product": product, "region": "Москва"})

                async with asyncio.TaskGroup() as tasks:
                    first = tasks.create_task(search(web_app, "first"))
                    await entered["first"].wait()
                    second = tasks.create_task(search(second_app, "second"))
                    await entered["second"].wait()
                    assert not first.done() and not second.done()
                    assert await provider.search("standalone") == []
                    release["second"].set()
                    assert (await second).status_code == 200
                    release["first"].set()
                    assert (await first).status_code == 200
        assert calls == {"first": 2, "second": 2}

    asyncio.run(asyncio.wait_for(scenario(), timeout=5))
    started = [r for r in caplog.records if getattr(r, "event", None) == "search.started"]
    finished = [r for r in caplog.records if getattr(r, "event", None) == "search.finished"]
    providers = [r for r in caplog.records if getattr(r, "event", None) == "provider.finished"]
    assert len(started) == len(finished) == 2
    first, second = (record.request_id for record in started)
    assert all(isinstance(value, str) and value.strip() for value in (first, second))
    assert first != second
    assert [record.request_id for record in finished] == [second, first]
    assert [getattr(record, "request_id", None)
            for record in providers if record.provider == "tavily"] == [
        None, second, second, first, first,
    ]
    assert [record.request_id for record in providers if record.provider == "gemini"] == [
        second, second,
    ]
    stages = [record for record in caplog.records
              if getattr(record, "event", None) == "search.stage_finished"]
    expected_stages = ["sources", "extraction", "validation", "deduplication", "ranking"]
    assert [(record.request_id, record.stage) for record in stages] == [
        (request_id, stage) for request_id in (second, first) for stage in expected_stages
    ]
    for request_id, expected_counts in [
        (first, (0, 0, 0, 0, 0)),
        (second, (4, 2, 2, 2, 0)),
    ]:
        sources, extraction, *_ = [record for record in stages if record.request_id == request_id]
        assert (
            sources.sources_returned, sources.sources_unique, sources.sources_selected,
            extraction.sources_processed, extraction.candidates,
        ) == expected_counts


@pytest.mark.parametrize("outcome", ["success", "unexpected_error", "cancelled"])
def test_request_context_is_reset_in_the_same_task(web_app, monkeypatch, caplog, outcome):
    caplog.set_level(logging.INFO, logger="app")

    async def scenario():
        entered = asyncio.Event()

        async def search(_query):
            if outcome == "unexpected_error":
                raise RuntimeError("synthetic-internal-error")
            if outcome == "cancelled":
                entered.set()
                await asyncio.Future()
            return search_result()

        service = AsyncMock(spec=SearchService)
        service.search.side_effect = search
        async with web_app.router.lifespan_context(web_app):
            monkeypatch.setattr(web_app.state, "search_service", service)
            provider_transport = httpx.MockTransport(
                lambda _request: httpx.Response(200, json={"results": []}),
            )
            async with (
                httpx.AsyncClient(transport=provider_transport) as http,
                httpx.AsyncClient(transport=httpx.ASGITransport(app=web_app),
                                  base_url="http://test") as client,
            ):
                provider = tavily.TavilyClient(http, api_key=SecretStr("test-key"),
                                               timeout_s=2, max_results=1)

                async def request_then_call_provider():
                    try:
                        return await client.post("/api/search", json={"product": "Сыр", "region": "Москва"})
                    finally:
                        assert await provider.search("after search") == []

                if outcome == "cancelled":
                    task = asyncio.create_task(request_then_call_provider())
                    try:
                        await asyncio.wait_for(entered.wait(), timeout=2)
                    finally:
                        task.cancel()
                        with pytest.raises(asyncio.CancelledError):
                            await task
                else:
                    response = await request_then_call_provider()
                    assert response.status_code == (200 if outcome == "success" else 500)

    asyncio.run(asyncio.wait_for(scenario(), timeout=4))
    status = {"success": 200, "unexpected_error": 500, "cancelled": None}[outcome]
    assert_search_log(caplog, outcome, status)
    provider, = [r for r in caplog.records if getattr(r, "event", None) == "provider.finished"]
    assert getattr(provider, "request_id", None) is None
    assert_private_values_absent(caplog, ("synthetic-internal-error",))
