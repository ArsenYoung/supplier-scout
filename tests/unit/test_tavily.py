import asyncio
import json
import logging
import time
import traceback
from contextlib import asynccontextmanager

import httpx
import pytest
from pydantic import SecretStr

from app.clients.tavily import TavilyClient, TavilyError
from app.models import SourceDocument

API_KEY = "test-tavily-client-key"
QUERY = "Моцарелла для пиццы Москва"


@asynccontextmanager
async def mock_tavily(handler, *, timeout_s=10.0, max_results=6):
    async with httpx.AsyncClient(
        transport=httpx.MockTransport(handler), follow_redirects=True
    ) as http:
        yield TavilyClient(
            http,
            api_key=SecretStr(API_KEY),
            timeout_s=timeout_s,
            max_results=max_results,
        )


def run_search(handler, *, max_results=6):
    async def run():
        async with mock_tavily(handler, max_results=max_results) as client:
            return await client.search(QUERY)

    return asyncio.run(run())


def assert_tavily_log(caplog, outcome, *, http_status=None, error_kind=None):
    records = [record for record in caplog.records
               if getattr(record, "event", None) == "provider.finished"]
    assert len(records) == 1, "Expected one Tavily completion event"
    record = records[0]
    assert (record.provider, record.outcome, record.http_attempted) == ("tavily", outcome, True)
    assert getattr(record, "http_status", None) == http_status
    assert getattr(record, "error_kind", None) == error_kind
    assert record.duration_ms >= 0


def test_tavily_invalid_unicode_does_not_count_an_http_attempt(caplog):
    caplog.set_level(logging.INFO, logger="app")
    requests = []

    def handle(request):
        requests.append(request)
        return httpx.Response(200, json={"results": []})

    async def scenario():
        async with mock_tavily(handle) as client:
            await client.search("synthetic-private-query" + chr(0xD800))

    with pytest.raises(UnicodeEncodeError):
        asyncio.run(scenario())

    assert requests == []
    record, = [record for record in caplog.records
               if getattr(record, "event", None) == "provider.finished"]
    assert (record.provider, record.outcome) == ("tavily", "error")
    assert getattr(record, "http_status", None) is None
    diagnostics = caplog.text + repr([vars(record) for record in caplog.records])
    assert "synthetic-private-query" not in diagnostics
    assert API_KEY not in diagnostics
    assert record.http_attempted is False


def test_search_sends_one_request_and_prefers_raw_content(caplog):
    caplog.set_level(logging.INFO, logger="app")
    requests = []

    def handle(request):
        requests.append(request)
        return httpx.Response(200, json={"results": [{
            "url": "https://example.com/supplier",
            "title": "Поставщик",
            "raw_content": "Полный текст",
            "content": "Сниппет",
        }]})

    documents = run_search(handle, max_results=4)

    assert len(requests) == 1
    request = requests[0]
    assert request.method == "POST"
    assert str(request.url) == "https://api.tavily.com/search"
    assert request.headers["Authorization"] == f"Bearer {API_KEY}"
    assert json.loads(request.content) == {
        "query": QUERY,
        "search_depth": "basic",
        "include_raw_content": True,
        "auto_parameters": False,
        "max_results": 4,
    }
    assert len(documents) == 1
    document = documents[0]
    assert isinstance(document, SourceDocument)
    assert document.id
    assert str(document.url) == "https://example.com/supplier"
    assert document.title == "Поставщик"
    assert document.content == "Полный текст"
    assert_tavily_log(caplog, "success", http_status=200)


@pytest.mark.parametrize(
    "raw_field",
    [{}, {"raw_content": None}, {"raw_content": ""}, {"raw_content": " \n "}],
)
def test_search_uses_content_when_raw_content_is_unavailable(raw_field):
    def handle(_request):
        return httpx.Response(200, json={"results": [{
            "url": "https://example.com/supplier",
            "content": "Резервный текст",
            **raw_field,
        }]})

    documents = run_search(handle)

    assert len(documents) == 1
    assert documents[0].content == "Резервный текст"
    assert documents[0].title is None


def test_source_ids_are_unique_across_search_calls():
    def handle(_request):
        return httpx.Response(200, json={"results": [{
            "id": "provider-id",
            "url": "https://example.com/supplier",
            "content": "Текст",
        }]})

    async def search_twice():
        async with mock_tavily(handle) as client:
            return await client.search(QUERY), await client.search(QUERY)

    first, second = asyncio.run(search_twice())

    assert len(first) == len(second) == 1
    assert first[0].id != second[0].id


def test_search_preserves_valid_sources_when_other_records_are_invalid():
    def handle(_request):
        return httpx.Response(200, json={"results": [
            {"url": "https://example.com/first", "content": "Первый"},
            {"url": "file:///tmp/source", "content": "Неподдерживаемая ссылка"},
            {"url": "https://example.com/no-text", "content": " "},
            None,
            {"url": "https://example.com/second", "content": "Второй"},
        ]})

    documents = run_search(handle)

    assert [str(document.url) for document in documents] == [
        "https://example.com/first",
        "https://example.com/second",
    ]


def test_search_accepts_a_confirmed_empty_result():
    requests = []

    def handle(request):
        requests.append(request)
        return httpx.Response(200, json={"results": []})

    assert run_search(handle) == []
    assert len(requests) == 1


@pytest.mark.parametrize(
    "body",
    [
        b"{",
        b"{}",
        b'{"results": null}',
        b'{"results": {}}',
        b'{"results": [null, {"url": "https://example.com/no-text"}]}',
    ],
    ids=["invalid-json", "no-results-field", "null", "object", "all-invalid"],
)
def test_search_reports_invalid_response_instead_of_empty_success(body):
    with pytest.raises(TavilyError) as error:
        run_search(lambda _request: httpx.Response(200, content=body))

    assert error.value.kind == "invalid_response"


def test_search_reports_deeply_nested_json_as_invalid_response():
    depth = 10_000
    body = b'{"results":' + b"[" * depth + b"null" + b"]" * depth + b"}"

    with pytest.raises(TavilyError) as error:
        run_search(lambda _request: httpx.Response(200, content=body))

    assert error.value.kind == "invalid_response"


def test_search_does_not_expose_invalid_source_values_in_diagnostics(caplog):
    caplog.set_level(logging.DEBUG, logger="app")

    def handle(_request):
        return httpx.Response(200, json={"results": [{
            "url": f"file:///{API_KEY}",
            "content": "Текст",
        }]})

    with pytest.raises(TavilyError) as error:
        run_search(handle)

    assert error.value.kind == "invalid_response"
    assert API_KEY not in "".join(traceback.format_exception(error.value))
    assert API_KEY not in caplog.text


@pytest.mark.parametrize(
    ("status_code", "kind"),
    [
        (302, "http"),
        (401, "access"),
        (403, "access"),
        (429, "rate_limit"),
        (432, "quota"),
        (433, "quota"),
        (500, "http"),
    ],
)
def test_search_classifies_http_errors_without_retry_or_secret(
    status_code, kind, caplog
):
    caplog.set_level(logging.DEBUG, logger="app")
    requests = []

    def handle(request):
        requests.append(request)
        return httpx.Response(
            status_code,
            headers={"Location": "https://example.com/redirect"},
            json={"detail": API_KEY},
        )

    with pytest.raises(TavilyError) as error:
        run_search(handle)

    assert error.value.kind == kind
    assert error.value.status_code == status_code
    assert API_KEY not in "".join(traceback.format_exception(error.value))
    assert API_KEY not in caplog.text
    assert len(requests) == 1
    assert_tavily_log(caplog, "error", http_status=status_code, error_kind=kind)


@pytest.mark.parametrize(
    ("error_type", "kind"),
    [(httpx.ConnectError, "network"), (httpx.ReadTimeout, "timeout")],
)
def test_search_wraps_transport_errors_without_leaking_the_key(
    error_type, kind, caplog
):
    caplog.set_level(logging.DEBUG, logger="app")
    requests = []

    def handle(request):
        requests.append(request)
        raise error_type(f"provider diagnostic: {API_KEY}", request=request)

    with pytest.raises(TavilyError) as error:
        run_search(handle)

    assert error.value.kind == kind
    assert error.value.status_code is None
    assert_tavily_log(caplog, "error", error_kind=kind)
    assert API_KEY not in "".join(traceback.format_exception(error.value))
    assert API_KEY not in caplog.text
    assert len(requests) == 1


@pytest.mark.parametrize("phase", ["request", "body"])
def test_search_enforces_a_deadline_even_when_transport_does_not(phase):
    requests = []
    stopped = False

    async def wait_until_cancelled():
        nonlocal stopped
        try:
            await asyncio.Event().wait()
        finally:
            stopped = True

    class StalledBody(httpx.AsyncByteStream):
        async def __aiter__(self):
            yield b'{"results":'
            await wait_until_cancelled()

    async def handle(request):
        requests.append(request)
        if phase == "request":
            await wait_until_cancelled()
        return httpx.Response(200, stream=StalledBody())

    async def search_with_guard():
        async with mock_tavily(handle, timeout_s=0.02) as client:
            return await asyncio.wait_for(client.search(QUERY), timeout=1)

    with pytest.raises(TavilyError) as error:
        asyncio.run(search_with_guard())

    assert error.value.kind == "timeout"
    assert len(requests) == 1
    assert stopped


def test_search_reports_timeout_when_response_parsing_exhausts_the_budget():
    class SlowJsonResponse(httpx.Response):
        def json(self):
            time.sleep(0.03)
            return super().json()

    async def search():
        def handle(_request):
            return SlowJsonResponse(200, json={"results": []})

        async with mock_tavily(handle, timeout_s=0.01) as client:
            return await client.search(QUERY)

    with pytest.raises(TavilyError) as error:
        asyncio.run(search())

    assert error.value.kind == "timeout"


def test_search_propagates_external_cancellation_to_the_caller(caplog):
    caplog.set_level(logging.INFO, logger="app")
    async def cancel_search():
        started = asyncio.Event()
        stopped = asyncio.Event()

        async def handle(_request):
            started.set()
            try:
                await asyncio.Event().wait()
            finally:
                stopped.set()

        async with mock_tavily(handle) as client:
            async with asyncio.TaskGroup() as group:
                search = group.create_task(client.search(QUERY))
                ready = group.create_task(started.wait())
                await asyncio.wait({search, ready}, return_when=asyncio.FIRST_COMPLETED)
                search.cancel()
                ready.cancel()

            assert started.is_set(), "Поиск не передал запрос транспорту"
            with pytest.raises(asyncio.CancelledError):
                await search
            assert stopped.is_set()

    asyncio.run(asyncio.wait_for(cancel_search(), timeout=1))
    assert_tavily_log(caplog, "cancelled")
