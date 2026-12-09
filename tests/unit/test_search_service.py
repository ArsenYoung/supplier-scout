import asyncio
import json
import logging
import os
import subprocess
import sys
from datetime import datetime, timedelta, timezone
from importlib import import_module
from importlib.util import find_spec
from pathlib import Path
from unittest.mock import AsyncMock, Mock

import httpx
import pytest
from pydantic import SecretStr, ValidationError

from app import models
from app.clients.gemini import GeminiClient, GeminiError
from app.clients.gemini_rate_limiter import GeminiRateLimiter
from app.clients.tavily import TavilyClient, TavilyError
from app.config import Settings
from app.models import SearchRequest, SourceDocument
from app.observability import request_id
from app.services.search import Extractor, SearchService

REQUEST = SearchRequest(product="моцарелла", region="Москва")
LOCAL_QUERY = "моцарелла оптом отдел продаж телефон Москва"
DELIVERY_QUERY = "моцарелла оптом условия доставки Москва"
EMPTY_RESPONSE = '{"suppliers": []}'
GEMINI_PRIMARY_MODEL = "gemini-3.5-flash-lite"
GEMINI_FALLBACK_MODEL = "gemini-3.1-flash-lite"


def result_model():
    result_type = getattr(models, "SearchResult", None)
    if result_type is None:
        pytest.fail("Контракт отсутствует: app.models.SearchResult", pytrace=False)
    return result_type


def make_service(local, delivery, generate, **limits):
    module_name = "app.services.search"
    if find_spec(module_name) is None:
        pytest.fail("Контракт отсутствует: app.services.search.SearchService", pytrace=False)
    service_type = getattr(import_module(module_name), "SearchService", None)
    if service_type is None:
        pytest.fail("Контракт отсутствует: app.services.search.SearchService", pytrace=False)

    tavily = AsyncMock(spec=TavilyClient)
    gemini = AsyncMock(spec=GeminiClient)

    async def search(query):
        branch = {LOCAL_QUERY: local, DELIVERY_QUERY: delivery}[query]
        if callable(branch):
            return await branch()
        if isinstance(branch, Exception):
            raise branch
        return branch

    async def generate_json(*, prompt, response_schema):
        data = json.loads(prompt.rsplit("\n\n", 1)[-1])
        assert (data["product"], data["region"]) == (REQUEST.product, REQUEST.region)
        return await generate(data["source"]["content"])

    tavily.search.side_effect = search
    gemini.generate_json.side_effect = generate_json
    settings = Settings(_env_file=None, **limits)
    return service_type(tavily, gemini, settings=settings), tavily, gemini


def run(scenario):
    return asyncio.run(asyncio.wait_for(scenario, timeout=3))


def run_in_child(command, *, cwd, env, timeout=8):
    try:
        completed = subprocess.run(
            command, cwd=cwd, env=env, timeout=timeout, stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT, check=False,
        )
    except subprocess.TimeoutExpired as error:
        # subprocess.run kills and reaps the child before raising on timeout.
        output = (error.stdout or b"").decode(errors="replace")
        pytest.fail(f"Дочерний сценарий превысил лимит {timeout:g} с и был завершён.\n{output}", pytrace=False)
    if completed.returncode:
        output = completed.stdout.decode(errors="replace")
        pytest.fail(f"Дочерний сценарий завершился с кодом {completed.returncode}.\n{output}", pytrace=False)


def run_scenario_here(request, tmp_path):
    marker = "SUPPLIER_SCOUT_ISOLATED_SEARCH_TEST"
    scenario = f"{request.node.path}::{request.node.name}"
    if os.environ.get(marker) == scenario:
        return True

    run_in_child(
        [sys.executable, "-B", "-m", "pytest", "-q", "-s", "--tb=short", "-p", "no:cacheprovider", scenario],
        cwd=tmp_path,
        env={
            marker: scenario,
            "PYTHONPATH": str(Path(__file__).resolve().parents[2]),
            "PYTEST_DISABLE_PLUGIN_AUTOLOAD": "1",
        },
    )
    return False


async def wait_for_signal(signal, description):
    print(f"Ожидание: {description}", flush=True)
    return await signal


def source(source_id, *, url=None, content=None):
    return SourceDocument(
        id=source_id,
        url=url or f"https://example.test/{source_id}",
        content=content or source_id,
    )


def offer(name, *, email=None, supported=True):
    product_quote = f"{name}: моцарелла оптом."
    content = product_quote
    evidence = [
        {"field": field, "quote": product_quote}
        for field in ("name", "product", "product_match", "is_b2b")
        if supported or field != "is_b2b"
    ]
    if email:
        contact_quote = f"Контакты компании {name}\nE-mail\n{email}"
        content += f"\n{contact_quote}\nАдрес: Москва, ул. Тестовая, 1"
        evidence.append({"field": "email", "quote": contact_quote})
    return content, json.dumps({"suppliers": [{
        "name": name, "product": REQUEST.product, "product_match": "exact", "is_b2b": True,
        "location": None, "location_matches_region": None, "delivery_regions": None,
        "delivery_to_target": None, "phone": None, "email": email, "website": None,
        "price": None, "min_order": None, "delivery_terms": None, "evidence": evidence,
    }]}, ensure_ascii=False)


async def empty_extraction(_content):
    return EMPTY_RESPONSE


def service_with_gemini_http(http, limiter, documents, *, concurrency=2, **limits):
    tavily = AsyncMock(spec=TavilyClient)
    tavily.search.side_effect = lambda query: {LOCAL_QUERY: documents, DELIVERY_QUERY: []}[query]
    gemini = GeminiClient(http, api_key=SecretStr("test-key"), rate_limiter=limiter)
    settings = Settings(_env_file=None, search_extraction_concurrency=concurrency, **limits)
    return SearchService(tavily, gemini, settings=settings)


def gemini_response(reply):
    return httpx.Response(200, json={"candidates": [{
        "finishReason": "STOP",
        "content": {"parts": [{"text": reply}]},
    }]})


def gemini_request_content(request):
    prompt = json.loads(request.content)["contents"][0]["parts"][0]["text"]
    return json.loads(prompt.rsplit("\n\n", 1)[-1])["source"]["content"]


def gemini_request_model(request):
    return request.url.path.removeprefix("/v1beta/models/").removesuffix(":generateContent")


@pytest.fixture
def gemini_retry_wait(monkeypatch):
    started = asyncio.Event()
    release = asyncio.Event()
    finished = asyncio.Event()
    original_sleep = asyncio.sleep

    async def sleep(delay):
        if delay == 0:
            await original_sleep(0)
            return
        started.set()
        try:
            await release.wait()
        finally:
            finished.set()

    monkeypatch.setattr(asyncio, "sleep", sleep)
    return started, release, finished


async def assert_reached_before_completion(signal, operation, message):
    waiter = asyncio.create_task(signal.wait())
    try:
        await asyncio.wait((waiter, operation), return_when=asyncio.FIRST_COMPLETED)
        assert signal.is_set(), message
    finally:
        waiter.cancel()
        await asyncio.gather(waiter, return_exceptions=True)


def test_gemini_minute_limit_survives_sequential_searches():
    async def scenario():
        now = 0.0
        limiter = GeminiRateLimiter(1, clock=lambda: now)
        content, reply = offer("Янтарь")
        requests = []

        def handle(request):
            requests.append(request)
            return gemini_response(reply)

        async with httpx.AsyncClient(transport=httpx.MockTransport(handle)) as http:
            service = service_with_gemini_http(http, limiter, [source("ready", content=content)])
            first = await service.search(REQUEST)
            second = await service.search(REQUEST)
            now = 60.0
            third = await service.search(REQUEST)

        assert [row.name for row in first.suppliers] == ["Янтарь"]
        assert (first.status, third.status) == ("success", "success")
        assert len(requests) == 2
        assert second.suppliers == []
        assert second.warnings == ["gemini_limit"]
        assert [row.name for row in third.suppliers] == ["Янтарь"]

    run(scenario())


def test_gemini_local_limit_preserves_ready_and_in_flight_results(monkeypatch):
    async def scenario():
        ready_content, ready_reply = offer("Янтарь")
        running_content, running_reply = offer("Рассвет")
        both_waiting = asyncio.Event()
        queued_finished = asyncio.Event()
        release_ready = asyncio.Event()
        release_running = asyncio.Event()
        extraction_starts = []
        http_starts = []
        http_completed = []
        waiters = 0
        limiter = GeminiRateLimiter(2, clock=lambda: 0.0)
        original_acquire = asyncio.Semaphore.acquire
        original_extract = Extractor.extract

        async def track_acquire(semaphore):
            nonlocal waiters
            if semaphore.locked():
                waiters += 1
                if waiters == 2:
                    asyncio.current_task().add_done_callback(lambda _: queued_finished.set())
                    both_waiting.set()
            return await original_acquire(semaphore)

        async def track_extract(self, document, request):
            extraction_starts.append(document.id)
            return await original_extract(self, document, request)

        async def handle(request):
            prompt = json.loads(request.content)["contents"][0]["parts"][0]["text"]
            content = json.loads(prompt.rsplit("\n\n", 1)[-1])["source"]["content"]
            http_starts.append(content)
            if content == ready_content:
                await release_ready.wait()
                reply = ready_reply
            elif content == running_content:
                await release_running.wait()
                reply = running_reply
            else:
                reply = EMPTY_RESPONSE
            http_completed.append(content)
            return gemini_response(reply)

        monkeypatch.setattr(asyncio.Semaphore, "acquire", track_acquire)
        monkeypatch.setattr(Extractor, "extract", track_extract)
        documents = [
            source("ready", content=ready_content), source("running", content=running_content),
            source("limited"), source("queued"),
        ]
        async with httpx.AsyncClient(transport=httpx.MockTransport(handle)) as http:
            service = service_with_gemini_http(http, limiter, documents)
            search = asyncio.create_task(service.search(REQUEST))
            try:
                await both_waiting.wait()
                release_ready.set()
                await queued_finished.wait()
                assert ready_content in http_completed
                assert running_content not in http_completed
                assert not search.done()
                release_running.set()
                result = await search
            finally:
                if not search.done():
                    search.cancel()
                    await asyncio.gather(search, return_exceptions=True)

        assert {row.name for row in result.suppliers} == {"Янтарь", "Рассвет"}
        assert ready_content in http_completed and running_content in http_completed
        assert extraction_starts == ["ready", "running", "limited"]
        assert http_starts == [ready_content, running_content]
        assert (result.status, result.warnings) == ("partial", ["gemini_limit"])

    run(scenario())


def test_search_preserves_local_limit_warning_when_deadline_cancels_http(
    monkeypatch, request, tmp_path,
):
    if not run_scenario_here(request, tmp_path):
        return

    async def scenario():
        loop = asyncio.get_running_loop()
        now = loop.time()
        ready_finished = asyncio.Event()
        running_started = asyncio.Event()
        limited_finished = asyncio.Event()
        running_cancelled = asyncio.Event()
        release_cleanup = asyncio.Event()
        running_cleaned = asyncio.Event()
        http_starts = []
        content, reply = offer("Янтарь")
        original_generate = GeminiClient.generate_json

        async def generate(self, *, prompt, response_schema):
            source_content = json.loads(prompt.rsplit("\n\n", 1)[-1])["source"]["content"]
            if source_content == "limited":
                await ready_finished.wait()
                await running_started.wait()
                asyncio.current_task().add_done_callback(lambda _: limited_finished.set())
                raise GeminiError("local_rate_limit")
            return await original_generate(self, prompt=prompt, response_schema=response_schema)

        async def handle(request):
            prompt = json.loads(request.content)["contents"][0]["parts"][0]["text"]
            source_content = json.loads(prompt.rsplit("\n\n", 1)[-1])["source"]["content"]
            http_starts.append(source_content)
            if source_content == content:
                asyncio.current_task().add_done_callback(lambda _: ready_finished.set())
                return gemini_response(reply)
            assert source_content == "running"
            running_started.set()
            try:
                await asyncio.Future()
            except asyncio.CancelledError:
                running_cancelled.set()
                await release_cleanup.wait()
                running_cleaned.set()
                raise

        monkeypatch.setattr(GeminiClient, "generate_json", generate)
        monkeypatch.setattr(loop, "time", lambda: now)
        documents = [source("ready", content=content), source("running"), source("limited")]
        async with httpx.AsyncClient(transport=httpx.MockTransport(handle)) as http:
            service = service_with_gemini_http(
                http, None, documents, concurrency=3, search_external_deadline_s=5.0,
            )
            search = asyncio.create_task(service.search(REQUEST))
            try:
                await wait_for_signal(limited_finished.wait(), "локальный отказ обработан до дедлайна")
                assert not search.done()
                assert not running_cancelled.is_set()
                now += 6.0
                await wait_for_signal(running_cancelled.wait(), "общий дедлайн отменил активный HTTP")
                assert not search.done()
                assert not running_cleaned.is_set()
                release_cleanup.set()
                result = await wait_for_signal(search, "поиск завершён после очистки HTTP")
            finally:
                release_cleanup.set()
                if not search.done():
                    search.cancel()
                    await asyncio.gather(search, return_exceptions=True)

        assert running_cleaned.is_set()
        assert sorted(http_starts) == sorted([content, "running"])
        assert [row.name for row in result.suppliers] == ["Янтарь"]
        assert (result.status, result.warnings) == ("partial", ["gemini_limit", "deadline_exceeded"])

    asyncio.run(scenario())


def test_search_cancellation_while_waiting_for_semaphore_spends_no_extra_permission(monkeypatch):
    async def scenario():
        request_started = asyncio.Event()
        waiter_blocked = asyncio.Event()
        active_request_cancelled = asyncio.Event()
        requests = []
        limiter = Mock(wraps=GeminiRateLimiter(2, clock=lambda: 0.0))
        original_acquire = asyncio.Semaphore.acquire

        async def track_acquire(semaphore):
            if semaphore.locked():
                waiter_blocked.set()
            return await original_acquire(semaphore)

        async def handle(request):
            requests.append(request)
            request_started.set()
            try:
                await asyncio.Future()
            finally:
                active_request_cancelled.set()

        monkeypatch.setattr(asyncio.Semaphore, "acquire", track_acquire)
        async with httpx.AsyncClient(transport=httpx.MockTransport(handle)) as http:
            service = service_with_gemini_http(
                http, limiter, [source("active"), source("queued")], concurrency=1,
            )
            search = asyncio.create_task(service.search(REQUEST))
            try:
                await request_started.wait()
                await waiter_blocked.wait()
                search.cancel()
                with pytest.raises(asyncio.CancelledError):
                    await search
            finally:
                if not search.done():
                    search.cancel()
                    await asyncio.gather(search, return_exceptions=True)

        assert active_request_cancelled.is_set()
        assert len(requests) == 1
        limiter.try_acquire.assert_called_once_with()

    run(scenario())


def test_search_result_serializes_utc_timestamp_status_and_warnings():
    retrieved_at = datetime(2026, 12, 6, 10, tzinfo=timezone.utc)
    result = result_model()(
        status="partial", suppliers=[], warnings=["gemini_error"],
        retrieved_at=retrieved_at, duration_ms=15,
    )

    data = result.model_dump(mode="json")
    assert datetime.fromisoformat(data.pop("retrieved_at")) == retrieved_at
    assert data == {"status": "partial", "suppliers": [], "warnings": ["gemini_error"], "duration_ms": 15}


@pytest.mark.parametrize(("invalid", "location"), [
    ({"status": "unknown"}, ("status",)),
    ({"warnings": ["raw_provider_diagnostic"]}, ("warnings", 0)),
    ({"retrieved_at": datetime(2026, 12, 6)}, ("retrieved_at",)),
    ({"duration_ms": -1}, ("duration_ms",)),
])
def test_search_result_rejects_invalid_fields(invalid, location):
    data = {
        "status": "success", "suppliers": [], "warnings": [],
        "retrieved_at": datetime(2026, 12, 6, tzinfo=timezone.utc), "duration_ms": 0,
    }
    model = result_model()
    with pytest.raises(ValidationError) as error:
        model.model_validate(data | invalid)
    assert error.value.errors()[0]["loc"] == location


def test_search_applies_existing_validation_deduplication_ranking_and_recommendations(caplog):
    caplog.set_level(logging.INFO, logger="app")
    preferred, preferred_reply = offer("Янтарь", email="sales@amber.test")
    less_contactable, less_contactable_reply = offer("Агро")
    rejected, rejected_reply = offer("Витрина", supported=False)
    replies = {preferred: preferred_reply, less_contactable: less_contactable_reply,
               rejected: rejected_reply}

    async def generate(content):
        return replies.get(content, EMPTY_RESPONSE)

    agro = source("agro", content=less_contactable)
    amber = source("amber-1", content=preferred)
    service, tavily, gemini = make_service(
        [agro, source("amber-2", content=preferred), agro, source("empty-local"), source("tail-local")],
        [amber, source("shop", content=rejected), amber, source("empty-delivery"), source("tail-delivery")],
        generate,
    )
    result = run(service.search(REQUEST))

    assert isinstance(result, result_model())
    assert (result.status, result.warnings) == ("success", [])
    assert result.retrieved_at.utcoffset() == timedelta(0)
    assert result.duration_ms >= 0
    assert [row.name for row in result.suppliers] == ["Янтарь", "Агро"]
    preferred_row, other_row = result.suppliers
    assert preferred_row.contact_available
    assert set(preferred_row.sources) == {"amber-1", "amber-2"}
    assert {item.source_id for item in preferred_row.evidence if item.field == "email"} == {
        "amber-1", "amber-2",
    }
    assert "Уточните цену." in preferred_row.recommendation
    assert "найти способ связи" in other_row.recommendation
    assert tavily.search.await_count == 2
    assert gemini.generate_json.await_count == 6

    stages = [record for record in caplog.records
              if getattr(record, "event", None) == "search.stage_finished"]
    assert [record.stage for record in stages] == [
        "sources", "extraction", "validation", "deduplication", "ranking",
    ]
    sources, extraction, validation_stage, deduplication, ranking = stages
    assert (sources.sources_returned, sources.sources_unique, sources.sources_selected) == (10, 8, 6)
    assert (extraction.sources_processed, extraction.candidates) == (6, 4)
    assert (validation_stage.accepted, validation_stage.rejected) == (3, 1)
    assert validation_stage.rejection_reasons == {"missing_required_evidence": 1}
    assert (deduplication.suppliers_before, deduplication.suppliers_after) == (3, 2)
    assert ranking.supplier_count == 2
    assert all(record.duration_ms >= 0 for record in stages)


def test_search_uses_configured_excerpt_for_both_extraction_and_validation():
    text, reply = offer("Янтарь")
    document = source("long", content=("x" * 12_000) + "\n" + text)

    async def generate(content):
        assert content == document.content
        return reply

    service, _, _ = make_service([document], [], generate, gemini_max_source_chars=12_100)
    result = run(service.search(REQUEST))
    assert [row.name for row in result.suppliers] == ["Янтарь"]


def test_parallel_tavily_interleaves_before_dedup_and_caps_extraction_at_three():
    async def scenario():
        local_started = asyncio.Event()
        delivery_ready = asyncio.Event()
        first_wave_started = asyncio.Event()
        release_first_wave = asyncio.Event()
        starts = []
        active = peak = 0
        shared = source("local-shared", url="https://EXAMPLE.test/shared")
        same_url = source("delivery-shared", url="https://example.test/shared")
        local_docs = [shared, source("local-repeat", url=str(shared.url)),
                      *(source(f"local-{n}") for n in range(2, 8))]

        async def local():
            local_started.set()
            await delivery_ready.wait()
            return local_docs

        async def delivery():
            await local_started.wait()
            delivery_ready.set()
            return [same_url, source("delivery-2")]

        async def generate(content):
            nonlocal active, peak
            starts.append(content)
            active += 1
            peak = max(peak, active)
            if len(starts) == 3:
                first_wave_started.set()
            try:
                await release_first_wave.wait()
                return EMPTY_RESPONSE
            finally:
                active -= 1

        service, tavily, gemini = make_service(local, delivery, generate)
        task = asyncio.create_task(service.search(REQUEST))
        try:
            await asyncio.wait_for(first_wave_started.wait(), timeout=1)
            assert starts == ["local-shared", "delivery-2", "local-2"]
            release_first_wave.set()
            result = await task
        finally:
            release_first_wave.set()
            if not task.done():
                task.cancel()
                await asyncio.gather(task, return_exceptions=True)
        assert starts == ["local-shared", "delivery-2", "local-2", "local-3", "local-4", "local-5"]
        assert peak == 3
        assert active == 0
        assert {call.args[0] for call in tavily.search.await_args_list} == {LOCAL_QUERY, DELIVERY_QUERY}
        assert tavily.search.await_count == 2
        assert gemini.generate_json.await_count == 6
        assert (result.status, result.suppliers, result.warnings) == ("success", [], [])

    run(scenario())


def test_search_respects_lower_configured_document_cap():
    selected = []

    async def generate(content):
        selected.append(content)
        return EMPTY_RESPONSE

    service, _, gemini = make_service(
        [source("local")], [source("delivery")], generate, search_max_documents=1,
    )
    result = run(service.search(REQUEST))

    assert result.status == "success"
    assert selected == ["local"]
    gemini.generate_json.assert_awaited_once()


@pytest.mark.parametrize(
    ("local", "delivery", "reply", "status", "warnings", "extractions"),
    [
        ([], [], EMPTY_RESPONSE, "success", [], 0),
        (TavilyError("timeout"), [], EMPTY_RESPONSE, "partial", ["tavily_error"], 0),
        (TavilyError("quota", status_code=432), TavilyError("network"), EMPTY_RESPONSE,
         "failed", ["tavily_error", "tavily_limit"], 0),
        ([source("doc")], TavilyError("network"), EMPTY_RESPONSE, "partial", ["tavily_error"], 1),
        ([source("doc")], [], "invalid JSON", "partial", ["extraction_error"], 1),
        ([source("doc")], TavilyError("network"), GeminiError("timeout"),
         "failed", ["tavily_error", "gemini_error"], 1),
    ],
    ids=["both-empty", "empty-and-error", "both-tavily-errors", "zero-candidates-and-error",
         "empty-and-invalid-extraction", "all-processing-failed"],
)
def test_empty_status_depends_on_successful_processing(local, delivery, reply, status, warnings, extractions):
    async def generate(_content):
        if isinstance(reply, GeminiError):
            raise reply
        return reply

    service, tavily, gemini = make_service(local, delivery, generate)
    result = run(service.search(REQUEST))

    assert (result.status, result.suppliers, result.warnings) == (status, [], warnings)
    assert tavily.search.await_count == 2
    assert gemini.generate_json.await_count == extractions


def test_gemini_429_stops_queued_documents_and_keeps_running_results(monkeypatch, request, tmp_path):
    if not run_scenario_here(request, tmp_path):
        return

    async def scenario():
        ready_started = asyncio.Event()
        waiter_blocked = asyncio.Event()
        waiter_left_queue = asyncio.Event()
        queued_finished = asyncio.Event()
        allow_rate_limit = asyncio.Event()
        rate_limit_raised = asyncio.Event()
        limited_finished = asyncio.Event()
        release_running = asyncio.Event()
        ready_returned = asyncio.Event()
        ready_worker = None
        content, reply = offer("Янтарь")
        extractor_starts = []
        cancelled = []
        original_extract = Extractor.extract
        original_acquire = asyncio.Semaphore.acquire
        original_exit = asyncio.Semaphore.__aexit__

        async def track_waiter(semaphore):
            if not semaphore.locked():
                return await original_acquire(semaphore)
            asyncio.current_task().add_done_callback(lambda _: queued_finished.set())
            waiter_blocked.set()
            try:
                return await original_acquire(semaphore)
            finally:
                waiter_left_queue.set()

        async def let_woken_waiter_run(semaphore, *exception):
            result = await original_exit(semaphore, *exception)
            if rate_limit_raised.is_set():
                await waiter_left_queue.wait()
            return result

        async def track_extract(self, document, request):
            extractor_starts.append(document.id)
            return await original_extract(self, document, request)

        async def generate(prompt_content):
            nonlocal ready_worker
            if prompt_content == "limited":
                asyncio.current_task().add_done_callback(lambda _: limited_finished.set())
                await allow_rate_limit.wait()
                rate_limit_raised.set()
                raise GeminiError("rate_limit", status_code=429)
            if prompt_content == content:
                ready_worker = asyncio.current_task()
                ready_started.set()
                try:
                    await release_running.wait()
                except asyncio.CancelledError:
                    cancelled.append("ready")
                    raise
                ready_returned.set()
                return reply
            pytest.fail(f"После Gemini 429 начался запрос для {prompt_content}")

        monkeypatch.setattr(Extractor, "extract", track_extract)
        monkeypatch.setattr(asyncio.Semaphore, "acquire", track_waiter)
        monkeypatch.setattr(asyncio.Semaphore, "__aexit__", let_woken_waiter_run)
        service, _, gemini = make_service(
            [source("limited"), source("ready", content=content), source("queued")],
            [], generate, search_extraction_concurrency=2,
        )
        task = asyncio.create_task(service.search(REQUEST))
        try:
            await wait_for_signal(ready_started.wait(), "второй вызов Gemini начался")
            await wait_for_signal(waiter_blocked.wait(), "третий документ занял очередь семафора")
            allow_rate_limit.set()
            await wait_for_signal(limited_finished.wait(), "задача с Gemini 429 завершилась")
            await wait_for_signal(queued_finished.wait(), "задача из очереди завершилась")
            assert rate_limit_raised.is_set()
            assert waiter_left_queue.is_set()
            assert extractor_starts == ["limited", "ready"]
            assert gemini.generate_json.await_count == 2
            assert cancelled == []
            assert not ready_returned.is_set()
            assert not ready_worker.done()
            assert not ready_worker.cancelling()
            assert not task.done()

            release_running.set()
            result = await wait_for_signal(task, "результат поиска после Gemini 429")
        finally:
            allow_rate_limit.set()
            release_running.set()
            if not task.done():
                task.cancel()
                await asyncio.gather(task, return_exceptions=True)
        assert extractor_starts == ["limited", "ready"]
        assert gemini.generate_json.await_count == 2
        assert cancelled == []
        assert ready_returned.is_set()
        assert [row.name for row in result.suppliers] == ["Янтарь"]
        assert (result.status, result.warnings) == ("partial", ["gemini_limit"])

    asyncio.run(scenario())


def test_deadline_is_checked_after_acquiring_semaphore_before_extraction(monkeypatch):
    async def scenario():
        loop = asyncio.get_running_loop()
        original_time = loop.time
        offset = 0.0
        extractor_starts = []
        waiter_blocked = asyncio.Event()
        original_extract = Extractor.extract
        original_acquire = asyncio.Semaphore.acquire

        async def expire_when_waiter_gets_permit(semaphore):
            nonlocal offset
            must_wait = semaphore.locked()
            if must_wait:
                waiter_blocked.set()
            result = await original_acquire(semaphore)
            if must_wait:
                offset = 2.0
            return result

        async def track_extract(self, document, request):
            extractor_starts.append(document.id)
            return await original_extract(self, document, request)

        async def generate(content):
            assert content == "first"
            await waiter_blocked.wait()
            return EMPTY_RESPONSE

        monkeypatch.setattr(asyncio.Semaphore, "acquire", expire_when_waiter_gets_permit)
        monkeypatch.setattr(Extractor, "extract", track_extract)
        monkeypatch.setattr(loop, "time", lambda: original_time() + offset)
        service, _, gemini = make_service(
            [source("first"), source("queued")], [], generate,
            search_external_deadline_s=1.0, search_extraction_concurrency=1,
        )
        result = await service.search(REQUEST)
        assert extractor_starts == ["first"]
        assert gemini.generate_json.await_count == 1
        assert (result.status, result.warnings) == ("partial", ["deadline_exceeded"])

    run(scenario())


@pytest.mark.parametrize("completed_branch_is_empty", [True, False], ids=["empty", "unprocessed-docs"])
def test_tavily_deadline_cancels_and_drains_pending_branch(completed_branch_is_empty):
    async def scenario():
        children = []
        cleaned = []

        async def hang():
            children.append(asyncio.current_task())
            try:
                await asyncio.Future()
            finally:
                await asyncio.sleep(0)
                cleaned.append("delivery")

        completed = [] if completed_branch_is_empty else [source("unprocessed")]
        service, _, gemini = make_service(
            completed, hang, empty_extraction, search_external_deadline_s=0.1,
        )
        result = await service.search(REQUEST)
        assert cleaned == ["delivery"]
        assert children[0].cancelled()
        gemini.generate_json.assert_not_awaited()
        expected_status = "partial" if completed_branch_is_empty else "failed"
        assert (result.status, result.suppliers, result.warnings) == (
            expected_status, [], ["deadline_exceeded"],
        )

    run(scenario())


def test_extraction_deadline_preserves_ready_suppliers_and_drains_running_and_waiting_tasks(caplog):
    caplog.set_level(logging.INFO, logger="app")
    async def scenario():
        baseline_tasks = asyncio.all_tasks()
        content, reply = offer("Янтарь")
        starts = []
        cleaned = []

        async def generate(prompt_content):
            starts.append(prompt_content)
            if prompt_content == content:
                return reply
            try:
                await asyncio.Future()
            finally:
                await asyncio.sleep(0)
                cleaned.append(prompt_content)

        service, _, gemini = make_service(
            [source("done", content=content), source("running-a"), source("running-b"),
             source("running-c"), source("queued-a"), source("queued-b")],
            [], generate, search_external_deadline_s=0.1,
        )
        result = await service.search(REQUEST)

        assert starts == [content, "running-a", "running-b", "running-c"]
        assert set(cleaned) == {"running-a", "running-b", "running-c"}
        assert asyncio.all_tasks() == baseline_tasks
        assert gemini.generate_json.await_count == 4
        assert [row.name for row in result.suppliers] == ["Янтарь"]
        assert (result.status, result.warnings) == ("partial", ["deadline_exceeded"])

    run(scenario())
    records = [record for record in caplog.records
               if getattr(record, "event", None) == "search.stage_finished"
               and record.stage == "extraction"]
    assert len(records) == 1, "Expected extraction metrics even after deadline"
    assert (records[0].sources_processed, records[0].candidates) == (1, 1)


def test_extraction_deadline_without_successfully_processed_sources_fails():
    async def generate(_content):
        await asyncio.Future()

    service, _, _ = make_service(
        [source("local")], [source("delivery")], generate, search_external_deadline_s=0.1,
    )
    result = run(service.search(REQUEST))

    assert (result.status, result.suppliers, result.warnings) == ("failed", [], ["deadline_exceeded"])


def test_extraction_uses_remaining_tavily_budget_instead_of_restarting_it(monkeypatch, request, tmp_path):
    if not run_scenario_here(request, tmp_path):
        return

    async def scenario():
        loop = asyncio.get_running_loop()
        start = loop.time()
        elapsed = 0.0
        tavily_started = asyncio.Event()
        release_tavily = asyncio.Event()
        ready_returned = asyncio.Event()
        slow_started = asyncio.Event()
        probe_slow = asyncio.Event()
        slow_pending_before_deadline = asyncio.Event()
        slow_cancelled = asyncio.Event()
        release_cleanup = asyncio.Event()
        slow_cleaned = asyncio.Event()
        content, reply = offer("Янтарь")

        async def local():
            tavily_started.set()
            await release_tavily.wait()
            return [source("ready", content=content), source("slow")]

        async def generate(prompt_content):
            if prompt_content == content:
                ready_returned.set()
                return reply
            assert prompt_content == "slow"
            slow_started.set()
            try:
                await probe_slow.wait()
                slow_pending_before_deadline.set()
                await asyncio.Future()
            except asyncio.CancelledError:
                slow_cancelled.set()
                await release_cleanup.wait()
                slow_cleaned.set()
                raise

        monkeypatch.setattr(loop, "time", lambda: start + elapsed)
        service, _, gemini = make_service(local, [], generate, search_external_deadline_s=30.0)
        task = asyncio.create_task(service.search(REQUEST))
        try:
            await wait_for_signal(tavily_started.wait(), "старт Tavily при t=0")
            assert tavily_started.is_set()
            gemini.generate_json.assert_not_awaited()

            elapsed = 20.0
            release_tavily.set()
            await wait_for_signal(ready_returned.wait(), "готовый ответ Gemini")
            await wait_for_signal(slow_started.wait(), "старт медленного вызова Gemini")
            assert slow_started.is_set()
            assert gemini.generate_json.await_count == 2
            assert not slow_cancelled.is_set()

            elapsed = 29.0
            loop.call_at(start + elapsed, probe_slow.set)
            await wait_for_signal(slow_pending_before_deadline.wait(), "Gemini ещё выполняется при t=29")
            assert not slow_cancelled.is_set()

            # The shared budget has expired. A restarted budget would last until t=50.
            elapsed = 31.0
            await wait_for_signal(slow_cancelled.wait(), "Gemini отменён после общего дедлайна при t=31")
            assert slow_cancelled.is_set()
            assert not task.done()

            release_cleanup.set()
            result = await wait_for_signal(task, "поиск вернул результат после очистки")
            assert task.done()
        finally:
            release_tavily.set()
            release_cleanup.set()
            if not task.done():
                task.cancel()
                await asyncio.gather(task, return_exceptions=True)

        assert slow_cleaned.is_set()
        assert [row.name for row in result.suppliers] == ["Янтарь"]
        assert (result.status, result.warnings) == ("partial", ["deadline_exceeded"])

    asyncio.run(scenario())


@pytest.mark.parametrize("stage", ["tavily", "extraction"])
@pytest.mark.parametrize("failure", ["cancel", "unexpected"])
def test_cancellation_and_unexpected_errors_drain_children(stage, failure):
    async def scenario():
        baseline_tasks = asyncio.all_tasks()
        entered = asyncio.Event()
        trigger_failure = asyncio.Event()
        active = []
        cleaned = []
        expected_children = 2 if stage == "tavily" else 3
        defect = RuntimeError("programming error")

        async def child(label):
            active.append(label)
            if len(active) == expected_children:
                entered.set()
            try:
                if failure == "unexpected" and label == "first":
                    await trigger_failure.wait()
                    raise defect
                await asyncio.Future()
            finally:
                await asyncio.sleep(0)
                cleaned.append(label)

        async def local():
            return await child("first")

        async def delivery():
            return await child("second")

        if stage == "tavily":
            service, _, gemini = make_service(local, delivery, empty_extraction)
        else:
            service, _, gemini = make_service(
                [source(label) for label in ("first", "second", "third", "queued-a", "queued-b")],
                [], child,
            )
        task = asyncio.create_task(service.search(REQUEST))
        try:
            await asyncio.wait_for(entered.wait(), timeout=1)
            if failure == "cancel":
                task.cancel("external cancellation")
                with pytest.raises(asyncio.CancelledError, match="external cancellation"):
                    await task
            else:
                trigger_failure.set()
                with pytest.raises(RuntimeError) as error:
                    await asyncio.wait_for(task, timeout=1)
                assert error.value is defect
            assert active[:expected_children] == ["first", "second", "third"][:expected_children]
            assert set(cleaned) == set(active)
            assert asyncio.all_tasks() == baseline_tasks
            if stage == "tavily":
                gemini.generate_json.assert_not_awaited()
            elif failure == "cancel":
                assert gemini.generate_json.await_count == 3
        finally:
            if not task.done():
                task.cancel()
                await asyncio.gather(task, return_exceptions=True)

    run(scenario())


def test_result_and_warning_order_are_independent_of_completion_order(monkeypatch, request, tmp_path):
    if not run_scenario_here(request, tmp_path):
        return

    async def scenario(reverse):
        agro, agro_reply = offer("Агро")
        amber, amber_reply = offer("Янтарь", email="sales@amber.test")
        documents = [
            source("agro", content=agro), source("invalid"), source("network"),
            source("amber", content=amber),
        ]
        replies = {agro: agro_reply, "invalid": "invalid JSON", amber: amber_reply}
        extraction_order = ["invalid", agro, amber, "network"]
        tavily_gates = {name: asyncio.Event() for name in ("local", "delivery")}
        extraction_gates = {item.content: asyncio.Event() for item in documents}
        all_tavily_started = asyncio.Event()
        first_wave_started = asyncio.Event()
        tavily_completed = asyncio.Queue()
        extraction_completed = asyncio.Queue()
        tavily_starts = []
        extraction_starts = []
        validated = []
        search_module = import_module("app.services.search")
        original_validate = search_module.validate_suppliers_with_rejections

        def track_validation(candidates, document, request, **limits):
            validated.append(document.id)
            return original_validate(candidates, document, request, **limits)

        async def branch(name):
            tavily_starts.append(name)
            if len(tavily_starts) == 2:
                all_tavily_started.set()
            await tavily_gates[name].wait()
            tavily_completed.put_nowait(name)
            if name == "delivery":
                raise TavilyError("network")
            return documents

        async def local():
            return await branch("local")

        async def delivery():
            return await branch("delivery")

        async def generate(content):
            extraction_starts.append(content)
            if len(extraction_starts) == 3:
                first_wave_started.set()
            await extraction_gates[content].wait()
            extraction_completed.put_nowait(content)
            if content == "network":
                raise GeminiError("network")
            return replies[content]

        async def complete(gates, completed, order):
            for key in reversed(order) if reverse else order:
                gates[key].set()
                assert await wait_for_signal(completed.get(), f"завершение запроса {key!r}") == key

        service, _, _ = make_service(local, delivery, generate)
        with monkeypatch.context() as patch:
            patch.setattr(search_module, "validate_suppliers_with_rejections", track_validation)
            task = asyncio.create_task(service.search(REQUEST))
            try:
                await wait_for_signal(all_tavily_started.wait(), "обе ветки Tavily начались")
                await complete(tavily_gates, tavily_completed, tavily_gates)
                await wait_for_signal(first_wave_started.wait(), "первые три извлечения начались")
                await complete(extraction_gates, extraction_completed, extraction_order)
                result = await wait_for_signal(task, "поиск завершился после извлечений")
            finally:
                if not task.done():
                    task.cancel()
                    await asyncio.gather(task, return_exceptions=True)
            assert extraction_starts == [item.content for item in documents]
        assert validated == ["agro", "amber"]
        assert result.status == "partial"
        assert result.warnings == ["tavily_error", "gemini_error", "extraction_error"]
        assert [row.name for row in result.suppliers] == ["Янтарь", "Агро"]
        return result.model_dump(mode="json", exclude={"retrieved_at", "duration_ms"})

    assert asyncio.run(scenario(reverse=False)) == asyncio.run(scenario(reverse=True))


def test_extraction_counts_only_actual_gemini_http_attempts(monkeypatch, caplog):
    caplog.set_level(logging.INFO, logger="app")
    requests = []

    def respond(request):
        requests.append(request)
        return gemini_response(EMPTY_RESPONSE)

    async def scenario():
        async with httpx.AsyncClient(transport=httpx.MockTransport(respond)) as http:
            original = http.build_request

            def build_request(*args, **kwargs):
                part, = kwargs["json"]["contents"][0]["parts"]
                if "invalid-document" in part["text"]:
                    part["text"] += chr(0xD800)
                return original(*args, **kwargs)

            monkeypatch.setattr(http, "build_request", build_request)
            service = service_with_gemini_http(
                http, GeminiRateLimiter(1),
                [source("invalid-document"), source("valid-document"), source("limited-document")],
                concurrency=1,
            )
            return await service.search(REQUEST)

    result = run(scenario())
    assert result.status == "partial"
    assert set(result.warnings) == {"gemini_error", "gemini_limit"}
    assert len(requests) == 1
    providers = [r for r in caplog.records if getattr(r, "event", None) == "provider.finished"]
    assert [(getattr(r, "error_kind", None), r.http_attempted) for r in providers] == [
        ("invalid_request", False), (None, True), ("local_rate_limit", False),
    ]
    stage, = [r for r in caplog.records if getattr(r, "event", None) == "search.stage_finished"
              and r.stage == "extraction"]
    assert stage.http_attempts == len(requests) == 1


@pytest.mark.parametrize("allow_fallback", [True, False], ids=["sent", "denied"])
def test_search_observability_counts_only_sent_gemini_attempts(allow_fallback, monkeypatch, caplog):
    caplog.set_level(logging.INFO, logger="app")
    monkeypatch.setattr(asyncio, "sleep", AsyncMock())
    content, reply = offer("Янтарь")
    requests = []
    limiter = Mock(wraps=GeminiRateLimiter(3 if allow_fallback else 2, clock=lambda: 0.0))

    def handle(request):
        document = gemini_request_content(request)
        requests.append(document)
        if document == content:
            return gemini_response(reply)
        assert document == "retry"
        if requests.count(document) == 1:
            return httpx.Response(503)
        return gemini_response(EMPTY_RESPONSE)

    async def scenario():
        token = request_id.set("gemini-retry-test")
        try:
            async with httpx.AsyncClient(transport=httpx.MockTransport(handle)) as http:
                service = service_with_gemini_http(
                    http, limiter, [source("ready", content=content), source("retry")], concurrency=1,
                )
                return await service.search(REQUEST)
        finally:
            request_id.reset(token)

    result = run(scenario())
    assert [row.name for row in result.suppliers] == ["Янтарь"]
    expected = ("success", []) if allow_fallback else ("partial", ["gemini_limit"])
    assert (result.status, result.warnings) == expected

    assert limiter.try_acquire.call_count == 3
    assert requests == ([content, "retry", "retry"] if allow_fallback else [content, "retry"])
    providers = [record for record in caplog.records if getattr(record, "event", None) == "provider.finished"
                 and record.provider == "gemini"]
    ready, retried = providers
    assert ready.http_attempts == 1
    assert retried.http_attempted
    assert retried.http_attempts == (2 if allow_fallback else 1)
    assert retried.first_http_status == 503
    assert retried.http_status == (200 if allow_fallback else 503)
    assert retried.outcome == ("success" if allow_fallback else "error")
    assert getattr(retried, "error_kind", None) == (None if allow_fallback else "local_rate_limit")
    stage, = [record for record in caplog.records if getattr(record, "event", None) == "search.stage_finished"
              and record.stage == "extraction"]
    assert stage.http_attempts == len(requests)
    assert stage.sources_processed == (2 if allow_fallback else 1)
    assert all(record.request_id == "gemini-retry-test" for record in (*providers, stage))
    primary_models = (GEMINI_PRIMARY_MODEL,)
    expected_models = (*primary_models, GEMINI_FALLBACK_MODEL) if allow_fallback else primary_models
    assert getattr(retried, "http_models", None) == expected_models
    assert getattr(ready, "http_models", None) == primary_models


@pytest.mark.parametrize(("fallback_status", "warning"), [(429, "gemini_limit"), (503, "gemini_error")])
def test_search_preserves_ready_supplier_when_both_gemini_models_fail(fallback_status, warning, monkeypatch):
    sleep = AsyncMock()
    monkeypatch.setattr(asyncio, "sleep", sleep)
    content, reply = offer("Янтарь")
    limiter = Mock(wraps=GeminiRateLimiter(6, clock=lambda: 0.0))
    requests = []

    def handle(request):
        document = gemini_request_content(request)
        requests.append((document, gemini_request_model(request)))
        if document == content:
            return gemini_response(reply)
        if document == "queued":
            return gemini_response(EMPTY_RESPONSE)
        assert document == "unavailable"
        return httpx.Response(503 if len(requests) == 2 else fallback_status)

    async def scenario():
        documents = [source("ready", content=content), source("unavailable"), source("queued")]
        async with httpx.AsyncClient(transport=httpx.MockTransport(handle)) as http:
            service = service_with_gemini_http(http, limiter, documents, concurrency=1)
            return await service.search(REQUEST)

    result = run(scenario())

    assert (result.status, result.warnings) == ("partial", [warning])
    assert [row.name for row in result.suppliers] == ["Янтарь"]
    expected_requests = [
        (content, GEMINI_PRIMARY_MODEL),
        ("unavailable", GEMINI_PRIMARY_MODEL),
        ("unavailable", GEMINI_FALLBACK_MODEL),
    ]
    if fallback_status == 503:
        expected_requests.append(("queued", GEMINI_PRIMARY_MODEL))
    sleep.assert_awaited_once_with(1.0)
    assert limiter.try_acquire.call_count == len(expected_requests)
    assert requests == expected_requests


@pytest.mark.parametrize("outcome", ["deadline", "cancellation", "completion"])
def test_search_keeps_gemini_slot_until_document_finishes(outcome, gemini_retry_wait, monkeypatch):
    async def scenario():
        started, release, finished = gemini_retry_wait
        loop = asyncio.get_running_loop()
        clock = loop.time
        offset = 0.0
        monkeypatch.setattr(loop, "time", lambda: clock() + offset)
        content, reply = offer("Янтарь")
        limiter = Mock(wraps=GeminiRateLimiter(6))
        requests = []
        second_http_started = asyncio.Event()
        release_second_http = asyncio.Event()
        retry_document_finished = asyncio.Event()
        original_extract = Extractor.extract

        async def track_retry_extraction(self, document, request):
            result = await original_extract(self, document, request)
            if document.id == "retry":
                retry_document_finished.set()
            return result

        async def handle(request):
            document = gemini_request_content(request)
            requests.append(document)
            if document == "retry":
                if requests.count(document) == 1:
                    return httpx.Response(503)
                second_http_started.set()
                await release_second_http.wait()
            if document == "queued" and outcome == "completion":
                assert retry_document_finished.is_set(), "The queued document sent HTTP before extraction finished"
            return gemini_response(reply if document == content else EMPTY_RESPONSE)

        monkeypatch.setattr(Extractor, "extract", track_retry_extraction)
        documents = [source("ready", content=content), source("retry"), source("queued")]
        async with httpx.AsyncClient(transport=httpx.MockTransport(handle)) as http:
            service = service_with_gemini_http(
                http, limiter, documents, concurrency=1, search_external_deadline_s=1.5,
            )
            search = asyncio.create_task(service.search(REQUEST))
            try:
                await assert_reached_before_completion(started, search, "Search finished before waiting for retry")
                assert requests == [content, "retry"], "A queued document used the slot during retry delay"
                assert not finished.is_set()
                if outcome == "completion":
                    release.set()
                    await assert_reached_before_completion(
                        second_http_started, search, "Search finished without sending the retry",
                    )
                    assert requests == [content, "retry", "retry"], "A queued document used the slot during retry HTTP"
                    assert not retry_document_finished.is_set()
                    release_second_http.set()
                    result = await search
                    assert (result.status, result.warnings) == ("success", [])
                    assert finished.is_set() and retry_document_finished.is_set()
                    assert requests == [content, "retry", "retry", "queued"]
                    assert limiter.try_acquire.call_count == 4
                    return

                if outcome == "deadline":
                    offset = 2.0
                    result = await search
                    assert [row.name for row in result.suppliers] == ["Янтарь"]
                    assert (result.status, result.warnings) == ("partial", ["deadline_exceeded"])
                else:
                    search.cancel()
                    with pytest.raises(asyncio.CancelledError):
                        await search
                assert finished.is_set(), "Search ended before retry wait was cleaned up"
                assert requests == [content, "retry"]
                assert limiter.try_acquire.call_count == 2
            finally:
                release.set()
                release_second_http.set()
                if not search.done():
                    search.cancel()
                await asyncio.gather(search, return_exceptions=True)

    run(scenario())


@pytest.mark.parametrize("limit_before_wait", [True, False], ids=["429-before-wait", "429-during-wait"])
def test_gemini_429_stops_queued_documents_and_allows_an_active_document_to_retry(
    limit_before_wait, gemini_retry_wait, monkeypatch,
):
    async def scenario():
        started, release, finished = gemini_retry_wait
        release_503 = asyncio.Event()
        release_429 = asyncio.Event()
        initial_requests_sent = asyncio.Event()
        retry_finished = asyncio.get_running_loop().create_future()
        limit_finished = asyncio.Event()
        content, reply = offer("Янтарь")
        limiter = Mock(wraps=GeminiRateLimiter(6))
        requests = []
        original_extract = Extractor.extract

        async def track_extraction(self, document, request):
            try:
                return await original_extract(self, document, request)
            finally:
                if document.id == "limited":
                    limit_finished.set()
                elif document.id == "retry":
                    retry_finished.set_result(None)

        async def handle(request):
            document = gemini_request_content(request)
            requests.append(document)
            if len(requests) == 2:
                initial_requests_sent.set()
            if document == "limited":
                await release_429.wait()
                return httpx.Response(429)
            if document == content:
                if requests.count(document) == 1:
                    await release_503.wait()
                    return httpx.Response(503)
                return gemini_response(reply)
            pytest.fail("A queued document sent an HTTP request after another document received 429")

        monkeypatch.setattr(Extractor, "extract", track_extraction)
        documents = [source("retry", content=content), source("limited"), source("queued")]
        async with httpx.AsyncClient(transport=httpx.MockTransport(handle)) as http:
            service = service_with_gemini_http(http, limiter, documents, concurrency=2)
            search = asyncio.create_task(service.search(REQUEST))
            try:
                await initial_requests_sent.wait()
                first_requests = requests.copy()
                assert sorted(first_requests) == sorted([content, "limited"])
                if limit_before_wait:
                    release_429.set()
                    await limit_finished.wait()
                    assert not started.is_set()

                release_503.set()
                await assert_reached_before_completion(
                    started, retry_finished, "The document finished after HTTP 503 without waiting for a retry",
                )
                if not limit_before_wait:
                    assert not limit_finished.is_set()
                    release_429.set()
                    await limit_finished.wait()

                assert not retry_finished.done()
                assert not finished.is_set()
                assert requests == first_requests
                release.set()
                result = await search
            finally:
                release_503.set()
                release_429.set()
                release.set()
                if not search.done():
                    search.cancel()
                await asyncio.gather(search, return_exceptions=True)

        assert requests == [*first_requests, content]
        assert limiter.try_acquire.call_count == 3
        assert retry_finished.done() and finished.is_set()
        assert [row.name for row in result.suppliers] == ["Янтарь"]
        assert (result.status, result.warnings) == ("partial", ["gemini_limit"])

    run(scenario())
