import asyncio
import json
import logging
import time
import traceback
from email.utils import formatdate
from unittest.mock import AsyncMock, Mock

import httpx
import pytest
from pydantic import SecretStr

from app.clients.gemini import GeminiClient, GeminiError
from app.clients.gemini_rate_limiter import GeminiRateLimiter

API_KEY = "gemini-test-key"
PROMPT = "Извлеки кандидатов"
SCHEMA = {"type": "object", "properties": {"suppliers": {"type": "array"}}}
URL = "https://generativelanguage.googleapis.com/v1beta/models/gemini-3.5-flash-lite:generateContent"
FALLBACK_URL = "https://generativelanguage.googleapis.com/v1beta/models/gemini-3.1-flash-lite:generateContent"


async def generate(handler, *, timeout_s=15.0, prompt=PROMPT, rate_limiter=None):
    async with httpx.AsyncClient(
        transport=httpx.MockTransport(handler), follow_redirects=True
    ) as http:
        client = GeminiClient(
            http, api_key=SecretStr(API_KEY), timeout_s=timeout_s, rate_limiter=rate_limiter,
        )
        return await client.generate_json(prompt=prompt, response_schema=SCHEMA)


@pytest.fixture
def retry_sleep(monkeypatch):
    sleep = AsyncMock()
    monkeypatch.setattr(asyncio, "sleep", sleep)
    return sleep


def successful_response():
    return httpx.Response(200, json={"candidates": [{
        "finishReason": "STOP",
        "content": {"parts": [{"text": '{"suppliers":[]}'}]},
    }]})


def assert_gemini_log(caplog, outcome, *, attempted=True, http_status=None, error_kind=None):
    records = [record for record in caplog.records
               if getattr(record, "event", None) == "provider.finished"]
    assert len(records) == 1, "Expected one Gemini completion event"
    record = records[0]
    assert (record.provider, record.outcome, record.http_attempted) == ("gemini", outcome, attempted)
    assert getattr(record, "http_status", None) == http_status
    assert getattr(record, "error_kind", None) == error_kind
    assert record.duration_ms >= 0


def test_gemini_sends_one_structured_request_and_combines_answer_parts():
    requests = []

    def handle(request):
        requests.append(request)
        return httpx.Response(200, json={"candidates": [{
            "finishReason": "STOP",
            "content": {"parts": [
                {"text": "служебный текст", "thought": True},
                {"text": '{"suppliers":'},
                {"text": "[]}"},
            ]},
        }]})

    assert asyncio.run(generate(handle)) == '{"suppliers":[]}'
    assert len(requests) == 1
    request = requests[0]
    assert request.method == "POST"
    assert str(request.url) == URL
    assert request.headers["x-goog-api-key"] == API_KEY
    assert "authorization" not in request.headers
    body = json.loads(request.content)
    assert body["contents"][0]["parts"][0]["text"] == PROMPT
    assert body["generationConfig"] == {
        "responseMimeType": "application/json",
        "responseJsonSchema": SCHEMA,
        "maxOutputTokens": 1800,
    }
    assert not body.get("tools")


@pytest.mark.parametrize(("status", "kind"), [
    (302, "http"), (400, "http"), (401, "access"), (403, "access"),
    (429, "rate_limit"), (502, "http"),
])
def test_gemini_classifies_http_failure_without_retry_redirect_or_leak(status, kind, caplog, retry_sleep):
    caplog.set_level(logging.INFO, logger="app")
    requests = []
    private_body = f"private response {API_KEY}"

    def handle(request):
        requests.append(request)
        return httpx.Response(
            status, text=private_body,
            headers={"location": "https://example.com/redirect", "Retry-After": "1"},
        )

    with pytest.raises(GeminiError) as error:
        asyncio.run(generate(handle))

    assert [str(request.url) for request in requests] == [URL]
    retry_sleep.assert_not_awaited()
    assert error.value.kind == kind
    assert error.value.status_code == status
    diagnostics = "".join(traceback.format_exception(error.value)) + caplog.text
    assert private_body not in diagnostics
    assert API_KEY not in diagnostics
    assert PROMPT not in diagnostics
    assert_gemini_log(caplog, "error", http_status=status, error_kind=kind)


@pytest.mark.parametrize(("error_type", "kind"), [
    (httpx.ConnectError, "network"), (httpx.ReadTimeout, "timeout"),
])
def test_gemini_classifies_transport_failure_without_retry_or_leak(error_type, kind, retry_sleep):
    requests = []

    def handle(request):
        requests.append(request)
        raise error_type(API_KEY, request=request)

    with pytest.raises(GeminiError) as error:
        asyncio.run(generate(handle))

    assert len(requests) == 1
    retry_sleep.assert_not_awaited()
    assert error.value.kind == kind
    assert API_KEY not in "".join(traceback.format_exception(error.value))


@pytest.mark.parametrize(("retry_after", "expected_delay"), [
    (None, 1.0), ("invalid", 1.0), ("0", 1.0), ("2", 2.0), ("http-date", 2.0),
    ("Fri, 15 Jan 2027 08:00:10 GMT garbage", 1.0),
])
def test_gemini_falls_back_after_503_with_retry_delay_and_separate_permission(
    retry_after, expected_delay, retry_sleep, monkeypatch,
):
    now = 1800000000
    monkeypatch.setattr(time, "time", lambda: now)
    if retry_after == "http-date":
        retry_after = formatdate(now + 2, usegmt=True)
    headers = {} if retry_after is None else {"Retry-After": retry_after}
    limiter = Mock(wraps=GeminiRateLimiter(2, clock=lambda: 0.0))
    requests = []

    def handle(request):
        requests.append(request)
        assert limiter.try_acquire.call_count == len(requests)
        if len(requests) == 1:
            retry_sleep.assert_not_awaited()
            return httpx.Response(503, headers=headers)
        retry_sleep.assert_awaited_once_with(expected_delay)
        return successful_response()

    assert asyncio.run(generate(handle, rate_limiter=limiter)) == '{"suppliers":[]}'
    first, second = requests
    assert (second.method, second.content) == (first.method, first.content)
    assert second.extensions["timeout"] == first.extensions["timeout"]
    assert limiter.try_acquire.call_count == 2
    assert [str(request.url) for request in requests] == [URL, FALLBACK_URL]


@pytest.mark.parametrize(("second_status", "kind"), [(503, "http"), (429, "rate_limit")])
def test_gemini_never_sends_a_third_attempt(second_status, kind, retry_sleep, caplog):
    caplog.set_level(logging.INFO, logger="app")
    statuses = []
    private_body = f"private response {API_KEY}"

    def handle(_request):
        assert len(statuses) < 2, "Gemini sent a third HTTP attempt"
        status = 503 if not statuses else second_status
        statuses.append(status)
        return httpx.Response(status, text=private_body)

    with pytest.raises(GeminiError) as error:
        asyncio.run(generate(handle))

    assert statuses == [503, second_status]
    retry_sleep.assert_awaited_once_with(1.0)
    assert (error.value.kind, error.value.status_code) == (kind, second_status)
    diagnostics = "".join(traceback.format_exception(error.value)) + caplog.text
    assert all(value not in diagnostics for value in (private_body, API_KEY, PROMPT))
    assert_gemini_log(caplog, "error", http_status=second_status, error_kind=kind)


@pytest.mark.parametrize("limit_on_attempt", [1, 2])
def test_gemini_preserves_received_429_at_deadline(limit_on_attempt, retry_sleep, monkeypatch):
    async def scenario():
        elapsed = 0.0
        monkeypatch.setattr(asyncio.get_running_loop(), "time", lambda: elapsed)
        requests = []

        def handle(request):
            nonlocal elapsed
            assert elapsed < 2.0
            requests.append(request)
            if len(requests) < limit_on_attempt:
                return httpx.Response(503)
            elapsed = 2.0
            return httpx.Response(429)

        with pytest.raises(GeminiError) as error:
            await generate(handle, timeout_s=2.0)

        assert (error.value.kind, error.value.status_code) == ("rate_limit", 429)
        assert len(requests) == limit_on_attempt
        if limit_on_attempt == 1:
            retry_sleep.assert_not_awaited()
        else:
            retry_sleep.assert_awaited_once_with(1.0)

    asyncio.run(scenario())


@pytest.mark.parametrize(("retry_after", "timeout_s"), [("3", 15.0), (None, 0.5)])
def test_gemini_skips_retry_when_delay_cannot_fit(retry_after, timeout_s, retry_sleep):
    limiter = Mock(wraps=GeminiRateLimiter(2))
    requests = []
    headers = {} if retry_after is None else {"Retry-After": retry_after}

    def handle(request):
        requests.append(request)
        return httpx.Response(503, headers=headers)

    with pytest.raises(GeminiError) as error:
        asyncio.run(generate(handle, timeout_s=timeout_s, rate_limiter=limiter))

    assert (error.value.kind, error.value.status_code) == ("http", 503)
    assert len(requests) == 1
    limiter.try_acquire.assert_called_once_with()
    retry_sleep.assert_not_awaited()


@pytest.mark.parametrize("expires_while_waiting", [True, False], ids=["wait", "second-response"])
def test_gemini_retry_uses_original_client_deadline(expires_while_waiting, retry_sleep, monkeypatch):
    async def scenario():
        elapsed = 0.0
        loop = asyncio.get_running_loop()
        clock = loop.time
        monkeypatch.setattr(loop, "time", lambda: clock() + elapsed)
        limiter = Mock(wraps=GeminiRateLimiter(2, clock=lambda: elapsed))
        requests = []
        blocked = asyncio.Event()
        release = asyncio.Event()
        cancelled = asyncio.Event()
        cleaned_up = asyncio.Event()

        async def hold_open():
            blocked.set()
            try:
                await release.wait()
            except asyncio.CancelledError:
                cancelled.set()
                raise
            finally:
                cleaned_up.set()

        async def wait(delay):
            nonlocal elapsed
            if expires_while_waiting:
                await hold_open()
            else:
                elapsed += delay

        async def handle(request):
            nonlocal elapsed
            requests.append(request)
            if len(requests) == 1:
                elapsed = 0.5
                return httpx.Response(503)
            await hold_open()
            return successful_response()

        retry_sleep.side_effect = wait
        generation = asyncio.create_task(generate(handle, timeout_s=2.0, rate_limiter=limiter))
        entered = asyncio.create_task(blocked.wait())
        try:
            done, _ = await asyncio.wait((entered, generation), timeout=0.5, return_when=asyncio.FIRST_COMPLETED)
            assert entered in done and not generation.done(), "The retry did not reach the blocked operation"
            retry_sleep.assert_awaited_once_with(1.0)
            expected_requests = 1 if expires_while_waiting else 2
            assert len(requests) == limiter.try_acquire.call_count == expected_requests
            assert not cleaned_up.is_set()

            # Advance past the original deadline while the operation is still blocked.
            elapsed = 2.05
            done, _ = await asyncio.wait((generation,), timeout=0.2)
            assert generation in done, "The original client deadline did not cancel the blocked operation"
            with pytest.raises(GeminiError) as error:
                await generation

            assert (error.value.kind, error.value.status_code) == ("timeout", None)
            assert not release.is_set()
            assert cancelled.is_set() and cleaned_up.is_set()
            assert len(requests) == limiter.try_acquire.call_count == expected_requests
        finally:
            for task in (entered, generation):
                if not task.done():
                    task.cancel()
            release.set()
            await asyncio.gather(entered, generation, return_exceptions=True)

    asyncio.run(scenario())


def test_gemini_rejects_invalid_unicode_before_transport_without_leaking_input(caplog):
    caplog.set_level(logging.INFO, logger="app")
    source_text = "Конфиденциальный текст источника"
    prompt = f"{PROMPT}\n{source_text}\ud800"
    requests = []

    def handle(request):
        requests.append(request)
        return httpx.Response(500)

    with pytest.raises(GeminiError) as error:
        asyncio.run(generate(handle, prompt=prompt))

    assert error.value.kind == "invalid_request"
    assert error.value.status_code is None
    assert requests == []
    assert error.value.__cause__ is None
    assert error.value.__context__ is None
    diagnostics = "".join(traceback.format_exception(error.value)) + caplog.text
    for private in (source_text, PROMPT, API_KEY, "UnicodeEncodeError"):
        assert private not in diagnostics

    assert_gemini_log(caplog, "error", attempted=False, error_kind="invalid_request")


@pytest.mark.parametrize("body", [
    b"{", b"\xff", b"null", b'{"candidates":[]}',
    b'{"candidates":[{"finishReason":"STOP","content":{"parts":[{"text":42}]}}]}',
    b'{"candidates":[{"finishReason":"STOP","content":{"parts":[{"text":"  "}]}}]}',
    b'{"candidates":[{"finishReason":"STOP","content":{"parts":[{"text":"{}","thought":true}]}}]}',
    b'{"extra":' + b"[" * 3000 + b"0" + b"]" * 3000 + b"}",
], ids=["syntax", "encoding", "null", "no-candidates", "nonstring-part", "blank", "thought-only", "deep-json"])
def test_gemini_reports_malformed_envelope_as_invalid_response(body, retry_sleep):
    handle = Mock(side_effect=lambda _: httpx.Response(200, content=body))
    with pytest.raises(GeminiError) as error:
        asyncio.run(generate(handle))

    assert error.value.kind == "invalid_response"
    handle.assert_called_once()
    retry_sleep.assert_not_awaited()


@pytest.mark.parametrize(("reason", "kind"), [
    ("MAX_TOKENS", "incomplete_generation"),
    ("SAFETY", "incomplete_generation"),
    ("OTHER", "incomplete_generation"),
    (None, "invalid_response"),
])
def test_gemini_requires_completion_even_if_text_is_valid_json(reason, kind, retry_sleep):
    candidate = {"content": {"parts": [{"text": '{"suppliers":[]}'}]}}
    if reason is not None:
        candidate["finishReason"] = reason
    handle = Mock(side_effect=lambda _: httpx.Response(200, json={"candidates": [candidate]}))

    with pytest.raises(GeminiError) as error:
        asyncio.run(generate(handle))

    assert error.value.kind == kind
    handle.assert_called_once()
    retry_sleep.assert_not_awaited()


def test_gemini_reports_blocked_prompt_as_incomplete_generation():
    with pytest.raises(GeminiError) as error:
        asyncio.run(generate(lambda _: httpx.Response(200, json={
            "promptFeedback": {"blockReason": "SAFETY"}, "candidates": [],
        })))

    assert error.value.kind == "incomplete_generation"


def test_gemini_enforces_full_attempt_timeout_and_cleans_up_transport():
    cleaned_up = False

    async def handle(_request):
        nonlocal cleaned_up
        try:
            await asyncio.sleep(1)
        finally:
            cleaned_up = True

    with pytest.raises(GeminiError) as error:
        asyncio.run(generate(handle, timeout_s=0.02))

    assert error.value.kind == "timeout"
    assert cleaned_up


def test_gemini_counts_envelope_parsing_toward_attempt_timeout():
    class SlowJsonResponse(httpx.Response):
        def json(self):
            time.sleep(0.03)
            return super().json()

    def handle(_request):
        return SlowJsonResponse(200, json={"candidates": [{
            "finishReason": "STOP", "content": {"parts": [{"text": '{"suppliers":[]}'}]},
        }]})

    with pytest.raises(GeminiError) as error:
        asyncio.run(generate(handle, timeout_s=0.01))

    assert error.value.kind == "timeout"


def test_gemini_propagates_external_cancellation(caplog):
    caplog.set_level(logging.INFO, logger="app")
    async def handle(_request):
        asyncio.current_task().cancel()
        await asyncio.sleep(0)

    with pytest.raises(asyncio.CancelledError):
        asyncio.run(generate(handle))
    assert_gemini_log(caplog, "cancelled")


def assert_local_limit(error):
    assert (error.kind, error.status_code) == ("local_rate_limit", None)


def test_successful_gemini_request_acquires_permission_before_http():
    limiter = Mock(spec=GeminiRateLimiter)
    limiter.try_acquire.return_value = True

    def handle(_request):
        limiter.try_acquire.assert_called_once_with()
        return httpx.Response(200, json={"candidates": [{
            "finishReason": "STOP",
            "content": {"parts": [{"text": '{"suppliers":[]}'}]},
        }]})

    async def scenario():
        async with httpx.AsyncClient(transport=httpx.MockTransport(handle)) as http:
            client = GeminiClient(http, api_key=SecretStr(API_KEY), rate_limiter=limiter)
            return await client.generate_json(prompt=PROMPT, response_schema=SCHEMA)

    assert asyncio.run(scenario()) == '{"suppliers":[]}'
    limiter.try_acquire.assert_called_once_with()


def test_local_gemini_limit_does_not_reach_http(caplog):
    caplog.set_level(logging.INFO, logger="app")
    requests = []
    limiter = Mock(spec=GeminiRateLimiter)
    limiter.try_acquire.return_value = False

    def handle(request):
        requests.append(request)
        return httpx.Response(429)

    async def scenario():
        async with httpx.AsyncClient(transport=httpx.MockTransport(handle)) as http:
            client = GeminiClient(http, api_key=SecretStr(API_KEY), rate_limiter=limiter)
            with pytest.raises(GeminiError) as error:
                await client.generate_json(prompt=PROMPT, response_schema=SCHEMA)
        assert requests == []
        limiter.try_acquire.assert_called_once_with()
        assert_local_limit(error.value)

    asyncio.run(scenario())
    assert_gemini_log(caplog, "error", attempted=False, error_kind="local_rate_limit")


def test_invalid_request_is_prepared_before_gemini_permission():
    limiter = Mock(spec=GeminiRateLimiter)
    limiter.try_acquire.return_value = False

    def handle(_request):
        pytest.fail("Invalid request reached HTTP")

    async def scenario():
        async with httpx.AsyncClient(transport=httpx.MockTransport(handle)) as http:
            client = GeminiClient(http, api_key=SecretStr(API_KEY), rate_limiter=limiter)
            with pytest.raises(GeminiError) as error:
                await client.generate_json(prompt=PROMPT + "\ud800", response_schema=SCHEMA)
        assert error.value.kind == "invalid_request"
        limiter.try_acquire.assert_not_called()

    asyncio.run(scenario())


@pytest.mark.parametrize(("status", "kind"), [(429, "rate_limit"), (502, "http"), (None, "timeout")])
def test_failed_http_attempt_spends_gemini_permission(status, kind, retry_sleep):
    limiter = GeminiRateLimiter(1, clock=lambda: 0.0)
    requests = []

    def handle(request):
        requests.append(request)
        if status is None:
            raise httpx.ReadTimeout("test timeout", request=request)
        return httpx.Response(status)

    async def scenario():
        async with httpx.AsyncClient(transport=httpx.MockTransport(handle)) as http:
            client = GeminiClient(http, api_key=SecretStr(API_KEY), rate_limiter=limiter)
            with pytest.raises(GeminiError) as first:
                await client.generate_json(prompt=PROMPT, response_schema=SCHEMA)
            assert (first.value.kind, first.value.status_code) == (kind, status)

            with pytest.raises(GeminiError) as second:
                await client.generate_json(prompt=PROMPT, response_schema=SCHEMA)
        assert len(requests) == 1
        assert_local_limit(second.value)

    asyncio.run(scenario())


def test_cancelled_http_attempt_spends_gemini_permission():
    limiter = GeminiRateLimiter(1, clock=lambda: 0.0)
    requests = []

    async def handle(request):
        requests.append(request)
        if len(requests) == 1:
            asyncio.current_task().cancel()
            await asyncio.sleep(0)
        return httpx.Response(503)

    async def scenario():
        async with httpx.AsyncClient(transport=httpx.MockTransport(handle)) as http:
            client = GeminiClient(http, api_key=SecretStr(API_KEY), rate_limiter=limiter)
            with pytest.raises(asyncio.CancelledError):
                await asyncio.create_task(client.generate_json(prompt=PROMPT, response_schema=SCHEMA))
            with pytest.raises(GeminiError) as error:
                await client.generate_json(prompt=PROMPT, response_schema=SCHEMA)
        assert len(requests) == 1
        assert_local_limit(error.value)

    asyncio.run(scenario())
