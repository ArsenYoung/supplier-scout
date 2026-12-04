import asyncio
import json
import time
import traceback

import httpx
import pytest
from pydantic import SecretStr

from app.clients.gemini import GeminiClient, GeminiError

API_KEY = "gemini-test-key"
PROMPT = "Извлеки кандидатов"
SCHEMA = {"type": "object", "properties": {"suppliers": {"type": "array"}}}
URL = "https://generativelanguage.googleapis.com/v1beta/models/gemini-3.5-flash-lite:generateContent"


async def generate(handler, *, timeout_s=15.0, prompt=PROMPT):
    async with httpx.AsyncClient(
        transport=httpx.MockTransport(handler), follow_redirects=True
    ) as http:
        client = GeminiClient(http, api_key=SecretStr(API_KEY), timeout_s=timeout_s)
        return await client.generate_json(prompt=prompt, response_schema=SCHEMA)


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
    (429, "rate_limit"), (503, "http"),
])
def test_gemini_classifies_http_failure_without_retry_redirect_or_leak(status, kind, caplog):
    requests = []
    private_body = f"private response {API_KEY}"

    def handle(request):
        requests.append(request)
        return httpx.Response(
            status, text=private_body, headers={"location": "https://example.com/redirect"}
        )

    with pytest.raises(GeminiError) as error:
        asyncio.run(generate(handle))

    assert len(requests) == 1
    assert error.value.kind == kind
    assert error.value.status_code == status
    diagnostics = "".join(traceback.format_exception(error.value)) + caplog.text
    assert private_body not in diagnostics
    assert API_KEY not in diagnostics
    assert PROMPT not in diagnostics


@pytest.mark.parametrize(("error_type", "kind"), [
    (httpx.ConnectError, "network"), (httpx.ReadTimeout, "timeout"),
])
def test_gemini_classifies_transport_failure_without_retry_or_leak(error_type, kind):
    requests = []

    def handle(request):
        requests.append(request)
        raise error_type(API_KEY, request=request)

    with pytest.raises(GeminiError) as error:
        asyncio.run(generate(handle))

    assert len(requests) == 1
    assert error.value.kind == kind
    assert API_KEY not in "".join(traceback.format_exception(error.value))


def test_gemini_rejects_invalid_unicode_before_transport_without_leaking_input(caplog):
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


@pytest.mark.parametrize("body", [
    b"{", b"\xff", b"null", b'{"candidates":[]}',
    b'{"candidates":[{"finishReason":"STOP","content":{"parts":[{"text":42}]}}]}',
    b'{"candidates":[{"finishReason":"STOP","content":{"parts":[{"text":"  "}]}}]}',
    b'{"candidates":[{"finishReason":"STOP","content":{"parts":[{"text":"{}","thought":true}]}}]}',
    b'{"extra":' + b"[" * 3000 + b"0" + b"]" * 3000 + b"}",
], ids=["syntax", "encoding", "null", "no-candidates", "nonstring-part", "blank", "thought-only", "deep-json"])
def test_gemini_reports_malformed_envelope_as_invalid_response(body):
    with pytest.raises(GeminiError) as error:
        asyncio.run(generate(lambda _: httpx.Response(200, content=body)))

    assert error.value.kind == "invalid_response"


@pytest.mark.parametrize(("reason", "kind"), [
    ("MAX_TOKENS", "incomplete_generation"),
    ("SAFETY", "incomplete_generation"),
    ("OTHER", "incomplete_generation"),
    (None, "invalid_response"),
])
def test_gemini_requires_completion_even_if_text_is_valid_json(reason, kind):
    candidate = {"content": {"parts": [{"text": '{"suppliers":[]}'}]}}
    if reason is not None:
        candidate["finishReason"] = reason

    with pytest.raises(GeminiError) as error:
        asyncio.run(generate(lambda _: httpx.Response(200, json={"candidates": [candidate]})))

    assert error.value.kind == kind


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


def test_gemini_propagates_external_cancellation():
    async def handle(_request):
        asyncio.current_task().cancel()
        await asyncio.sleep(0)

    with pytest.raises(asyncio.CancelledError):
        asyncio.run(generate(handle))
