import asyncio
import logging
import re
import time
from datetime import UTC
from email.utils import parsedate_to_datetime
from typing import Any

import httpx
from pydantic import SecretStr

from app.clients.gemini_rate_limiter import GeminiRateLimiter
from app.observability import observe_provider

logger = logging.getLogger(__name__)

_MODELS_URL = "https://generativelanguage.googleapis.com/v1beta/models"
_PRIMARY_MODEL = "gemini-3.5-flash-lite"
_FALLBACK_MODEL = "gemini-3.1-flash-lite"
_GENERATE_URL = f"{_MODELS_URL}/{_PRIMARY_MODEL}:generateContent"
_FALLBACK_GENERATE_URL = f"{_MODELS_URL}/{_FALLBACK_MODEL}:generateContent"
_HTTP_ERROR_KINDS = {401: "access", 403: "access", 429: "rate_limit"}
_DEFAULT_RETRY_DELAY_S = 1.0
_MAX_RETRY_DELAY_S = 2.0
# HTTP-date accepts IMF-fixdate and the legacy RFC 850 and asctime formats.
_HTTP_DATE = re.compile(
    r"(?:Mon|Tue|Wed|Thu|Fri|Sat|Sun), \d{2} [A-Z][a-z]{2} \d{4} \d{2}:\d{2}:\d{2} GMT"
    r"|(?:Monday|Tuesday|Wednesday|Thursday|Friday|Saturday|Sunday),"
    r" \d{2}-[A-Z][a-z]{2}-\d{2} \d{2}:\d{2}:\d{2} GMT"
    r"|(?:Mon|Tue|Wed|Thu|Fri|Sat|Sun) [A-Z][a-z]{2} (?: \d|\d{2}) \d{2}:\d{2}:\d{2} \d{4}",
    re.ASCII,
)


def _retry_delay_s(retry_after: str | None) -> float:
    if retry_after is None:
        return _DEFAULT_RETRY_DELAY_S

    value = retry_after.strip()
    if value.isascii() and value.isdecimal():
        delay = float(value)
    elif _HTTP_DATE.fullmatch(value):
        try:
            retry_at = parsedate_to_datetime(value)
            if retry_at.tzinfo is None:
                retry_at = retry_at.replace(tzinfo=UTC)
            delay = retry_at.timestamp() - time.time()
        except (ValueError, OverflowError, OSError):
            return _DEFAULT_RETRY_DELAY_S
    else:
        return _DEFAULT_RETRY_DELAY_S
    return max(_DEFAULT_RETRY_DELAY_S, delay)


class GeminiError(Exception):
    def __init__(self, kind: str, *, status_code: int | None = None) -> None:
        self.kind = kind
        self.status_code = status_code
        super().__init__(kind)


class GeminiClient:
    def __init__(
        self,
        http: httpx.AsyncClient,
        *,
        api_key: SecretStr,
        timeout_s: float = 15.0,
        max_output_tokens: int = 1800,
        rate_limiter: GeminiRateLimiter | None = None,
    ) -> None:
        self._http = http
        self._api_key = api_key
        self._timeout_s = timeout_s
        self._max_output_tokens = max_output_tokens
        self._rate_limiter = rate_limiter

    async def generate_json(self, *, prompt: str, response_schema: dict[str, Any]) -> str:
        with observe_provider(logger, "gemini", GeminiError) as call:
            loop = asyncio.get_running_loop()
            deadline = loop.time() + self._timeout_s
            try:
                async with asyncio.timeout_at(deadline):
                    payload = {
                        "contents": [{"parts": [{"text": prompt}]}],
                        "generationConfig": {
                            "responseMimeType": "application/json",
                            "responseJsonSchema": response_schema,
                            "maxOutputTokens": self._max_output_tokens,
                        },
                    }
                    endpoints = (
                        (_PRIMARY_MODEL, _GENERATE_URL),
                        (_FALLBACK_MODEL, _FALLBACK_GENERATE_URL),
                    )
                    for attempt, (model, url) in enumerate(endpoints):
                        request = self._http.build_request(
                            "POST",
                            url,
                            headers={"x-goog-api-key": self._api_key.get_secret_value()},
                            json=payload,
                            timeout=self._timeout_s,
                        )
                        if loop.time() >= deadline:
                            raise TimeoutError
                        if self._rate_limiter is not None and not self._rate_limiter.try_acquire():
                            raise GeminiError("local_rate_limit")
                        call.start_http_attempt(model=model)
                        response = await self._http.send(request, follow_redirects=False)
                        status = response.status_code
                        call.http_status = status
                        # Preserve a received quota signal for Search Service at the deadline.
                        if status == 429:
                            raise GeminiError(_HTTP_ERROR_KINDS[status], status_code=status)
                        if loop.time() >= deadline:
                            raise TimeoutError
                        if attempt != 0 or status != 503:
                            break

                        call.first_http_status = status
                        delay = _retry_delay_s(response.headers.get("Retry-After"))
                        if delay > _MAX_RETRY_DELAY_S or delay >= deadline - loop.time():
                            break
                        await asyncio.sleep(delay)

                    try:
                        text = self._parse_response(response)
                    except GeminiError:
                        if loop.time() >= deadline:
                            raise TimeoutError from None
                        raise
                    if loop.time() >= deadline:
                        raise TimeoutError
                    return text
            except (TimeoutError, httpx.TimeoutException):
                kind = "timeout"
            except httpx.RequestError:
                kind = "network"
            except UnicodeEncodeError:
                kind = "invalid_request"

            raise GeminiError(kind)

    @staticmethod
    def _parse_response(response: httpx.Response) -> str:
        if not response.is_success:
            status = response.status_code
            raise GeminiError(_HTTP_ERROR_KINDS.get(status, "http"), status_code=status)

        try:
            payload = response.json()
        except (ValueError, RecursionError):
            payload = None
        if not isinstance(payload, dict):
            raise GeminiError("invalid_response")

        feedback = payload.get("promptFeedback")
        if isinstance(feedback, dict) and feedback.get("blockReason"):
            raise GeminiError("incomplete_generation")

        candidates = payload.get("candidates")
        if not isinstance(candidates, list) or not candidates or not isinstance(candidates[0], dict):
            raise GeminiError("invalid_response")
        candidate = candidates[0]
        finish = candidate.get("finishReason")
        if not isinstance(finish, str) or not finish.strip():
            raise GeminiError("invalid_response")
        if finish != "STOP":
            raise GeminiError("incomplete_generation")

        content = candidate.get("content")
        parts = content.get("parts") if isinstance(content, dict) else None
        if not isinstance(parts, list):
            raise GeminiError("invalid_response")

        answer = []
        for part in parts:
            if not isinstance(part, dict) or not isinstance(part.get("thought", False), bool):
                raise GeminiError("invalid_response")
            if part.get("thought"):
                continue
            text = part.get("text")
            if not isinstance(text, str):
                raise GeminiError("invalid_response")
            answer.append(text)

        result = "".join(answer)
        if not result.strip():
            raise GeminiError("invalid_response")
        return result
