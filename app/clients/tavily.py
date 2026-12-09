import asyncio
import logging
from uuid import uuid4

import httpx
from pydantic import SecretStr, ValidationError

from app.models import SourceDocument
from app.observability import observe_provider

logger = logging.getLogger(__name__)

_SEARCH_URL = "https://api.tavily.com/search"
_HTTP_ERROR_KINDS = {
    401: "access",
    403: "access",
    429: "rate_limit",
    432: "quota",
    433: "quota",
}


class TavilyError(Exception):
    def __init__(self, kind: str, *, status_code: int | None = None) -> None:
        self.kind = kind
        self.status_code = status_code
        super().__init__(f"Tavily search failed ({kind})")


class TavilyClient:
    def __init__(
        self,
        http: httpx.AsyncClient,
        *,
        api_key: SecretStr,
        timeout_s: float,
        max_results: int,
    ) -> None:
        self._http = http
        self._api_key = api_key
        self._timeout_s = timeout_s
        self._max_results = max_results

    async def search(self, query: str) -> list[SourceDocument]:
        with observe_provider(logger, "tavily", TavilyError) as call:
            loop = asyncio.get_running_loop()
            deadline = loop.time() + self._timeout_s
            try:
                async with asyncio.timeout_at(deadline):
                    request = self._http.build_request(
                        "POST",
                        _SEARCH_URL,
                        headers={
                            "Authorization": f"Bearer {self._api_key.get_secret_value()}"
                        },
                        json={
                            "query": query,
                            "search_depth": "basic",
                            "include_raw_content": True,
                            "auto_parameters": False,
                            "max_results": self._max_results,
                        },
                        timeout=self._timeout_s,
                    )
                    call.start_http_attempt()
                    response = await self._http.send(request, follow_redirects=False)
                    call.http_status = response.status_code
                    documents = self._parse_response(response)
                    if loop.time() >= deadline:
                        raise TimeoutError
                    return documents
            except (TimeoutError, httpx.TimeoutException):
                kind = "timeout"
            except httpx.RequestError:
                kind = "network"

            raise TavilyError(kind)

    @staticmethod
    def _parse_response(response: httpx.Response) -> list[SourceDocument]:
        if not response.is_success:
            status_code = response.status_code
            raise TavilyError(
                _HTTP_ERROR_KINDS.get(status_code, "http"), status_code=status_code
            )

        try:
            payload = response.json()
        except (ValueError, RecursionError):
            payload = None

        results = payload.get("results") if isinstance(payload, dict) else None
        if not isinstance(results, list):
            raise TavilyError("invalid_response")

        documents = []
        for result in results:
            if not isinstance(result, dict):
                continue
            content = result.get("raw_content")
            if not isinstance(content, str) or not content.strip():
                content = result.get("content")
            try:
                document = SourceDocument.model_validate(
                    {
                        "id": str(uuid4()),
                        "url": result.get("url"),
                        "title": result.get("title"),
                        "content": content,
                    }
                )
            except ValidationError:
                continue
            documents.append(document)

        if results and not documents:
            raise TavilyError("invalid_response")
        return documents
