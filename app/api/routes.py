import asyncio
import logging
from pathlib import Path
from time import perf_counter
from uuid import uuid4

from fastapi import APIRouter, HTTPException, Request, Response
from fastapi.responses import HTMLResponse
from fastapi.templating import Jinja2Templates

from app.models import SearchRequest, SearchResult, SearchWarning
from app.observability import duration_ms, log_event, request_id
from app.services.search import SearchService

router = APIRouter()
templates = Jinja2Templates(directory=Path(__file__).resolve().parents[1] / "templates")
logger = logging.getLogger(__name__)


@router.get("/", response_class=HTMLResponse)
async def index(request: Request) -> Response:
    return templates.TemplateResponse(request=request, name="index.html")


@router.get("/health")
async def health() -> dict[str, str]:
    return {"status": "ok"}


async def wait_for_disconnect(request: Request) -> None:
    while (await request.receive())["type"] != "http.disconnect":
        pass


async def search_until_disconnect(
    request: Request, service: SearchService, query: SearchRequest,
) -> SearchResult | None:
    async with asyncio.TaskGroup() as tasks:
        search = tasks.create_task(service.search(query))
        connection = tasks.create_task(wait_for_disconnect(request))
        done, pending = await asyncio.wait({search, connection}, return_when=asyncio.FIRST_COMPLETED)
        for task in pending:
            task.cancel()
    return search.result() if search in done else None


@router.post(
    "/api/search",
    name="search",
    response_model=SearchResult,
    responses={503: {"model": SearchResult}, 504: {"model": SearchResult}},
)
async def search_api(query: SearchRequest, request: Request, response: Response) -> SearchResult | Response:
    token = request_id.set(uuid4().hex)
    started = perf_counter()
    status = "unexpected_error"
    http_status = None
    summary = {}
    try:
        log_event(logger, "search.started")
        service = request.app.state.search_service
        if service is None:
            status, http_status = "unavailable", 503
            raise HTTPException(status_code=http_status, detail="Поиск временно недоступен")

        lock = request.app.state.search_lock
        if lock.locked():
            status, http_status = "busy", 429
            raise HTTPException(status_code=http_status, detail="Уже выполняется другой поиск")

        # The unlocked acquire has no suspension point, so competing requests do not queue.
        async with lock:
            try:
                result = await search_until_disconnect(request, service, query)
            except Exception:
                http_status = 500
                raise HTTPException(status_code=http_status, detail="Не удалось выполнить поиск") from None

        if result is None:
            status, http_status = "disconnected", 499
            return Response(status_code=http_status)
        if result.status == "failed":
            response.status_code = 504 if SearchWarning.DEADLINE_EXCEEDED in result.warnings else 503
        status = result.status
        http_status = 200 if response.status_code is None else response.status_code
        summary = {"supplier_count": len(result.suppliers), "warnings": [warning.value for warning in result.warnings]}
        return result
    except asyncio.CancelledError:
        status, http_status = "cancelled", None
        raise
    finally:
        try:
            log_event(
                logger, "search.finished", status=status, http_status=http_status,
                duration_ms=duration_ms(started),
                level=logging.ERROR if status == "unexpected_error" else logging.INFO,
                **summary,
            )
        finally:
            request_id.reset(token)
