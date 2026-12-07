import asyncio
import logging
from pathlib import Path

from fastapi import APIRouter, HTTPException, Request, Response
from fastapi.responses import HTMLResponse
from fastapi.templating import Jinja2Templates

from app.models import SearchRequest, SearchResult, SearchWarning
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
    service = request.app.state.search_service
    if service is None:
        raise HTTPException(status_code=503, detail="Поиск временно недоступен")

    lock = request.app.state.search_lock
    if lock.locked():
        raise HTTPException(status_code=429, detail="Уже выполняется другой поиск")

    # The unlocked acquire has no suspension point, so competing requests do not queue.
    async with lock:
        try:
            result = await search_until_disconnect(request, service, query)
        except Exception as error:
            logger.error("Unexpected search error (%s)", type(error).__name__)
            raise HTTPException(status_code=500, detail="Не удалось выполнить поиск") from None

    if result is None:
        return Response(status_code=499)
    if result.status == "failed":
        response.status_code = 504 if SearchWarning.DEADLINE_EXCEEDED in result.warnings else 503
    return result
