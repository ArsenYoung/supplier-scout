import asyncio
import logging
from contextlib import asynccontextmanager
from pathlib import Path

import httpx
from fastapi import FastAPI
from fastapi.staticfiles import StaticFiles

from app.api.routes import router
from app.clients.gemini import GeminiClient
from app.clients.gemini_rate_limiter import GeminiRateLimiter
from app.clients.tavily import TavilyClient
from app.config import Settings
from app.services.search import SearchService


@asynccontextmanager
async def lifespan(app: FastAPI):
    settings = Settings()
    limiter = GeminiRateLimiter(settings.gemini_requests_per_minute)
    app.state.gemini_rate_limiter = limiter
    app.state.search_lock = asyncio.Lock()
    app.state.search_service = None
    logging.basicConfig(format="%(levelname)s %(name)s: %(message)s")
    logging.getLogger("app").setLevel(settings.log_level)
    logging.getLogger(__name__).info("Supplier Scout started")

    async with httpx.AsyncClient() as http:
        if settings.tavily_api_key and settings.gemini_api_key:
            tavily = TavilyClient(
                http,
                api_key=settings.tavily_api_key,
                timeout_s=settings.tavily_timeout_s,
                max_results=settings.tavily_max_results,
            )
            gemini = GeminiClient(
                http,
                api_key=settings.gemini_api_key,
                timeout_s=settings.gemini_timeout_s,
                max_output_tokens=settings.gemini_max_output_tokens,
                rate_limiter=limiter,
            )
            app.state.search_service = SearchService(tavily, gemini, settings=settings)
        yield


app = FastAPI(title="Supplier Scout", lifespan=lifespan)
app.mount("/static", StaticFiles(directory=Path(__file__).with_name("static")), name="static")
app.include_router(router)
