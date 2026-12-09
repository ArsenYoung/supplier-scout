import asyncio
import logging
from contextlib import asynccontextmanager, contextmanager
from pathlib import Path
from threading import Lock

import httpx
from fastapi import FastAPI
from fastapi.staticfiles import StaticFiles

from app.api.routes import router
from app.clients.gemini import GeminiClient
from app.clients.gemini_rate_limiter import GeminiRateLimiter
from app.clients.tavily import TavilyClient
from app.config import Settings
from app.services.search import SearchService


_TRANSPORT_LOG_NAMES = ("httpx", "httpcore")
_transport_logging_lock = Lock()
_active_lifespans = 0
_transport_logging_state: dict[logging.Logger, tuple[int, bool]] = {}


@contextmanager
def _silence_transport_logging():
    global _active_lifespans
    with _transport_logging_lock:
        if _active_lifespans == 0:
            parents = [logging.getLogger(name) for name in _TRANSPORT_LOG_NAMES]
            children = [
                logger for name, logger in logging.Logger.manager.loggerDict.copy().items()
                if isinstance(logger, logging.Logger) and name.startswith(("httpx.", "httpcore."))
            ]
            for logger in (*parents, *children):
                _transport_logging_state[logger] = (logger.level, logger.disabled)
                # A child can have its own level, so disabling only the parents is insufficient.
                logger.disabled = True
                logger.setLevel(logging.CRITICAL + 1)
        _active_lifespans += 1

    try:
        yield
    finally:
        with _transport_logging_lock:
            _active_lifespans -= 1
            if _active_lifespans == 0:
                for logger, (level, disabled) in _transport_logging_state.items():
                    logger.setLevel(level)
                    logger.disabled = disabled
                _transport_logging_state.clear()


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

    # Dependency logs can include complete URLs and response headers.
    with _silence_transport_logging():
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
