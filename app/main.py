import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI

from app.api.routes import router
from app.clients.gemini_rate_limiter import GeminiRateLimiter
from app.config import Settings


@asynccontextmanager
async def lifespan(app: FastAPI):
    settings = Settings()
    app.state.gemini_rate_limiter = GeminiRateLimiter(settings.gemini_requests_per_minute)
    logging.basicConfig(format="%(levelname)s %(name)s: %(message)s")
    logging.getLogger("app").setLevel(settings.log_level)
    logging.getLogger(__name__).info("Supplier Scout started")
    yield


app = FastAPI(title="Supplier Scout", lifespan=lifespan)
app.include_router(router)
