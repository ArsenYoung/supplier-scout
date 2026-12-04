import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI

from app.api.routes import router
from app.config import Settings


@asynccontextmanager
async def lifespan(_app: FastAPI):
    settings = Settings()
    logging.basicConfig(format="%(levelname)s %(name)s: %(message)s")
    logging.getLogger("app").setLevel(settings.log_level)
    logging.getLogger(__name__).info("Supplier Scout started")
    yield


app = FastAPI(title="Supplier Scout", lifespan=lifespan)
app.include_router(router)
