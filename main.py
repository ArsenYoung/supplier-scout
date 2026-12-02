import asyncio

import httpx
from fastapi import FastAPI
from fastapi.responses import HTMLResponse


app = FastAPI()

TARGETS = {
    "tavily": "https://api.tavily.com/",
    "gemini": "https://generativelanguage.googleapis.com/",
}


@app.get("/", response_class=HTMLResponse)
async def home():
    return "<!doctype html><html><body><h1>Supplier Scout Hosting Test</h1></body></html>"


@app.get("/health")
async def health():
    return {"status": "ok"}


@app.get("/slow")
async def slow():
    await asyncio.sleep(60)
    return {"status": "ok"}


@app.get("/connectivity")
async def connectivity():
    results = {}
    async with httpx.AsyncClient() as client:
        for name, url in TARGETS.items():
            try:
                response = await client.get(url, timeout=10.0)
            except httpx.RequestError as exc:
                results[name] = {
                    "kind": "network_error",
                    "error": type(exc).__name__,
                    "detail": str(exc),
                }
            else:
                results[name] = {"kind": "http", "status_code": response.status_code}
    return results
