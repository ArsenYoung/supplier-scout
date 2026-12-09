import os
import shutil
import socket
import subprocess
import threading
import time
from contextlib import asynccontextmanager
from datetime import datetime, timezone

import pytest
import uvicorn

from app.models import GeoStatus, RecommendedSupplier, SearchRequest, SearchResult, SearchWarning


BROWSER_SCENARIO = r"""
const assert = require("node:assert/strict");
const { chromium } = require("playwright");
const [baseUrl, executablePath] = process.argv.slice(1);

async function run() {
    const browser = await chromium.launch({ executablePath });
    try {
        const page = await browser.newPage();
        const endpoint = new URL("/api/search", baseUrl).href;
        let sendRequest;
        const permissionToSend = new Promise(resolve => { sendRequest = resolve; });
        await page.route("**/*", async route => {
            const url = new URL(route.request().url());
            if (url.origin !== new URL(baseUrl).origin) {
                await route.abort();
                return;
            }
            if (url.href === endpoint) await permissionToSend;
            await route.continue();
        });

        const response = await page.goto(baseUrl);
        assert.equal(response.status(), 200, "GET / должен открыть форму поиска");

        const product = page.getByRole("textbox", { name: /товар/i });
        const region = page.getByRole("textbox", { name: /регион/i });
        const submit = page.getByRole("button", { name: /найти/i });
        const cards = page.getByRole("article");
        const loading = page.getByText(/идёт поиск|выполняется поиск|ищем поставщиков/i);
        const empty = page.getByText("Подходящие поставщики не найдены", { exact: true });
        const partial = page.getByText(/поиск выполнен частично|неполная выдача|выдача неполная/i);

        await region.fill("Москва");

        async function search(query, checkLoading = false) {
            await product.fill(query);
            const result = page.waitForResponse(r => r.url() === endpoint);
            await submit.click();
            if (checkLoading) {
                await loading.waitFor({ state: "visible" });
                assert.equal(await submit.isDisabled(), true);
                sendRequest();
            }
            assert.equal((await result).status(), 200);
            await loading.waitFor({ state: "hidden" });
        }

        const firstName = "Цех <strong>Север</strong>";
        await search("Моцарелла", true);
        await cards.nth(1).waitFor({ state: "visible" });
        assert.equal(await cards.count(), 2);
        assert.equal(await cards.nth(0).getByRole("heading").textContent(), firstName);
        assert.equal(await cards.nth(1).getByRole("heading").textContent(), "Второй поставщик");

        const first = cards.nth(0);
        for (const text of [
            "Тверь", "Москва", "600 ₽/кг", "10 кг", "По будням",
            "Уточните цену.", "+7 900 000-00-10", "Не указано",
        ]) {
            await first.getByText(text, { exact: true }).first().waitFor({ state: "visible" });
        }
        assert.equal(await first.locator('a[href="https://example.test/cheese"]').count(), 1);
        assert.equal(await first.getByRole("heading").locator("strong").count(), 0);
        assert.equal(await partial.isVisible(), false);

        await search("Редкий товар");
        await empty.waitFor({ state: "visible" });
        assert.equal(await cards.count(), 0);
        assert.equal(await partial.isVisible(), false);

        await search("Сливки");
        await partial.waitFor({ state: "visible" });
        await cards.first().waitFor({ state: "visible" });
        assert.equal(await cards.count(), 1);
        assert.equal(await empty.isVisible(), false);

        await search("Ягоды");
        await partial.waitFor({ state: "visible" });
        await cards.first().waitFor({ state: "hidden" });
        assert.equal(await empty.isVisible(), false);
    } finally {
        await browser.close();
    }
}

run().catch(error => {
    console.error(error);
    process.exitCode = 1;
});
"""


def test_search_form_renders_results_in_chrome(monkeypatch, tmp_path):
    node = shutil.which("node")
    chrome = os.environ.get("CHROME_BIN") or shutil.which("google-chrome") or shutil.which("chromium")
    if not node or not chrome:
        pytest.skip("Для браузерного теста нужны Node.js и Chrome")
    playwright = subprocess.run(
        [node, "-e", "require.resolve('playwright')"], capture_output=True, text=True, timeout=5,
    )
    if playwright.returncode:
        pytest.skip("Для браузерного теста нужен модуль Playwright для Node.js")

    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("TAVILY_API_KEY", raising=False)
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    from app.main import app

    supplier = RecommendedSupplier(
        name="Цех <strong>Север</strong>",
        product="Моцарелла",
        product_match="exact",
        is_b2b=True,
        location="Тверь",
        delivery_regions="Москва",
        phone="+7 900 000-00-10",
        email=None,
        website=None,
        price="600 ₽/кг",
        min_order="10 кг",
        delivery_terms="По будням",
        evidence=[],
        sources={"source-1": "https://example.test/cheese"},
        geo_status=GeoStatus.DELIVERY_CONFIRMED,
        contact_available=True,
        recommendation="Уточните цену.",
    )
    second = supplier.model_copy(update={"name": "Второй поставщик"})
    cases = {
        "Моцарелла": ("success", [supplier, second]),
        "Редкий товар": ("success", []),
        "Сливки": ("partial", [supplier]),
        "Ягоды": ("partial", []),
    }
    received = []

    class FakeSearchService:
        async def search(self, request):
            received.append(request)
            status, suppliers = cases[request.product]
            return SearchResult(
                status=status,
                suppliers=suppliers,
                warnings=[SearchWarning.GEMINI_LIMIT] if status == "partial" else [],
                retrieved_at=datetime(2026, 12, 6, 12, 0, tzinfo=timezone.utc),
                duration_ms=35,
            )

    original_lifespan = app.router.lifespan_context

    @asynccontextmanager
    async def lifespan(application):
        async with original_lifespan(application):
            monkeypatch.setattr(application.state, "search_service", FakeSearchService(), raising=False)
            yield

    monkeypatch.setattr(app.router, "lifespan_context", lifespan)
    server = uvicorn.Server(uvicorn.Config(app, log_level="warning"))
    with socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))
        port = listener.getsockname()[1]
        thread = threading.Thread(target=server.run, kwargs={"sockets": [listener]}, daemon=True)
        thread.start()
        try:
            deadline = time.monotonic() + 5
            while not server.started and thread.is_alive() and time.monotonic() < deadline:
                time.sleep(0.01)
            assert server.started, "Тестовый FastAPI не запустился"
            result = subprocess.run(
                [node, "-e", BROWSER_SCENARIO, f"http://127.0.0.1:{port}/", chrome],
                capture_output=True, text=True, timeout=35,
            )
            assert result.returncode == 0, result.stderr
        finally:
            server.should_exit = True
            thread.join(timeout=5)

    assert received == [SearchRequest(product=product, region="Москва") for product in cases]
