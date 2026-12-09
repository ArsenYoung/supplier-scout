import asyncio
import logging
from collections import Counter
from collections.abc import Awaitable, Callable, Sequence
from datetime import datetime, timezone
from functools import partial
from itertools import zip_longest
from time import perf_counter

from pydantic import AnyHttpUrl

from app.clients.gemini import GeminiClient, GeminiError
from app.clients.tavily import TavilyClient, TavilyError
from app.config import Settings
from app.domain.deduplication import deduplicate_suppliers
from app.domain.ranking import build_recommendation, rank_suppliers
from app.models import (
    RecommendedSupplier,
    SearchRequest,
    SearchResult,
    SearchWarning,
    SourceDocument,
    Supplier,
    SupplierCandidate,
)
from app.observability import count_http_attempts, duration_ms, log_event
from experiments.source_text_cleaning.extractor_v2 import ExtractionError, Extractor
from experiments.source_text_cleaning.source_text_cleaner_v3 import clean_text
from experiments.source_text_cleaning.validation_v2 import _visible
from app.domain.minimal_validation import validate_suppliers_with_rejections


logger = logging.getLogger(__name__)


def _log_stage(stage: str, started: float, **counts: object) -> None:
    log_event(logger, "search.stage_finished", stage=stage, duration_ms=duration_ms(started), **counts)


async def _collect_before_deadline[T](
    operations: Sequence[Callable[[], Awaitable[T | SearchWarning | None]]],
    deadline: float,
) -> list[T | SearchWarning | None]:
    if not operations:
        return []

    loop = asyncio.get_running_loop()

    async def run(operation: Callable[[], Awaitable[T | SearchWarning | None]]) -> T | SearchWarning | None:
        if loop.time() >= deadline:
            return SearchWarning.DEADLINE_EXCEEDED
        result = await operation()
        if result is not None and loop.time() >= deadline:
            return SearchWarning.DEADLINE_EXCEEDED
        return result

    tasks = [asyncio.create_task(run(operation)) for operation in operations]
    try:
        completed, _ = await asyncio.wait(
            tasks, timeout=max(0.0, deadline - loop.time()), return_when=asyncio.FIRST_EXCEPTION,
        )
    finally:
        for task in tasks:
            if not task.done():
                task.cancel()
        drained = asyncio.gather(*tasks, return_exceptions=True)
        cancellation = None
        while not drained.done():
            try:
                # A second cancellation must not interrupt child cleanup.
                await asyncio.shield(drained)
            except asyncio.CancelledError as error:
                cancellation = error
        if cancellation is not None:
            raise cancellation

    # A programming error raised during deadline cleanup still fails the search.
    for result in drained.result():
        if isinstance(result, BaseException) and not isinstance(result, asyncio.CancelledError):
            raise result
    return [
        task.result() if task in completed else SearchWarning.DEADLINE_EXCEEDED
        for task in tasks
    ]


def _select_documents(
    branches: Sequence[Sequence[SourceDocument]], limit: int,
) -> list[SourceDocument]:
    selected = []
    seen: set[AnyHttpUrl] = set()
    for pair in zip_longest(*branches):
        for document in pair:
            if document is None or document.url in seen:
                continue
            seen.add(document.url)
            selected.append(document)
            if len(selected) == limit:
                return selected
    return selected


class SearchService:
    def __init__(
        self, tavily: TavilyClient, gemini: GeminiClient, *, settings: Settings,
    ) -> None:
        self._tavily = tavily
        self._external_deadline_s = settings.search_external_deadline_s
        self._max_documents = settings.search_max_documents
        self._extraction_concurrency = settings.search_extraction_concurrency
        self._max_source_chars = settings.gemini_max_source_chars
        self._extractor = Extractor(gemini, max_source_chars=self._max_source_chars)

    async def _find_sources(self, query: str) -> list[SourceDocument] | SearchWarning:
        try:
            return await self._tavily.search(query)
        except TavilyError as error:
            if error.kind in {"rate_limit", "quota"}:
                return SearchWarning.TAVILY_LIMIT
            return SearchWarning.TAVILY_ERROR

    async def search(self, request: SearchRequest) -> SearchResult:
        loop = asyncio.get_running_loop()
        started = loop.time()
        deadline = started + self._external_deadline_s
        queries = (
            f"{request.product} оптом отдел продаж телефон {request.region}",
            f"{request.product} оптом условия доставки {request.region}",
        )
        stage_started = perf_counter()
        with count_http_attempts() as tavily_attempts:
            branches = await _collect_before_deadline(
                [partial(self._find_sources, query) for query in queries], deadline,
            )
        source_branches = [branch for branch in branches if isinstance(branch, list)]
        documents = _select_documents(
            [branch if isinstance(branch, list) else [] for branch in branches], self._max_documents,
        )
        _log_stage(
            "sources", stage_started,
            sources_returned=sum(map(len, source_branches)),
            sources_unique=len({source.url for branch in source_branches for source in branch}),
            sources_selected=len(documents), http_attempts=tavily_attempts.count,
        )

        semaphore = asyncio.Semaphore(self._extraction_concurrency)
        stop_extraction = False

        async def extract(
            source: SourceDocument,
        ) -> tuple[SourceDocument, list[SupplierCandidate]] | SearchWarning | None:
            nonlocal stop_extraction
            async with semaphore:
                if stop_extraction:
                    return None
                if loop.time() >= deadline:
                    return SearchWarning.DEADLINE_EXCEEDED

                cleaned_content, _ = clean_text(source.content, str(source.url))
                cleaned_source = source.model_copy(update={"content": cleaned_content})
                # Use the validator's complete lines and title for both stages.
                title, content = _visible(cleaned_source, self._max_source_chars)
                prepared_source = cleaned_source.model_copy(update={"title": title, "content": content})
                if loop.time() >= deadline:
                    return SearchWarning.DEADLINE_EXCEEDED
                if not (title.strip() or content.strip()):
                    return prepared_source, []
                try:
                    return prepared_source, await self._extractor.extract(prepared_source, request)
                except GeminiError as error:
                    if error.kind in {"rate_limit", "local_rate_limit"}:
                        stop_extraction = True
                        return SearchWarning.GEMINI_LIMIT
                    return SearchWarning.GEMINI_ERROR
                except ExtractionError:
                    return SearchWarning.EXTRACTION_ERROR

        stage_started = perf_counter()
        with count_http_attempts() as gemini_attempts:
            extractions = await _collect_before_deadline(
                [partial(extract, source) for source in documents], deadline,
            )
        extracted = [result for result in extractions if isinstance(result, tuple)]
        _log_stage(
            "extraction", stage_started, sources_processed=len(extracted),
            candidates=sum(len(result) for _, result in extracted),
            http_attempts=gemini_attempts.count,
        )
        seen_warnings = {
            result for result in (*branches, *extractions) if isinstance(result, SearchWarning)
        }
        processed = bool(extracted) or any(isinstance(branch, list) and not branch for branch in branches)

        stage_started = perf_counter()
        validated: list[Supplier] = []
        rejections: Counter[str] = Counter()
        for source, candidates in extracted:
            accepted, rejected = validate_suppliers_with_rejections(
                candidates, source, request, max_source_chars=self._max_source_chars,
            )
            validated.extend(accepted)
            rejections.update(rejected)
        _log_stage(
            "validation", stage_started, accepted=len(validated), rejected=rejections.total(),
            rejection_reasons=dict(rejections),
        )

        stage_started = perf_counter()
        deduplicated = deduplicate_suppliers(validated)
        _log_stage(
            "deduplication", stage_started, suppliers_before=len(validated),
            suppliers_after=len(deduplicated),
        )

        stage_started = perf_counter()
        suppliers = [
            RecommendedSupplier(**supplier.model_dump(), recommendation=build_recommendation(supplier))
            for supplier in rank_suppliers(deduplicated)
        ]
        _log_stage("ranking", stage_started, supplier_count=len(suppliers))
        status = "success"
        if seen_warnings:
            status = "partial" if processed else "failed"
        return SearchResult(
            status=status,
            suppliers=suppliers,
            warnings=[warning for warning in SearchWarning if warning in seen_warnings],
            retrieved_at=datetime.now(timezone.utc),
            duration_ms=int((loop.time() - started) * 1000),
        )
