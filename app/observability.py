import asyncio
import logging
from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field
from time import perf_counter

request_id: ContextVar[str | None] = ContextVar("request_id", default=None)

_PROVIDER_ERROR_KINDS = {
    "access", "http", "incomplete_generation", "invalid_request", "invalid_response",
    "local_rate_limit", "network", "quota", "rate_limit", "timeout",
}


def duration_ms(started: float) -> int:
    return int((perf_counter() - started) * 1000)


def log_event(logger: logging.Logger, event: str, *, level: int = logging.INFO, **fields: object) -> None:
    fields = {key: value for key, value in {"request_id": request_id.get(), **fields}.items()
              if value is not None}
    message = " ".join(f"{key}={value}" for key, value in fields.items())
    logger.log(level, "%s %s", event, message, extra={"event": event, **fields})


@dataclass
class HttpAttempts:
    count: int = 0


_http_attempts: ContextVar[HttpAttempts | None] = ContextVar("http_attempts", default=None)


@contextmanager
def count_http_attempts() -> Iterator[HttpAttempts]:
    attempts = HttpAttempts()
    token = _http_attempts.set(attempts)
    try:
        yield attempts
    finally:
        _http_attempts.reset(token)


@dataclass
class ProviderCall:
    http_attempts: int = 0
    http_status: int | None = None
    first_http_status: int | None = None
    http_models: list[str] = field(default_factory=list)

    def start_http_attempt(self, *, model: str | None = None) -> None:
        self.http_attempts += 1
        self.http_status = None
        if model is not None:
            self.http_models.append(model)
        attempts = _http_attempts.get()
        if attempts is not None:
            attempts.count += 1


@contextmanager
def observe_provider(
    logger: logging.Logger, provider: str, provider_error: type[Exception],
) -> Iterator[ProviderCall]:
    started = perf_counter()
    call = ProviderCall()
    outcome = "success"
    error_kind = None
    try:
        yield call
    except asyncio.CancelledError:
        outcome = "cancelled"
        raise
    except Exception as error:
        outcome = "error"
        kind = getattr(error, "kind", None) if isinstance(error, provider_error) else None
        error_kind = kind if isinstance(kind, str) and kind in _PROVIDER_ERROR_KINDS else "unexpected_error"
        raise
    finally:
        log_event(
            logger, "provider.finished", provider=provider, outcome=outcome,
            duration_ms=duration_ms(started), http_attempted=bool(call.http_attempts),
            http_attempts=call.http_attempts, http_status=call.http_status,
            first_http_status=call.first_http_status, http_models=tuple(call.http_models) or None,
            error_kind=error_kind,
        )
