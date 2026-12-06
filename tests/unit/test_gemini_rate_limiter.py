import asyncio

import pytest

from app.clients.gemini_rate_limiter import GeminiRateLimiter


def test_allows_requests_up_to_limit():
    limiter = GeminiRateLimiter(3, clock=lambda: 0.0)
    assert [limiter.try_acquire() for _ in range(3)] == [True, True, True]


def test_denials_do_not_consume_capacity_and_records_expire_at_sixty_seconds():
    now = 0.0
    limiter = GeminiRateLimiter(1, clock=lambda: now)
    assert limiter.try_acquire() is True

    now = 59.999
    denials = [limiter.try_acquire() for _ in range(2)]
    now = 60.0
    assert limiter.try_acquire() is True
    assert limiter.try_acquire() is False
    assert denials == [False, False]


def test_records_expire_individually():
    now = 0.0
    limiter = GeminiRateLimiter(2, clock=lambda: now)
    assert limiter.try_acquire() is True

    now = 15.0
    assert limiter.try_acquire() is True

    now = 60.0
    assert limiter.try_acquire() is True
    after_first_expiry = limiter.try_acquire()

    now = 75.0
    assert limiter.try_acquire() is True
    assert limiter.try_acquire() is False
    assert after_first_expiry is False


def test_concurrent_coroutines_share_capacity():
    async def scenario():
        limiter = GeminiRateLimiter(3, clock=lambda: 0.0)
        start = asyncio.Event()

        async def acquire():
            await start.wait()
            return limiter.try_acquire()

        tasks = [asyncio.create_task(acquire()) for _ in range(10)]
        start.set()
        assert sum(await asyncio.gather(*tasks)) == 3

    asyncio.run(scenario())


@pytest.mark.parametrize("invalid", [0, -1, True, 1.5, "12"])
def test_rejects_invalid_limit(invalid):
    with pytest.raises((ValueError, TypeError)):
        GeminiRateLimiter(invalid)
