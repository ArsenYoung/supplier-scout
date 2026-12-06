import time
from collections import deque
from collections.abc import Callable


class GeminiRateLimiter:
    """Limit Gemini HTTP attempts in a rolling 60-second window."""

    def __init__(
        self, requests_per_minute: int, *, clock: Callable[[], float] = time.monotonic,
    ) -> None:
        if not isinstance(requests_per_minute, int) or isinstance(requests_per_minute, bool):
            raise TypeError("requests_per_minute must be an integer")
        if requests_per_minute <= 0:
            raise ValueError("requests_per_minute must be positive")
        self._limit = requests_per_minute
        self._clock = clock
        self._attempts: deque[float] = deque()

    def try_acquire(self) -> bool:
        now = self._clock()
        while self._attempts and now - self._attempts[0] >= 60:
            self._attempts.popleft()
        if len(self._attempts) >= self._limit:
            return False
        self._attempts.append(now)
        return True
