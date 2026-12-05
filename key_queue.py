import time
from collections import deque
from collections.abc import Callable


class GeminiKeyQueue:
    """Round-robin keys within one route and model. A key can serve several requests at once.

    Each request takes the key at the front and moves it to the back immediately. A key is skipped only
    while it is cooling down after Google rejected it, or while it already sent `rpm` requests in the last 60 seconds.
    """

    def __init__(self, keys: tuple[str, ...], rpm: int, clock: Callable[[], float] = time.monotonic):
        self._keys = keys
        self._rpm = rpm
        self._clock = clock
        self._order = deque(range(len(keys)))
        self._requests: list[deque[float]] = [deque() for _ in keys]
        self._cool_until = [0.0] * len(keys)

    def _ready_at(self, idx: int, now: float) -> float:
        requests = self._requests[idx]
        while requests and requests[0] <= now - 60:
            requests.popleft()
        ready = self._cool_until[idx]
        if self._rpm and len(requests) >= self._rpm:
            ready = max(ready, requests[0] + 60)
        return ready

    def take(self, tried: set[int]) -> tuple[int, str] | None:
        now = self._clock()
        for position, idx in enumerate(self._order):
            if idx in tried or self._ready_at(idx, now) > now:
                continue
            del self._order[position]
            self._order.append(idx)
            if self._rpm:
                self._requests[idx].append(now)
            return idx, self._keys[idx]
        return None

    def cool_down(self, idx: int, seconds: float) -> None:
        """Rest a key that Google rejected (429, invalid key). Requests already running on it are not affected."""
        self._cool_until[idx] = max(self._cool_until[idx], self._clock() + seconds)

    def seconds_until_available(self) -> float:
        now = self._clock()
        return max(0.0, min((self._ready_at(idx, now) for idx in self._order), default=0.0) - now)
