"""
Slows down password guessing on the login page.

Two sliding windows of failed attempts, both in memory:
  - per (account, source address): a few wrong tries from one place are enough
  - per account, from anywhere: a higher ceiling that still holds if the source
    address is faked (X-Forwarded-For is only as trustworthy as the proxy)
A successful login clears the first. Unknown email addresses are counted exactly
like real ones, so the response never reveals which accounts exist.

In memory means it resets on restart and is per process - right for this app's
single small instance, not for a fleet. The trade-off of the account ceiling: a
determined stranger can lock an account out for the length of the window.
"""

import time
from collections import OrderedDict, deque
from collections.abc import Callable

from app.core import config

_MAX_KEYS = 5000          # a flood of made-up addresses must not grow memory without limit


class LoginThrottle:
    def __init__(self, clock: Callable[[], float] = time.monotonic):
        self.clock = clock
        self._failures: OrderedDict[tuple, deque] = OrderedDict()

    def _window(self) -> float:
        return config.LOGIN_WINDOW_MINUTES * 60

    def _recent(self, key: tuple) -> deque:
        times = self._failures.get(key)
        if times is None:
            return deque()
        cutoff = self.clock() - self._window()
        while times and times[0] <= cutoff:
            times.popleft()
        if not times:
            self._failures.pop(key, None)
        return times

    def _limits(self, email: str, source: str):
        email = (email or "").strip().lower()
        return (
            ((email, source), config.LOGIN_MAX_FAILURES_PER_SOURCE),
            ((email, None), config.LOGIN_MAX_FAILURES_PER_ACCOUNT),
        )

    def retry_after(self, email: str, source: str) -> int:
        """Seconds until another attempt is allowed; 0 if one is allowed now."""
        wait = 0.0
        for key, limit in self._limits(email, source):
            times = self._recent(key)
            if len(times) >= limit:
                wait = max(wait, times[len(times) - limit] + self._window() - self.clock())
        return int(wait) + 1 if wait > 0 else 0

    def record_failure(self, email: str, source: str) -> None:
        for key, _ in self._limits(email, source):
            self._failures.setdefault(key, deque()).append(self.clock())
            self._failures.move_to_end(key)
        while len(self._failures) > _MAX_KEYS:
            self._failures.popitem(last=False)

    def record_success(self, email: str, source: str) -> None:
        self._failures.pop(self._limits(email, source)[0][0], None)

    def reset(self) -> None:
        self._failures.clear()


login_throttle = LoginThrottle()
