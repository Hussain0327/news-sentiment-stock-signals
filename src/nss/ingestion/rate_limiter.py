"""Token-bucket rate limiter for API calls."""

from __future__ import annotations

import asyncio
import threading
import time
from dataclasses import dataclass, field


@dataclass
class TokenBucketLimiter:
    """Thread-safe token-bucket rate limiter.

    Args:
        rate: Number of tokens added per second.
        capacity: Maximum number of tokens in the bucket.
    """

    rate: float
    capacity: float
    _tokens: float = field(init=False)
    _last_refill: float = field(init=False)
    _lock: threading.Lock = field(init=False, default_factory=threading.Lock)

    def __post_init__(self) -> None:
        self._tokens = self.capacity
        self._last_refill = time.monotonic()

    def _refill(self) -> None:
        now = time.monotonic()
        elapsed = now - self._last_refill
        self._tokens = min(self.capacity, self._tokens + elapsed * self.rate)
        self._last_refill = now

    def acquire(self, tokens: int = 1) -> None:
        """Block until tokens are available."""
        while True:
            with self._lock:
                self._refill()
                if self._tokens >= tokens:
                    self._tokens -= tokens
                    return
            time.sleep(0.1)

    def try_acquire(self, tokens: int = 1) -> bool:
        """Try to acquire tokens without blocking."""
        with self._lock:
            self._refill()
            if self._tokens >= tokens:
                self._tokens -= tokens
                return True
            return False


# Pre-configured limiters per data source
def alpaca_limiter() -> TokenBucketLimiter:
    """Alpaca: 200 requests/min."""
    return TokenBucketLimiter(rate=200 / 60, capacity=200)


def alpha_vantage_limiter() -> TokenBucketLimiter:
    """Alpha Vantage: 25 requests/day (conservative)."""
    return TokenBucketLimiter(rate=25 / 86400, capacity=25)


def finnhub_limiter() -> TokenBucketLimiter:
    """Finnhub: 50 requests/min (free tier 60, conservative)."""
    return TokenBucketLimiter(rate=50 / 60, capacity=50)
