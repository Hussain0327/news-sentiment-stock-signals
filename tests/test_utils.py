"""Tests for utility modules."""

from __future__ import annotations

import time
from datetime import date, datetime
from zoneinfo import ZoneInfo

import pytest

from nss.ingestion.rate_limiter import TokenBucketLimiter, finnhub_limiter, alpha_vantage_limiter
from nss.utils.date_utils import (
    assign_news_to_trade_date,
    is_trading_day,
    next_trading_day,
    previous_trading_day,
    trading_days_between,
)


class TestTradingCalendar:
    def test_weekday_is_trading_day(self):
        # 2025-01-06 is Monday
        assert is_trading_day(date(2025, 1, 6)) is True

    def test_weekend_is_not_trading_day(self):
        # 2025-01-04 is Saturday
        assert is_trading_day(date(2025, 1, 4)) is False

    def test_holiday_is_not_trading_day(self):
        # 2025-01-01 is New Year's Day
        assert is_trading_day(date(2025, 1, 1)) is False

    def test_next_trading_day_from_friday(self):
        # 2025-01-03 is Friday
        nxt = next_trading_day(date(2025, 1, 3))
        assert nxt == date(2025, 1, 6)  # Monday

    def test_previous_trading_day_from_monday(self):
        # 2025-01-06 is Monday
        prev = previous_trading_day(date(2025, 1, 6))
        assert prev == date(2025, 1, 3)  # Friday

    def test_trading_days_between(self):
        # 2025-01-13 to 2025-01-17 is a normal Mon-Fri week
        days = trading_days_between(date(2025, 1, 13), date(2025, 1, 17))
        assert len(days) == 5


class TestNewsAlignment:
    def test_before_cutoff_same_day(self):
        # 10 AM ET on a Monday
        pub = datetime(2025, 1, 6, 15, 0, 0, tzinfo=ZoneInfo("UTC"))  # 10 AM ET
        td = assign_news_to_trade_date(pub, cutoff_hour=16)
        assert td == date(2025, 1, 6)

    def test_after_cutoff_next_day(self):
        # 5 PM ET on a Monday = 10 PM UTC
        pub = datetime(2025, 1, 6, 22, 0, 0, tzinfo=ZoneInfo("UTC"))
        td = assign_news_to_trade_date(pub, cutoff_hour=16)
        assert td == date(2025, 1, 7)  # Tuesday

    def test_friday_after_cutoff_goes_to_monday(self):
        # Friday 5 PM ET
        pub = datetime(2025, 1, 3, 22, 0, 0, tzinfo=ZoneInfo("UTC"))
        td = assign_news_to_trade_date(pub, cutoff_hour=16)
        assert td == date(2025, 1, 6)  # Monday

    def test_saturday_news_goes_to_monday(self):
        # Saturday 10 AM ET
        pub = datetime(2025, 1, 4, 15, 0, 0, tzinfo=ZoneInfo("UTC"))
        td = assign_news_to_trade_date(pub, cutoff_hour=16)
        assert td == date(2025, 1, 6)  # Monday

    def test_naive_datetime_treated_as_utc(self):
        # Naive datetime should be treated as UTC
        pub = datetime(2025, 1, 6, 14, 0, 0)  # 9 AM ET
        td = assign_news_to_trade_date(pub, cutoff_hour=16)
        assert td == date(2025, 1, 6)


class TestTokenBucketLimiter:
    def test_acquire_within_capacity(self):
        limiter = TokenBucketLimiter(rate=100, capacity=10)
        # Should not block
        start = time.monotonic()
        limiter.acquire()
        elapsed = time.monotonic() - start
        assert elapsed < 0.5

    def test_try_acquire_succeeds(self):
        limiter = TokenBucketLimiter(rate=100, capacity=5)
        assert limiter.try_acquire() is True

    def test_try_acquire_fails_when_empty(self):
        limiter = TokenBucketLimiter(rate=0.001, capacity=1)
        assert limiter.try_acquire() is True
        assert limiter.try_acquire() is False  # Empty now

    def test_tokens_refill(self):
        limiter = TokenBucketLimiter(rate=1000, capacity=10)
        # Drain
        for _ in range(10):
            limiter.try_acquire()
        # Wait a bit for refill
        time.sleep(0.02)
        assert limiter.try_acquire() is True

    def test_finnhub_limiter_created(self):
        limiter = finnhub_limiter()
        assert limiter.capacity == 50

    def test_alpha_vantage_limiter_created(self):
        limiter = alpha_vantage_limiter()
        assert limiter.capacity == 25
