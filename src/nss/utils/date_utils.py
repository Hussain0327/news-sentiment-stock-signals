"""Date and trading calendar utilities."""

from __future__ import annotations

from datetime import date, datetime, timedelta
from functools import lru_cache
from zoneinfo import ZoneInfo

import exchange_calendars as xcals


ET = ZoneInfo("US/Eastern")
UTC = ZoneInfo("UTC")


@lru_cache
def get_nyse_calendar() -> xcals.ExchangeCalendar:
    """Return cached NYSE calendar."""
    return xcals.get_calendar("XNYS")


def is_trading_day(d: date) -> bool:
    """Check if a date is a NYSE trading day."""
    cal = get_nyse_calendar()
    import pandas as pd
    ts = pd.Timestamp(d)
    return cal.is_session(ts)


def previous_trading_day(d: date) -> date:
    """Get the previous NYSE trading day."""
    cal = get_nyse_calendar()
    import pandas as pd
    ts = pd.Timestamp(d)
    prev = cal.previous_session(ts)
    return prev.date()


def next_trading_day(d: date) -> date:
    """Get the next NYSE trading day after date d.

    Works for both trading and non-trading days.
    """
    cal = get_nyse_calendar()
    import pandas as pd
    ts = pd.Timestamp(d)
    if cal.is_session(ts):
        return cal.next_session(ts).date()
    # For non-trading days, find the next valid session
    # by scanning forward (handles weekends and holidays)
    candidate = d + timedelta(days=1)
    for _ in range(10):  # max 10 days forward (covers long holiday runs)
        ts_c = pd.Timestamp(candidate)
        if cal.is_session(ts_c):
            return candidate
        candidate += timedelta(days=1)
    # Fallback: shouldn't happen in practice
    return candidate


def trading_days_between(start: date, end: date) -> list[date]:
    """Get all trading days between start and end (inclusive)."""
    cal = get_nyse_calendar()
    import pandas as pd
    sessions = cal.sessions_in_range(pd.Timestamp(start), pd.Timestamp(end))
    return [s.date() for s in sessions]


def assign_news_to_trade_date(
    published_at: datetime, cutoff_hour: int = 16
) -> date:
    """Assign a news article to a trading day based on publication time.

    News before cutoff_hour ET -> that day's trading day.
    News after cutoff_hour ET -> next trading day.
    Weekend/holiday news -> next trading day.
    """
    if published_at.tzinfo is None:
        pub_et = published_at.replace(tzinfo=UTC).astimezone(ET)
    else:
        pub_et = published_at.astimezone(ET)

    pub_date = pub_et.date()

    if pub_et.hour >= cutoff_hour:
        # After market close, assign to next trading day
        target = pub_date + timedelta(days=1)
    else:
        target = pub_date

    # If target is not a trading day, move to next trading day
    if not is_trading_day(target):
        target = next_trading_day(target)

    return target
