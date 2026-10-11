"""US market calendar: trading days, the next session, and the last close.

Holidays come from config.yaml (`market_holidays`); the defaults below are NYSE's official
full-day closures for 2026-2027 (NYSE Group holiday calendar, announced Nov 2024).
Extended-hours trading on NYSE Arca runs 4:00 AM - 8:00 PM ET on trading days.
"""
from datetime import date, datetime, time, timedelta

DEFAULT_HOLIDAYS = [
    # 2026
    "2026-01-01", "2026-01-19", "2026-02-16", "2026-04-03", "2026-05-25",
    "2026-06-19", "2026-07-03", "2026-09-07", "2026-11-26", "2026-12-25",
    # 2027
    "2027-01-01", "2027-01-18", "2027-02-15", "2027-03-26", "2027-05-31",
    "2027-06-18", "2027-07-05", "2027-09-06", "2027-11-25", "2027-12-24",
]

EXT_OPEN, EXT_CLOSE = time(4, 0), time(20, 0)


def holidays_from(cfg):
    return {date.fromisoformat(str(d)[:10]) for d in (cfg.get("market_holidays") or DEFAULT_HOLIDAYS)}


def is_trading_day(d, holidays):
    return d.weekday() < 5 and d not in holidays


def closed_reason(d, holidays):
    if d.weekday() >= 5:
        return "weekend"
    if d in holidays:
        return "market holiday"
    return ""


def market_open_now(now, holidays):
    return is_trading_day(now.date(), holidays) and EXT_OPEN <= now.time() < EXT_CLOSE


def next_trading_day(d, holidays):
    d += timedelta(days=1)
    while not is_trading_day(d, holidays):
        d += timedelta(days=1)
    return d


def last_close(now, holidays):
    """End of the most recent extended-hours session (8:00 PM ET) at or before `now`."""
    d = now.date()
    if is_trading_day(d, holidays) and now.time() >= EXT_CLOSE:
        return datetime.combine(d, EXT_CLOSE, now.tzinfo)
    d -= timedelta(days=1)
    while not is_trading_day(d, holidays):
        d -= timedelta(days=1)
    return datetime.combine(d, EXT_CLOSE, now.tzinfo)


def target_time(now, holidays, hours=12, session_open=time(6, 0)):
    """`hours` ahead. If that moment has no trading - a weekend, a market holiday, or the
    overnight gap before 4:00 AM - the forecast is for the next session at `session_open`
    (6:00 AM ET, the scheduled morning run). Returns (target, moved)."""
    t = now + timedelta(hours=hours)
    if is_trading_day(t.date(), holidays):
        if t.time() >= EXT_OPEN:
            return t, False
        return datetime.combine(t.date(), session_open, now.tzinfo), True
    return datetime.combine(next_trading_day(t.date(), holidays), session_open, now.tzinfo), True


def lookback_hours(now, holidays, minimum=12, maximum=72):
    """How far back news should go: at least 12 h, or back to the last close after a
    weekend/holiday (capped at 72 h)."""
    since_close = (now - last_close(now, holidays)).total_seconds() / 3600
    return max(minimum, min(maximum, since_close))
