"""Step 1 (prices) and the statistical baseline used by step 4."""
import math
from datetime import datetime, timedelta

import requests

from .log import log


QUOTE_FIELDS = [  # (price field, time field, label) in Yahoo's quote data
    ("postMarketPrice", "postMarketTime", "after-hours"),
    ("preMarketPrice", "preMarketTime", "pre-market"),
    ("extendedMarketPrice", "extendedMarketTime", "extended-hours"),
    ("regularMarketPrice", "regularMarketTime", "regular session"),
]


def _epoch(value, tz):
    if value is None:
        return None
    if isinstance(value, datetime):
        return value.astimezone(tz)
    try:
        return datetime.fromtimestamp(int(value), tz)
    except Exception:  # noqa: BLE001
        return None


def quote_candidates(info, tz):
    """All (price, time, label) pairs found in a Yahoo quote dict, including any
    overnight fields Yahoo may add (e.g. overnightMarketPrice / overnightMarketTime)."""
    fields = list(QUOTE_FIELDS)
    for key in info:
        if key.lower().startswith("overnight") and key.endswith("Price"):
            fields.append((key, key[:-5] + "Time", "overnight"))
    out = []
    for pk, tk, label in fields:
        price, ts = info.get(pk), _epoch(info.get(tk), tz)
        try:
            price = float(price)
        except (TypeError, ValueError):
            continue
        if price > 0 and ts:
            out.append((price, ts, f"yahoo {label}"))
    return out


def latest_price(symbol, tz, finnhub_key=""):
    """Most recent trade from any session (regular, pre-market, after-hours, overnight).
    Compares Yahoo 1-minute bars with Yahoo's quote fields and keeps the newest.
    Returns (price, timestamp, source) or None."""
    candidates = []
    try:
        import yfinance as yf
        tk = yf.Ticker(symbol)
        try:
            bars = tk.history(period="2d", interval="1m", prepost=True)
            if bars is not None and not bars.empty:
                candidates.append((float(bars["Close"].iloc[-1]),
                                   bars.index[-1].tz_convert(tz).to_pydatetime(), "yahoo 1-min bars"))
        except Exception as e:  # noqa: BLE001
            log(f"{symbol}: Yahoo bars failed ({e})")
        try:
            candidates += quote_candidates(tk.info or {}, tz)
        except Exception as e:  # noqa: BLE001
            log(f"{symbol}: Yahoo quote failed ({e})")
    except Exception as e:  # noqa: BLE001
        log(f"{symbol}: yfinance unavailable ({e})")
    if not candidates and finnhub_key:
        try:
            q = requests.get("https://finnhub.io/api/v1/quote", timeout=20,
                             params={"symbol": symbol, "token": finnhub_key}).json()
            if q.get("c"):
                candidates.append((float(q["c"]), datetime.fromtimestamp(q["t"], tz), "finnhub"))
        except Exception as e:  # noqa: BLE001
            log(f"{symbol}: Finnhub price failed ({e})")
    if not candidates:
        return None
    return max(candidates, key=lambda c: c[1])


_hist = {}


def price_at(symbol, target, now, tz):
    """Price of `symbol` at time `target` (for scoring a prediction).
    Uses the last trade at or before `target` if it is within 90 minutes; otherwise (market
    closed at that moment) the first trade after `target`. Returns (price, time) or None if
    that price does not exist yet."""
    if target > now:
        return None
    try:
        import yfinance as yf
        old = now - target > timedelta(days=6)
        key = (symbol, old)
        if key not in _hist:
            h = yf.Ticker(symbol).history(period="60d" if old else "7d",
                                          interval="5m" if old else "1m", prepost=True)
            if h is not None and not h.empty:
                h.index = h.index.tz_convert(tz)
            _hist[key] = h
        h = _hist[key]
        if h is None or h.empty:
            return None
        before = h[h.index <= target]
        if not before.empty and target - before.index[-1].to_pydatetime() <= timedelta(minutes=90):
            return float(before["Close"].iloc[-1]), before.index[-1].to_pydatetime()
        after = h[h.index > target]
        if not after.empty:
            return float(after["Close"].iloc[0]), after.index[0].to_pydatetime()
    except Exception as e:  # noqa: BLE001
        log(f"{symbol}: price history for scoring failed ({e})")
    return None


def reset_cache():
    _hist.clear()


def search_prices(llm, symbols, now):
    """Last resort: ask Gemini (web search) for prices Yahoo/Finnhub could not give."""
    if not symbols or not llm.grounding:
        return {}  # without live web search the AI would only guess a price
    try:
        reply = llm.ask_json(
            f"Search the web for the most recent extended-hours (pre-market or after-hours) trade "
            f"price of these US-listed ETFs as of {now:%Y-%m-%d %H:%M} US Eastern: {', '.join(symbols)}. "
            'Reply with JSON only: {"SYMBOL": price_number, ...}', search=True)
        return {s: float(reply[s]) for s in symbols if reply.get(s)}
    except Exception as e:  # noqa: BLE001
        log(f"search price fallback failed ({e})")
        return {}


def baseline_band(symbol, session, tz):
    """10th-90th percentile of this ETF's past 12-hour log returns for the same session type:
    AM = 6 AM -> 6 PM, PM = 6 PM -> next trading day's 6 AM. About 80% of past moves fell inside."""
    try:
        import yfinance as yf
        h = yf.Ticker(symbol).history(period="180d", interval="1h", prepost=True)
        h.index = h.index.tz_convert(tz)
        am = {d.date(): float(v) for d, v in h[h.index.hour == 5]["Close"].items()}   # closes at 6 AM
        pm = {d.date(): float(v) for d, v in h[h.index.hour == 17]["Close"].items()}  # closes at 6 PM
        days = sorted(set(am) | set(pm))
        rets = []
        for i, d in enumerate(days):
            if session == "AM" and d in am and d in pm:
                rets.append(math.log(pm[d] / am[d]))
            if session == "PM" and d in pm and i + 1 < len(days) and days[i + 1] in am:
                rets.append(math.log(am[days[i + 1]] / pm[d]))
        if len(rets) >= 30:
            rets.sort()
            q = lambda p: rets[int(p * (len(rets) - 1))]  # noqa: E731
            return q(0.10), q(0.90), len(rets)
        log(f"{symbol}: only {len(rets)} past sessions; using default band")
    except Exception as e:  # noqa: BLE001
        log(f"{symbol}: baseline failed ({e}); using default band")
    return ((-0.05, 0.05, 0) if session == "AM" else (-0.03, 0.03, 0))


def proxy_move(proxy, now):
    """Last price and 12-hour % change of an instrument that trades overnight (futures, crypto)."""
    if not proxy:
        return None
    try:
        import yfinance as yf
        h = yf.Ticker(proxy).history(period="5d", interval="1h")
        if h is None or h.empty:
            return None
        h.index = h.index.tz_convert(now.tzinfo)
        last = float(h["Close"].iloc[-1])
        before = h[h.index <= now - timedelta(hours=12)]
        if before.empty:
            return {"symbol": proxy, "last": round(last, 4)}
        ref = float(before["Close"].iloc[-1])
        return {"symbol": proxy, "last": round(last, 4), "change_12h_pct": round((last / ref - 1) * 100, 2)}
    except Exception as e:  # noqa: BLE001
        log(f"proxy {proxy} failed ({e})")
        return None
