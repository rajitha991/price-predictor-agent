"""Step 1 (prices) and the statistical baseline used by step 4."""
import math
from datetime import datetime, timedelta

import requests

from .log import log


def latest_price(symbol, tz, finnhub_key=""):
    """Latest trade including pre-market and after-hours.
    Returns (price, timestamp, source) or None."""
    try:
        import yfinance as yf
        bars = yf.Ticker(symbol).history(period="2d", interval="1m", prepost=True)
        if bars is not None and not bars.empty:
            ts = bars.index[-1].tz_convert(tz).to_pydatetime()
            return float(bars["Close"].iloc[-1]), ts, "yahoo-1m"
    except Exception as e:  # noqa: BLE001
        log(f"{symbol}: Yahoo price failed ({e})")
    if finnhub_key:
        try:
            q = requests.get("https://finnhub.io/api/v1/quote", timeout=20,
                             params={"symbol": symbol, "token": finnhub_key}).json()
            if q.get("c"):
                return float(q["c"]), datetime.fromtimestamp(q["t"], tz), "finnhub"
        except Exception as e:  # noqa: BLE001
            log(f"{symbol}: Finnhub price failed ({e})")
    return None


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
