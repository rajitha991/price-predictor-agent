"""Steps 2 (news) and 3 (sentiment).

The agent gathers evidence itself from free sources, then one Gemini call per research
group analyses it:

  News (step 2)                          Sentiment (step 3)
  - Google News RSS search queries       - market indicators from Yahoo Finance
  - Finnhub company + market news          (futures, indices, VIX, FX, yields, peers):
  - Alpha Vantage news headlines           last price, 12 h and 24 h change
  - economic calendar (past/next 12 h)   - Alpha Vantage average news-sentiment score
  - earnings calendar (next 24 h)        - Crypto Fear & Greed index (optional extra)

Which queries, companies and indicators are fetched is part of the group's strategy, so
self-improvement changes what the agent actually looks at.
"""
import json
import xml.etree.ElementTree as ET
from datetime import datetime, timedelta
from email.utils import parsedate_to_datetime
from urllib.parse import quote_plus

import requests

from .log import log

UA = {"User-Agent": "Mozilla/5.0 (price-predictor-agent; personal research)"}
_cache = {}


def _get_json(url, params=None, timeout=25):
    r = requests.get(url, params=params, headers=UA, timeout=timeout)
    r.raise_for_status()
    return r.json()


# ---------------------------------------------------------------- news sources
def google_news(queries, now, hours=12, per_query=8):
    """Recent headlines from Google News RSS (free, no key), from the last `hours` hours."""
    out, seen = [], set()
    cutoff = now - timedelta(hours=hours)
    when = "1d" if hours <= 24 else f"{min(7, -(-hours // 24))}d"
    for q in queries[:6]:
        url = (f"https://news.google.com/rss/search?q={quote_plus(q + ' when:' + when)}"
               "&hl=en-US&gl=US&ceid=US:en")
        try:
            r = requests.get(url, headers=UA, timeout=25)
            r.raise_for_status()
            items = ET.fromstring(r.content).findall("./channel/item")
        except Exception as e:  # noqa: BLE001
            log(f"Google News '{q}' failed ({e})")
            continue
        n = 0
        for it in items:
            title = (it.findtext("title") or "").strip()
            try:
                pub = parsedate_to_datetime(it.findtext("pubDate")).astimezone(now.tzinfo)
            except Exception:  # noqa: BLE001
                continue
            if pub < cutoff or title.lower() in seen:
                continue
            seen.add(title.lower())
            out.append(f"{pub:%a %H:%M} | {title}")
            n += 1
            if n >= per_query:
                break
    return out


def finnhub_news(tickers, categories, now, key, hours=12):
    if not key:
        return []
    since = (now - timedelta(hours=hours)).timestamp()
    frm, to = (now - timedelta(hours=hours + 24)).date().isoformat(), now.date().isoformat()
    out = []
    for t in tickers[:6]:
        try:
            items = _get_json("https://finnhub.io/api/v1/company-news",
                              {"symbol": t, "from": frm, "to": to, "token": key})
            out += [f"{t}: {i['headline']}" for i in items if i.get("datetime", 0) >= since][:4]
        except Exception as e:  # noqa: BLE001
            log(f"Finnhub news {t} failed ({e})")
    for cat in categories:
        try:
            items = _get_json("https://finnhub.io/api/v1/news", {"category": cat, "token": key})
            out += [f"[{cat}] {i['headline']}" for i in items if i.get("datetime", 0) >= since][:10]
        except Exception as e:  # noqa: BLE001
            log(f"Finnhub {cat} feed failed ({e})")
    return out


def alpha_vantage(gcfg, key):
    """(average sentiment score, top headlines) for the group's Alpha Vantage filter."""
    av = gcfg.get("alpha_vantage") or {}
    if not key or not (av.get("tickers") or av.get("topics")) or _cache.get("av_premium"):
        return None, []
    params = {"function": "NEWS_SENTIMENT", "sort": "LATEST", "limit": 50, "apikey": key}
    params.update({k: v for k, v in av.items() if k in ("tickers", "topics") and v})
    try:
        d = _get_json("https://www.alphavantage.co/query", params, timeout=30)
        feed = d.get("feed", [])
        if not feed and (d.get("Note") or d.get("Information")):
            msg = d.get("Note") or d.get("Information")
            log(f"Alpha Vantage: {msg[:120]}")
            if "premium" in msg.lower():
                _cache["av_premium"] = True  # free key can't use this feed: stop asking this run
        scores = [float(a["overall_sentiment_score"]) for a in feed if a.get("overall_sentiment_score") is not None]
        heads = [f"{a.get('title', '')} ({a.get('overall_sentiment_label', '')})" for a in feed[:8]]
        return (round(sum(scores) / len(scores), 3) if scores else None), heads
    except Exception as e:  # noqa: BLE001
        log(f"Alpha Vantage failed ({e})")
        return None, []


def economic_calendar(now, back_hours=12, ahead_hours=12):
    """US/major economic events from `back_hours` ago to `ahead_hours` ahead (Forex Factory weekly feed)."""
    if "econ" not in _cache:
        try:
            _cache["econ"] = _get_json("https://nfs.faireconomy.media/ff_calendar_thisweek.json")
        except Exception as e:  # noqa: BLE001
            log(f"economic calendar failed ({e})")
            _cache["econ"] = []
    out = []
    for ev in _cache["econ"]:
        if ev.get("impact") not in ("High", "Medium") or ev.get("country") not in ("USD", "CNY", "EUR", "JPY"):
            continue
        try:
            when = datetime.fromisoformat(ev["date"]).astimezone(now.tzinfo)
        except Exception:  # noqa: BLE001
            continue
        if now - timedelta(hours=back_hours) <= when <= now + timedelta(hours=ahead_hours):
            tag = "PAST" if when <= now else "NEXT"
            out.append(f"{tag} {when:%a %H:%M} {ev['country']} {ev.get('title')} [{ev.get('impact')}] "
                       f"forecast={ev.get('forecast') or '-'} previous={ev.get('previous') or '-'}")
    return out


def earnings_calendar(tickers, now, key, until=None):
    """Earnings for the group's companies from now until `until` (default 24 h ahead) (Finnhub)."""
    if not key or not tickers:
        return []
    if "earn" not in _cache:
        try:
            d = _get_json("https://finnhub.io/api/v1/calendar/earnings",
                          {"from": now.date().isoformat(),
                           "to": (until or now + timedelta(days=1)).date().isoformat(), "token": key})
            _cache["earn"] = d.get("earningsCalendar", [])
        except Exception as e:  # noqa: BLE001
            log(f"earnings calendar failed ({e})")
            _cache["earn"] = []
    want = {t.upper() for t in tickers}
    hours = {"bmo": "before open", "amc": "after close", "dmh": "during market"}
    return [f"{e['date']} {e['symbol']} {hours.get(e.get('hour'), e.get('hour') or '')} "
            f"EPS est {e.get('epsEstimate')}" for e in _cache["earn"] if e.get("symbol") in want]


def crypto_fear_greed():
    try:
        d = _get_json("https://api.alternative.me/fng/", {"limit": 2})["data"]
        return f"Crypto Fear & Greed: {d[0]['value']} ({d[0]['value_classification']}), previous day {d[1]['value']}"
    except Exception as e:  # noqa: BLE001
        log(f"fear & greed failed ({e})")
        return None


# ---------------------------------------------------------------- market indicators
def market_snapshot(symbols, now):
    """Last price and 12 h / 24 h % change for each Yahoo symbol (cached for the run)."""
    out = {}
    try:
        import yfinance as yf
    except Exception as e:  # noqa: BLE001
        log(f"yfinance unavailable ({e})")
        return out
    for sym in symbols[:12]:
        key = ("snap", sym)
        if key not in _cache:
            _cache[key] = None
            try:
                h = yf.Ticker(sym).history(period="5d", interval="1h", prepost=True)
                if h is not None and not h.empty:
                    h.index = h.index.tz_convert(now.tzinfo)
                    last = float(h["Close"].iloc[-1])
                    snap = {"last": round(last, 4), "as_of": f"{h.index[-1]:%a %H:%M}"}
                    for hrs in (12, 24, 72):
                        before = h[h.index <= now - timedelta(hours=hrs)]
                        if not before.empty:
                            snap[f"chg_{hrs}h_pct"] = round((last / float(before['Close'].iloc[-1]) - 1) * 100, 2)
                    _cache[key] = snap
            except Exception as e:  # noqa: BLE001
                log(f"indicator {sym} failed ({e})")
        if _cache[key]:
            out[sym] = _cache[key]
    return out


def reset_cache():
    _cache.clear()


# ---------------------------------------------------------------- gather + analyse
def gather(strategy, gcfg, now, finnhub_key, av_key, lookback_hours=12, target=None):
    """lookback_hours: how far back news is collected (longer after a weekend or holiday, back
    to the last market close). target: the forecast time; scheduled events up to it are included."""
    target = target or now + timedelta(hours=12)
    ahead = max(12, (target - now).total_seconds() / 3600)
    av_score, av_heads = alpha_vantage(gcfg, av_key)
    evidence = {
        "headlines_google_news": google_news(strategy.get("news_queries", []), now, hours=lookback_hours),
        "headlines_finnhub": finnhub_news(strategy.get("news_tickers", []),
                                          gcfg.get("finnhub_categories", []), now, finnhub_key, hours=lookback_hours),
        "headlines_alpha_vantage": av_heads,
        "economic_calendar_recent_and_upcoming": economic_calendar(now, lookback_hours, ahead),
        "earnings_until_target": earnings_calendar(strategy.get("news_tickers", []), now, finnhub_key, target),
        "market_indicators": market_snapshot(strategy.get("market_indicators", []), now),
        "alpha_vantage_avg_sentiment": av_score,
    }
    if "crypto_fear_greed" in (gcfg.get("extras") or []):
        evidence["crypto_fear_greed"] = crypto_fear_greed()
    counts = {k: (len(v) if isinstance(v, (list, dict)) else (0 if v is None else 1)) for k, v in evidence.items()}
    log(f"{strategy['group']}: evidence {counts}")
    return evidence, counts


def research_group(llm, group, strategy, members, window, now, evidence, lookback_hours=12, market_note=""):
    """Return {"news": {...}, "sentiment": {...}} for one research group."""
    etfs = "; ".join(f"{m['symbol']} ({m['description']})" for m in members)
    since = f"the past {round(lookback_hours)} hours"
    prompt = f"""It is {now:%A %Y-%m-%d %H:%M} US Eastern. You are the research analyst for a
price forecast ({window} US Eastern) of these ETFs: {etfs}.
{market_note}
Theme: "{group}". Use ONLY the evidence below (gathered in the last few minutes); do not invent
facts or prices. If evidence is thin, say so and keep scores near 0.

EVIDENCE
{json.dumps(evidence, indent=1)[:20000]}

STEP 2 - NEWS: summarise what in {since} matters for this theme (include weekend/holiday world
events while the market was closed), and what is SCHEDULED before the forecast time
(economic calendar, earnings). Focus areas: {json.dumps(strategy.get('news_focus', []))}
Rules: {strategy.get('news_rules', '')}

STEP 3 - SENTIMENT: judge market sentiment from the market indicators (12 h / 24 h / 72 h changes;
futures and crypto keep trading when ETFs don't), sentiment scores and the tone of headlines,
over {since} and the outlook until the forecast time.
Rules: {strategy.get('sentiment_rules', '')}

Scores are for the UNDERLYING theme (e.g. chip stocks, gas prices), not for any inverse ETF.
Reply with JSON only:
{{"news": {{"recent": ["..."], "scheduled_before_target": ["..."],
           "score": number -1 (very bearish) to 1 (very bullish), "summary": "two sentences"}},
  "sentiment": {{"readings": ["indicator: value and direction"],
                "score": number -1 (risk-off) to 1 (risk-on), "summary": "two sentences"}},
  "evidence_quality": "good | thin | poor"}}"""
    result = llm.ask_json(prompt, search=True)  # search is used only if grounding is enabled in config
    result.setdefault("news", {})
    result.setdefault("sentiment", {})
    return result
