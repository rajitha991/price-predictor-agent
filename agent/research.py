"""Steps 2 (news) and 3 (sentiment). One Google-Search-grounded Gemini call per research
group covers both steps, keeping the agent well inside the free daily quota."""
import json
from datetime import timedelta

import requests

from .log import log


def finnhub_headlines(strategy, gcfg, now, key):
    """Recent headlines: company news for the group's news tickers + general market feeds."""
    if not key:
        return []
    since = (now - timedelta(hours=12)).timestamp()
    frm, to = (now - timedelta(days=1)).date().isoformat(), now.date().isoformat()
    out = []
    for t in strategy.get("news_tickers", [])[:6]:
        try:
            items = requests.get("https://finnhub.io/api/v1/company-news", timeout=20,
                                 params={"symbol": t, "from": frm, "to": to, "token": key}).json()
            out += [f"{t}: {i['headline']}" for i in items if i.get("datetime", 0) >= since][:4]
        except Exception as e:  # noqa: BLE001
            log(f"Finnhub news {t} failed ({e})")
    for cat in gcfg.get("finnhub_categories", []):
        try:
            items = requests.get("https://finnhub.io/api/v1/news", timeout=20,
                                 params={"category": cat, "token": key}).json()
            out += [f"[{cat}] {i['headline']}" for i in items if i.get("datetime", 0) >= since][:10]
        except Exception as e:  # noqa: BLE001
            log(f"Finnhub {cat} feed failed ({e})")
    return out[:40]


def alpha_vantage_score(gcfg, key):
    """Average Alpha Vantage news-sentiment score for the group's filter (or None)."""
    av = gcfg.get("alpha_vantage") or {}
    if not key or not (av.get("tickers") or av.get("topics")):
        return None
    params = {"function": "NEWS_SENTIMENT", "sort": "LATEST", "limit": 50, "apikey": key}
    params.update({k: v for k, v in av.items() if k in ("tickers", "topics") and v})
    try:
        d = requests.get("https://www.alphavantage.co/query", params=params, timeout=30).json()
        scores = [float(a["overall_sentiment_score"]) for a in d.get("feed", [])]
        return round(sum(scores) / len(scores), 3) if scores else None
    except Exception as e:  # noqa: BLE001
        log(f"Alpha Vantage failed ({e})")
        return None


def research_group(llm, group, strategy, members, session, now, headlines, av_score):
    """Return {"news": {...}, "sentiment": {...}} for one research group."""
    etfs = "; ".join(f"{m['symbol']} ({m['description']})" for m in members)
    prompt = f"""It is {now:%A %Y-%m-%d %H:%M} US Eastern. You are the research analyst for a
{'6 AM -> 6 PM' if session == 'AM' else '6 PM -> next 6 AM'} price forecast of these ETFs: {etfs}.
Use Google Search. Do two separate pieces of research about the "{group}" theme:

STEP 2 - NEWS
 A) news published in the PAST 12 hours that affects this theme;
 B) events SCHEDULED in the NEXT 12 hours (data releases, earnings, policy deadlines, speeches).
 Focus areas: {json.dumps(strategy['news_focus'])}
 Companies to watch: {', '.join(strategy.get('news_tickers', [])) or 'n/a'}
 Rules: {strategy['news_rules']}
 Headlines already collected from a news API (may be partly irrelevant): {json.dumps(headlines)}

STEP 3 - SENTIMENT
 Gauge market sentiment for this theme over the past 12 hours and the outlook for the next 12 hours.
 Sources to check: {json.dumps(strategy['sentiment_sources'])}
 Rules: {strategy['sentiment_rules']}
 Alpha Vantage average news-sentiment score (-1..1, may be null): {av_score}

Scores are for the UNDERLYING theme (e.g. chip stocks, gas prices), not for any inverse ETF.
Reply with JSON only:
{{"news": {{"past_12h": ["..."], "next_12h_scheduled": ["..."],
           "score": number -1 (very bearish) to 1 (very bullish), "summary": "two sentences"}},
  "sentiment": {{"readings": ["indicator: value and direction"],
                "score": number -1 (risk-off) to 1 (risk-on), "summary": "two sentences"}}}}"""
    result = llm.ask_json(prompt, search=True)
    result.setdefault("news", {})
    result.setdefault("sentiment", {})
    return result
