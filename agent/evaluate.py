"""Step 0: score previous predictions, compute rolling accuracy, and rewrite the research
strategy (steps 2 and 3) of any group whose ETFs fall below the accuracy target."""
import json
from datetime import timedelta

from .log import log
from .store import parse_time


def accuracy_score(entry, mid, actual):
    """0-100% accuracy of one prediction, in two steps:
    1. Direction: the predicted move is mid - entry (the 'Expected move' in the email). If the
       actual move went the other way (or didn't move), the score is 0.
    2. Amount (only when the direction was right): smaller move / larger move, so 100 = the
       move was exactly as big as predicted, 50 = half or double the predicted move.
    Returns (direction_ok, score)."""
    predicted, moved = mid - entry, actual - entry
    if predicted == 0:
        return moved == 0, (100.0 if moved == 0 else 0.0)
    if moved == 0 or (predicted > 0) != (moved > 0):
        return False, 0.0
    a, p = abs(moved), abs(predicted)
    return True, round(100.0 * min(a, p) / max(a, p), 1)


def score_row(r):
    """(Re)compute direction_ok, score and the two move percentages for a scored row."""
    entry, mid, actual = float(r["price"]), float(r["mid"]), float(r["actual"])
    ok, score = accuracy_score(entry, mid, actual)
    r["direction_ok"] = "1" if ok else "0"
    r["score"] = f"{score:.1f}"
    r["predicted_move_pct"] = f"{(mid / entry - 1) * 100:+.2f}"
    r["actual_move_pct"] = f"{(actual / entry - 1) * 100:+.2f}"
    return r


def rescore_all(rows):
    """Apply the current scoring rules to every scored prediction (keeps history comparable)."""
    for r in rows:
        if r.get("status") == "validated" and r.get("actual"):
            score_row(r)


def validate(rows, symbol, now, price_lookup):
    """Score every open prediction for this ETF whose target time has passed, against the
    price AT the target time (price_lookup(target) -> (price, time) or None).
    Returns the scored rows (oldest first)."""
    scored = []
    for r in rows:
        if r.get("ticker") != symbol or r.get("status") != "open":
            continue
        target = parse_time(r["target_time"])
        if now < target:
            continue  # not due yet
        found = price_lookup(target)
        if not found:
            if now - target > timedelta(days=4):
                r["status"] = "expired"  # no price history around the target time
            continue
        price, when = found
        low, high, mid, prev = (float(r[k]) for k in ("low", "high", "mid", "price"))
        r["actual"] = f"{price:.2f}"
        r["actual_time"] = when.isoformat(timespec="minutes")
        r["hit"] = "1" if low <= price <= high else "0"
        r["error_pct"] = f"{(price - mid) / mid * 100:.2f}"
        score_row(r)
        r["status"] = "validated"
        r["validated_at"] = now.isoformat(timespec="minutes")
        scored.append(r)
        log(f"{symbol}: scored {r['slot_id']} range {low:.2f}-{high:.2f} actual {price:.2f} "
            f"at {when:%a %H:%M}: direction {'right' if r['direction_ok'] == '1' else 'WRONG'}, "
            f"score {r['score']}% (predicted {r['predicted_move_pct']}%, actual {r['actual_move_pct']}%), "
            f"range {'HIT' if r['hit'] == '1' else 'MISS'}")
    return scored


def accuracy(rows, symbol, window):
    """Rolling stats for one ETF: hit rate, count, avg width (% of price), direction accuracy."""
    done = [r for r in rows if r.get("ticker") == symbol and r.get("status") == "validated"][-window:]
    if not done:
        return {"hit_rate": None, "n": 0, "avg_width_pct": None, "direction_rate": None, "avg_score": None}
    n = len(done)
    scores = [float(score_row(dict(r))["score"]) for r in done]
    return {
        "avg_score": sum(scores) / n,
        "hit_rate": sum(int(r["hit"]) for r in done) / n,
        "n": n,
        "avg_width_pct": sum((float(r["high"]) - float(r["low"])) / float(r["price"]) for r in done) / n * 100,
        "direction_rate": sum(int(score_row(dict(r))["direction_ok"]) for r in done) / n,
    }


def improve_strategy(llm, strategy, rows, members, stats, target, window, now):
    """Ask Gemini to diagnose the misses and rewrite this group's research strategy."""
    symbols = [m["symbol"] for m in members]
    recent = [r for r in rows if r.get("ticker") in symbols and r.get("status") == "validated"]
    misses = [{k: r[k] for k in ("ticker", "slot_id", "price", "low", "high", "actual", "news_score",
                                  "sentiment_score", "news_summary", "sentiment_summary", "reasoning")}
              for r in recent[-window * len(symbols):] if r["hit"] == "0"]
    editable = {k: v for k, v in strategy.items() if k not in ("changelog", "seed_hash", "group", "version")}
    prompt = f"""You tune the research strategy behind a 12-hour ETF price-range predictor.
Theme: {strategy['group']}. ETFs: {json.dumps([{m['symbol']: m['description']} for m in members])}
Rolling accuracy per ETF (target {target:.0%}): {json.dumps(stats)}

Current strategy:
{json.dumps(editable, indent=1)}

Predictions that MISSED (actual price outside the predicted range):
{json.dumps(misses, indent=1)[:14000]}

Diagnose why the NEWS research (step 2) and the SENTIMENT research (step 3) missed these moves:
wrong news searches, missing companies, missing market indicators, missed scheduled events,
wrong weighting, timing assumptions. Then return the improved strategy.
What each key controls:
- news_queries: Google News searches run every time (max 6, short and specific)
- news_tickers: companies whose news and earnings dates are pulled (max 10, US tickers)
- market_indicators: Yahoo Finance symbols whose 12 h / 24 h moves are measured
  (max 12; e.g. NQ=F, ES=F, ^VIX, ^SOX, NG=F, TTF=F, SI=F, GC=F, DX-Y.NYB, ^TNX, BTC-USD, 2330.TW)
- news_focus, news_rules, sentiment_rules: guidance for the analyst
Rules:
- Return the same keys: news_queries, news_tickers, market_indicators, news_focus, news_rules,
  sentiment_rules, calibration.
- calibration has one entry per ETF with width_multiplier (0.8-2.0) and llm_shift_cap (0.2-0.8).
  Raise width_multiplier only if the misses look like genuine volatility, not bad research.
  Never widen just to score more hits.
- Add "change_note": one or two sentences on what you changed and why.
Reply with JSON only."""
    new = llm.ask_json(prompt)
    note = str(new.pop("change_note", "strategy updated"))[:400]
    limits = {"news_queries": 6, "news_tickers": 10, "market_indicators": 12, "news_focus": 8}
    for key in ("news_queries", "news_tickers", "market_indicators", "news_focus", "news_rules", "sentiment_rules"):
        value = new.get(key)
        if not value:
            continue
        if key in limits:
            if not isinstance(value, list):
                continue
            value = [str(v).strip() for v in value if str(v).strip()][:limits[key]]
        strategy[key] = value
    for sym, cal in (new.get("calibration") or {}).items():
        if sym in strategy["calibration"] and isinstance(cal, dict):
            c = strategy["calibration"][sym]
            c["width_multiplier"] = min(2.0, max(0.8, float(cal.get("width_multiplier", c["width_multiplier"]))))
            c["llm_shift_cap"] = min(0.8, max(0.2, float(cal.get("llm_shift_cap", c["llm_shift_cap"]))))
    strategy["version"] += 1
    strategy["changelog"] = (strategy.get("changelog", []) + [{
        "version": strategy["version"], "date": now.isoformat(timespec="minutes"),
        "accuracy_before": {s: (None if v["hit_rate"] is None else round(v["hit_rate"], 3)) for s, v in stats.items()},
        "note": note}])[-30:]
    log(f"{strategy['group']}: strategy -> v{strategy['version']}: {note}")
    return note
