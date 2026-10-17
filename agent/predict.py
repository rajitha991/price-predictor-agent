"""Step 4: one reasoning call predicts every ETF. The statistical band is the anchor; the AI
may shift its centre and scale its width only within the caps in the group's strategy."""
import json
import math

from .log import log


def build_item(t, price, band, cal, research, proxy, stats):
    lo, hi, n = band
    m = cal["width_multiplier"]
    lo, hi = lo * m, hi * m
    half = (hi - lo) / 2
    return {"symbol": t["symbol"], "description": t["description"], "price": price,
            "band": (lo, hi), "half": half, "cap": cal["llm_shift_cap"] * half, "history_n": n,
            "research": research, "proxy": proxy, "stats": stats}


def predict_all(llm, items, window, market_note=""):
    """window: human-readable forecast horizon, e.g. 'Thu 20:20 -> Fri 08:20'."""
    lines = []
    for it in items:
        lines.append({
            "etf": it["symbol"], "what_it_tracks": it["description"], "price_now": round(it["price"], 4),
            "price_as_of": it.get("price_as_of", ""),
            "baseline_log_return_band": [round(it["band"][0], 4), round(it["band"][1], 4)],
            "allowed_shift": [round(-it["cap"], 4), round(it["cap"], 4)],
            "overnight_proxy": it["proxy"],
            "news": (it["research"] or {}).get("news"),
            "sentiment": (it["research"] or {}).get("sentiment"),
            "recent_hit_rate": it["stats"]["hit_rate"],
        })
    prompt = f"""You forecast ETF prices from now until the target time ({window}, US Eastern).
{market_note}
For each ETF you get its latest price (and when it traded), a statistical baseline band of log returns
over comparable periods
(about 80% of past moves fell inside it), the shift you are allowed to apply, the move of an
instrument that trades overnight, and news/sentiment research about its underlying theme.
News and sentiment scores describe the UNDERLYING, so an inverse ETF (e.g. a -3x bear fund)
moves the opposite way. Leveraged pairs on the same index must get opposite directions.

Decide for each ETF:
 - shift: log-return shift of the band centre, inside allowed_shift
 - width_factor: 0.7 (strong agreement, quiet calendar) to 1.4 (big scheduled catalyst)
 - direction: "up" or "down"; confidence: 0-1
 - reasoning: at most three sentences naming the specific news/sentiment that drove it

ETFs:
{json.dumps(lines, indent=1)}

Reply with JSON only: {{"ETF_SYMBOL": {{"shift": n, "width_factor": n, "direction": "up|down",
"confidence": n, "reasoning": "..."}}, ...}}"""
    error = ""
    try:
        answer = llm.ask_json(prompt)
    except Exception as e:  # noqa: BLE001
        error = f"AI prediction step failed ({str(e)[:200]}) - every ETF uses its statistical band only"
        log(error)
        answer = {}
    missing = [it["symbol"] for it in items if not answer.get(it["symbol"])]
    if answer and missing:
        error = f"AI gave no prediction for {', '.join(missing)} - statistical band used for those"
    out = {}
    for it in items:
        a = answer.get(it["symbol"]) or {}
        shift = max(-it["cap"], min(it["cap"], float(a.get("shift", 0) or 0)))
        wf = max(0.7, min(1.4, float(a.get("width_factor", 1) or 1)))
        centre = (it["band"][0] + it["band"][1]) / 2 + shift
        p = it["price"]
        mid = p * math.exp(centre)
        # the logged direction always matches the predicted move (mid vs price), which is what
        # the Expected move column shows and what direction accuracy is scored on
        direction = "up" if mid > p else "down" if mid < p else (a.get("direction") or "up")
        out[it["symbol"]] = {
            "low": p * math.exp(centre - it["half"] * wf), "high": p * math.exp(centre + it["half"] * wf),
            "mid": mid, "direction": direction,
            "confidence": max(0.0, min(1.0, float(a.get("confidence", 0.5) or 0.5))),
            "reasoning": a.get("reasoning") or "AI step unavailable - statistical band only.",
        }
    return out, error
