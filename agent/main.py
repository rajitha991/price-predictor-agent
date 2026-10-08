"""Orchestrates one run of the price predictor agent.

  gate -> 1 prices -> 0 validate + accuracy -> self-improve (if needed)
       -> 2+3 research per group -> 4 predict -> log -> email
"""
import os
import sys
import time
import traceback
from datetime import datetime, timedelta
from zoneinfo import ZoneInfo

from . import evaluate, market, predict, report, research, store
from .config import load_config, load_env_file, secret
from .llm import LLM
from .log import log


def _in_window(now, window):
    start, end = (datetime.strptime(t, "%H:%M").time() for t in window)
    return start <= now.time() <= end


def _session(now, cfg, force):
    if _in_window(now, cfg["schedule"]["am_window"]):
        return "AM"
    if _in_window(now, cfg["schedule"]["pm_window"]):
        return "PM"
    if force:
        return "AM" if now.hour < 12 else "PM"
    return None


def _target_time(now, session):
    target = now + timedelta(hours=12)
    if session == "PM" and now.weekday() == 4:
        target += timedelta(days=2)  # Friday 6 PM -> Monday 6 AM
    return target


def run(cfg, now, force=False):
    started = time.time()
    tz = ZoneInfo(cfg["timezone"])
    if now.weekday() >= 5 and not force:
        log("Weekend - nothing to do")
        return None
    session = _session(now, cfg, force)
    if not session:
        log("Outside the 6 AM / 6 PM windows - exiting")
        return None

    slot_id = f"{now:%Y-%m-%d}-{session}" + ("-test" if force else "")
    session_label = f"{now:%a %b} {now.day} {'6 AM' if session == 'AM' else '6 PM'} run" + (" (TEST)" if force else "")
    rows = store.load_rows()
    done = {r["ticker"] for r in rows if r["slot_id"] == slot_id}
    tickers = [t for t in cfg["tickers"] if force or t["symbol"] not in done]
    if not tickers:
        log(f"{slot_id} already done for all ETFs - exiting")
        return None

    acc_cfg = cfg["accuracy"]
    research.reset_cache()
    llm = LLM(cfg)
    if not llm.gemini_key:
        log("GEMINI_API_KEY is not set yet - skipping this run (see README, 'Keys and secrets')")
        return None
    finnhub_key, av_key = secret("FINNHUB_API_KEY"), secret("ALPHAVANTAGE_API_KEY")
    errors, notes = [], []

    # ---- Step 1: prices
    prices = {}
    for t in tickers:
        got = market.latest_price(t["symbol"], tz, finnhub_key)
        if got:
            prices[t["symbol"]] = got
    missing = [t["symbol"] for t in tickers if t["symbol"] not in prices]
    for sym, p in market.search_prices(llm, missing, now).items():
        prices[sym] = (p, now, "web-search")

    items = []  # one entry per ETF for the report
    active = []
    for t in tickers:
        sym = t["symbol"]
        entry = {"symbol": sym, "price": None, "price_source": "", "previous": None, "current": None}
        items.append(entry)
        if sym not in prices:
            entry["skip_reason"] = "No price available from any source."
            errors.append(f"{sym}: no price available")
            continue
        price, ts, src = prices[sym]
        entry.update(price=price, price_source=f"{src}, {ts:%H:%M} ET")
        if now - ts > timedelta(minutes=acc_cfg["stale_minutes"]) and not force:
            entry["skip_reason"] = f"Last trade {ts:%a %H:%M} is stale - market closed (holiday?)."
            log(f"{sym}: {entry['skip_reason']}")
            continue
        # ---- Step 0: validate the previous prediction
        if not force:
            entry["previous"] = evaluate.validate(rows, sym, price, now)
        entry["stats"] = evaluate.accuracy(rows, sym, acc_cfg["rolling_window"])
        active.append((t, entry))

    if not active:
        log("No ETF is tradable right now - nothing predicted")
        store.save_rows(rows)
        return None

    # ---- Self-improvement + Steps 2 & 3, per research group
    groups = {}
    for t, entry in active:
        groups.setdefault(t["group"], []).append((t, entry))
    research_by_group, strategies = {}, {}
    for group, members in groups.items():
        gcfg = cfg["groups"][group]
        all_syms = [x["symbol"] for x in cfg["tickers"] if x["group"] == group]
        strat = store.load_strategy(group, gcfg, all_syms, now)
        stats = {t["symbol"]: e["stats"] for t, e in members}
        below = [s for s, v in stats.items() if v["n"] >= acc_cfg["min_validated"]
                 and v["hit_rate"] < acc_cfg["target"]]
        if below and not force:
            try:
                note = evaluate.improve_strategy(llm, strat, rows, [t for t, _ in members], stats,
                                                 acc_cfg["target"], acc_cfg["rolling_window"], now)
                notes.append(f"{group} (v{strat['version']}, below target: {', '.join(below)}): {note}")
            except Exception as e:  # noqa: BLE001
                errors.append(f"{group}: strategy update failed ({str(e)[:150]})")
        strategies[group] = strat
        evidence, counts = research.gather(strat, gcfg, now, finnhub_key, av_key)
        if not any(counts[k] for k in counts if k.startswith("headlines")):
            errors.append(f"{group}: no headlines could be fetched this run")
        try:
            research_by_group[group] = research.research_group(
                llm, group, strat, [t for t, _ in members], session, now, evidence)
        except Exception as e:  # noqa: BLE001
            errors.append(f"{group}: AI research failed ({str(e)[:300]}) - statistical band only")
            research_by_group[group] = None

    # ---- Step 4: predict all ETFs in one call
    pred_items = []
    for t, entry in active:
        strat = strategies[t["group"]]
        band = market.baseline_band(t["symbol"], session, tz)
        proxy = market.proxy_move(t.get("overnight_proxy"), now)
        pred_items.append(predict.build_item(t, entry["price"], band, strat["calibration"][t["symbol"]],
                                             research_by_group.get(t["group"]), proxy, entry["stats"]))
    preds = predict.predict_all(llm, pred_items, session)

    target = _target_time(now, session).isoformat(timespec="minutes")
    for t, entry in active:
        sym, p, res = t["symbol"], preds[t["symbol"]], research_by_group.get(t["group"]) or {}
        row = {
            "slot_id": slot_id, "ticker": sym, "created_at": now.isoformat(timespec="minutes"),
            "session": session, "target_time": target, "price": f"{entry['price']:.2f}",
            "price_source": entry["price_source"].split(",")[0],
            "low": f"{p['low']:.2f}", "high": f"{p['high']:.2f}", "mid": f"{p['mid']:.2f}",
            "direction": p["direction"], "confidence": f"{p['confidence']:.2f}",
            "news_score": (res.get("news") or {}).get("score", ""),
            "sentiment_score": (res.get("sentiment") or {}).get("score", ""),
            "news_summary": (res.get("news") or {}).get("summary", ""),
            "sentiment_summary": (res.get("sentiment") or {}).get("summary", ""),
            "reasoning": p["reasoning"], "strategy_version": strategies[t["group"]]["version"],
            "status": "test" if force else "open",
        }
        rows.append(row)
        entry["current"] = row
        log(f"{sym}: {entry['price']:.2f} -> {row['low']} - {row['high']} ({row['direction']}, conf {row['confidence']})")

    store.save_rows(rows)
    for strat in strategies.values():
        store.save_strategy(strat)
    log(f"AI calls this run: {llm.calls}, answered by: {llm.used or 'none'}")
    if not llm.used:
        errors.append("No AI model answered this run - check GEMINI_API_KEY and llm.models in config.yaml")

    # ---- Last step: email
    run_info = {"slot_id": slot_id, "session_label": session_label, "items": items,
                "notes": notes, "errors": errors,
                "diagnostics": f"Run time {round(time.time() - started)}s; {llm.diagnostics()}"}
    subject, text, body_html = report.build_report(run_info)
    store.save_report(body_html)
    _github_summary(text)
    try:
        report.send_email(cfg, subject, text, body_html)
    except Exception as e:  # noqa: BLE001
        log(f"EMAIL FAILED: {e}")
    return run_info


def _github_summary(text):
    path = os.environ.get("GITHUB_STEP_SUMMARY")
    if path:
        with open(path, "a", encoding="utf-8") as f:
            f.write("```\n" + text + "\n```\n")


def main():
    load_env_file()
    cfg = load_config()
    force = os.environ.get("FORCE_RUN", "").strip().lower() in ("1", "true", "yes")
    now = datetime.now(ZoneInfo(cfg["timezone"]))
    try:
        run(cfg, now, force)
    except Exception:  # noqa: BLE001
        err = traceback.format_exc()
        log(err)
        report.send_failure(cfg, err[-3000:])
        sys.exit(1)


if __name__ == "__main__":
    main()
