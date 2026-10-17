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

from . import evaluate, market, predict, report, research, sessions, store
from .config import load_config, load_env_file, secret
from .llm import LLM
from .log import log


def _in_window(now, window):
    start, end = (datetime.strptime(t, "%H:%M").time() for t in window)
    return start <= now.time() <= end


def _session(now, cfg):
    if _in_window(now, cfg["schedule"]["am_window"]):
        return "AM"
    if _in_window(now, cfg["schedule"]["pm_window"]):
        return "PM"
    return None


def _band_type(now):
    """Which historical 12-hour pattern fits this start time: one that contains the regular
    session (AM type, like 6 AM -> 6 PM) or one that is mostly overnight (PM type)."""
    return "AM" if 4 <= now.hour < 16 else "PM"


def _clock(dt):
    return f"{dt:%a} {dt.hour % 12 or 12}:{dt:%M %p}"


def _previous_row(rows, sym, scored, created_before):
    """The prediction whose accuracy the email shows: one scored in this run if any, else the
    most recently scored one, else the latest prediction still waiting for its target time."""
    if scored:
        return scored[-1]
    earlier = [r for r in rows if r.get("ticker") == sym and r.get("created_at", "") < created_before]
    validated = [r for r in earlier if r.get("status") == "validated"]
    if validated:
        return validated[-1]
    pending = [r for r in earlier if r.get("status") in ("open", "expired")]
    return pending[-1] if pending else None


def run(cfg, now, mode="scheduled"):
    """mode = "scheduled" (the 6 AM / 6 PM runs: time-window and duplicate checks apply)
    or "adhoc" (a manual run at any time). Both run every day, weekends and market holidays
    included (schedule.run_on_closed_days): while the market is closed the forecast is for the
    price at the next session, using news gathered since the last close."""
    started = time.time()
    tz = ZoneInfo(cfg["timezone"])
    adhoc = mode == "adhoc"
    holidays = sessions.holidays_from(cfg)
    closed_days_ok = cfg["schedule"].get("run_on_closed_days", True)
    if adhoc:
        session = "ADHOC"
        slot_id = f"{now:%Y-%m-%d-%H%M}-ADHOC"
        session_label = f"{now:%a %b} {now.day} {now.hour % 12 or 12}:{now:%M %p} ad-hoc run"
    else:
        if not closed_days_ok and not sessions.is_trading_day(now.date(), holidays):
            log("Market closed today and run_on_closed_days is false - nothing to do")
            return None
        session = _session(now, cfg)
        if not session:
            log("Outside the 6 AM / 6 PM windows - exiting")
            return None
        slot_id = f"{now:%Y-%m-%d}-{session}"
        session_label = f"{now:%a %b} {now.day} {'6 AM' if session == 'AM' else '6 PM'} run"
    target_dt, target_moved = sessions.target_time(now, holidays)
    closed_today = sessions.closed_reason(now.date(), holidays)
    lookback = sessions.lookback_hours(now, holidays)
    if target_moved or closed_today:
        band_type = "PM"  # the move from the last trade to the next session (like 6 PM -> 6 AM)
    else:
        band_type = session if session in ("AM", "PM") else _band_type(now)
    window = f"{_clock(now)} -> {_clock(target_dt)}"
    market_note = ""
    if closed_today:
        market_note = (f"US markets are closed today ({closed_today}). ETF prices are the last trades before "
                       f"the close; the forecast is for the price at the next session, {_clock(target_dt)} ET, "
                       f"so it weighs everything that happens while the market is closed (news gathered "
                       f"over the last {round(lookback)} hours).")
    elif target_moved:
        why = sessions.closed_reason((now + timedelta(hours=12)).date(), holidays) or "night"
        market_note = (f"US markets close for the {why} before the forecast time, so the forecast is for "
                       f"the price at the next session, {_clock(target_dt)} ET - it weighs what could happen "
                       f"while the market is closed.")
    if market_note:
        window += " (next session)"

    rows = store.load_rows()
    done = {r["ticker"] for r in rows if r["slot_id"] == slot_id}
    tickers = [t for t in cfg["tickers"] if t["symbol"] not in done]
    if not tickers:
        log(f"{slot_id} already done for all ETFs - exiting")
        return None

    acc_cfg = cfg["accuracy"]
    research.reset_cache()
    market.reset_cache()
    llm = LLM(cfg)
    if not llm.gemini_key:
        log("GEMINI_API_KEY is not set yet - skipping this run (see README, 'Keys and secrets')")
        return None
    finnhub_key, av_key = secret("FINNHUB_API_KEY"), secret("ALPHAVANTAGE_API_KEY")
    errors, notes = [], []

    # ---- Step 0: score every prediction whose target time has passed (all ETFs in the log)
    evaluate.rescore_all(rows)  # keep older scores on the current scoring rules
    for sym in sorted({r["ticker"] for r in rows if r.get("status") == "open"}):
        evaluate.validate(rows, sym, now, lambda target, s=sym: market.price_at(s, target, now, tz))
    scored_now = {}
    for r in rows:
        if r.get("validated_at") == now.isoformat(timespec="minutes"):
            scored_now.setdefault(r["ticker"], []).append(r)

    # ---- Step 1: prices (latest trade from any session)
    items, active = [], []
    for t in tickers:
        sym = t["symbol"]
        entry = {"symbol": sym, "price": None, "price_source": "", "current": None,
                 "previous": _previous_row(rows, sym, scored_now.get(sym), now.isoformat(timespec="minutes")),
                 "stats": evaluate.accuracy(rows, sym, acc_cfg["rolling_window"])}
        items.append(entry)
        got = market.latest_price(sym, tz, finnhub_key)
        if not got:
            entry["skip_reason"] = "No price available from any source."
            errors.append(f"{sym}: no price available")
            continue
        price, ts, src = got
        entry.update(price=price, price_time=ts, price_source=f"{src}, {_clock(ts)} ET")
        if not closed_days_ok and not adhoc and now - ts > timedelta(minutes=acc_cfg["stale_minutes"]):
            entry["skip_reason"] = f"Last trade {_clock(ts)} is stale - market closed (holiday?)."
            log(f"{sym}: {entry['skip_reason']}")
            continue
        active.append((t, entry))

    if not active:
        log("No ETF could be predicted this run")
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
        # self-improvement is pegged to DIRECTION accuracy (share of correct up/down calls)
        below = [s for s, v in stats.items() if v["n"] >= acc_cfg["min_validated"]
                 and v["direction_rate"] < acc_cfg["direction_target"]]
        newly_scored = any(scored_now.get(t["symbol"]) for t, _ in members)
        reserve = 240  # seconds kept back so the prediction step always gets its turn
        last_rewrite = next((c.get("date") for c in reversed(strat.get("changelog", []))
                             if "accuracy_before" in c), None)
        rewrote_recently = bool(last_rewrite) and now - datetime.fromisoformat(last_rewrite) < timedelta(hours=20)
        # rewrite at most once a day, only when new scores arrived, and only with time to spare
        if below and newly_scored and not rewrote_recently and llm.remaining() > reserve + 300:
            try:
                note = evaluate.improve_strategy(llm, strat, rows, [t for t, _ in members], stats,
                                                 acc_cfg["direction_target"], acc_cfg["rolling_window"], now)
                rates = ", ".join(f"{s_} {stats[s_]['direction_rate']:.0%}" for s_ in below)
                notes.append(f"{group} strategy v{strat['version']} (direction right: {rates}; "
                             f"target {acc_cfg['direction_target']:.0%}): {note}")
            except Exception as e:  # noqa: BLE001
                errors.append(f"{group}: strategy update failed ({str(e)[:150]})")
        strategies[group] = strat
        evidence, counts = research.gather(strat, gcfg, now, finnhub_key, av_key,
                                           lookback_hours=lookback, target=target_dt)
        if not any(counts[k] for k in counts if k.startswith("headlines")):
            errors.append(f"{group}: no headlines could be fetched this run")
        if llm.remaining() < reserve + 60:
            errors.append(f"{group}: AI research skipped - run time budget nearly used up "
                          f"(AI answering slowly) - statistical band only")
            research_by_group[group] = None
            continue
        try:
            research_by_group[group] = research.research_group(
                llm, group, strat, [t for t, _ in members], window, now, evidence,
                lookback_hours=lookback, market_note=market_note)
        except Exception as e:  # noqa: BLE001
            errors.append(f"{group}: AI research failed ({str(e)[:300]}) - statistical band only")
            research_by_group[group] = None

    # ---- Step 4: predict all ETFs in one call
    pred_items = []
    for t, entry in active:
        strat = strategies[t["group"]]
        band = market.baseline_band(t["symbol"], band_type, tz)
        proxy = market.proxy_move(t.get("overnight_proxy"), now)
        item = predict.build_item(t, entry["price"], band, strat["calibration"][t["symbol"]],
                                  research_by_group.get(t["group"]), proxy, entry["stats"])
        item["price_as_of"] = entry["price_source"]
        pred_items.append(item)
    preds, pred_error = predict.predict_all(llm, pred_items, window, market_note)
    if pred_error:
        errors.append(pred_error)

    target = target_dt.isoformat(timespec="minutes")
    for t, entry in active:
        sym, p, res = t["symbol"], preds[t["symbol"]], research_by_group.get(t["group"]) or {}
        row = {
            "slot_id": slot_id, "ticker": sym, "created_at": now.isoformat(timespec="minutes"),
            "session": session, "target_time": target, "price": f"{entry['price']:.2f}",
            "price_source": entry["price_source"],
            "low": f"{p['low']:.2f}", "high": f"{p['high']:.2f}", "mid": f"{p['mid']:.2f}",
            "direction": p["direction"], "confidence": f"{p['confidence']:.2f}",
            "news_score": (res.get("news") or {}).get("score", ""),
            "sentiment_score": (res.get("sentiment") or {}).get("score", ""),
            "news_summary": (res.get("news") or {}).get("summary", ""),
            "sentiment_summary": (res.get("sentiment") or {}).get("summary", ""),
            "reasoning": p["reasoning"], "strategy_version": strategies[t["group"]]["version"],
            "status": "open",
        }
        rows.append(row)
        entry["current"] = row
        log(f"{sym}: {entry['price']:.2f} -> {row['low']} - {row['high']} ({row['direction']}, conf {row['confidence']})")

    store.save_rows(rows)
    for strat in strategies.values():
        store.save_strategy(strat)
    log(f"AI calls this run: {llm.calls}, answered by: {llm.used or 'none'}, budget left {round(llm.remaining())}s")
    if not llm.used:
        errors.append("No AI model answered this run - check GEMINI_API_KEY and llm.models in config.yaml")

    # ---- Last step: email
    run_info = {"slot_id": slot_id, "session_label": session_label, "window": window, "items": items,
                "market_note": market_note, "market_closed": bool(closed_today),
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
    mode = os.environ.get("RUN_MODE", "scheduled").strip().lower()
    if mode not in ("scheduled", "adhoc"):
        mode = "scheduled"
    now = datetime.now(ZoneInfo(cfg["timezone"]))
    try:
        run(cfg, now, mode)
    except Exception:  # noqa: BLE001
        err = traceback.format_exc()
        log(err)
        report.send_failure(cfg, err[-3000:])
        sys.exit(1)


if __name__ == "__main__":
    main()
