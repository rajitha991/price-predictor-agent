"""Offline tests: no network, no API keys. Prices and AI replies are simulated.
Run with:  python -m pytest -q
"""
import json
from datetime import datetime
from zoneinfo import ZoneInfo

import pytest

from agent import main as agent_main
from agent import evaluate, market, report, research, store
from agent.config import load_config
from agent.llm import LLM, LLMError, parse_json

ET = ZoneInfo("America/New_York")


def fake_ask(self, prompt, search=False, json_mode=False):
    self.calls += 1
    if "research analyst" in prompt:
        return ('```json\n{"news": {"past_12h": ["x"], "next_12h_scheduled": ["y"], "score": 0.3, '
                '"summary": "news ok"}, "sentiment": {"readings": ["z"], "score": -0.1, "summary": "mixed"}}\n```')
    if "You forecast ETF prices" in prompt:
        syms = [l.split('"etf": "')[1].split('"')[0] for l in prompt.splitlines() if '"etf": "' in l]
        return json.dumps({s: {"shift": 0.5, "width_factor": 3, "direction": "up", "confidence": 0.6,
                               "reasoning": f"{s} reasoning"} for s in syms})
    if "You tune the research strategy" in prompt:
        return json.dumps({"news_focus": ["new focus"], "news_queries": [f"q{i}" for i in range(9)],
                           "market_indicators": ["NQ=F", "^SOX"], "calibration": {"SOXL": {"width_multiplier": 9,
                           "llm_shift_cap": 0.01}}, "change_note": "added focus"})
    raise AssertionError("unexpected prompt")


@pytest.fixture
def env(tmp_path, monkeypatch):
    monkeypatch.setenv("AGENT_DATA_DIR", str(tmp_path / "data"))
    for k in ("SMTP_USERNAME", "SMTP_PASSWORD", "EMAIL_TO", "FINNHUB_API_KEY", "ALPHAVANTAGE_API_KEY"):
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setenv("GEMINI_API_KEY", "test-key")
    monkeypatch.setattr(LLM, "ask", fake_ask)
    prices = {"SOXL": 40.0, "BOIL": 30.0, "USO": 70.0, "BTC": 50.0, "AGQ": 60.0}
    state = {"prices": prices, "now": None}
    monkeypatch.setattr(market, "latest_price",
                        lambda sym, tz, key="": (state["prices"][sym], state["now"], "test"))
    monkeypatch.setattr(market, "price_at",
                        lambda sym, target, now, tz: (state["prices"][sym], target) if target <= now else None)
    monkeypatch.setattr(market, "baseline_band", lambda sym, session, tz: (-0.04, 0.05, 120))
    monkeypatch.setattr(market, "proxy_move", lambda proxy, now: {"symbol": proxy, "change_12h_pct": 1.0})
    evidence = {"headlines_google_news": ["Thu 05:10 | Chip stocks rise"], "market_indicators": {"NQ=F": {"chg_12h_pct": 0.4}}}
    monkeypatch.setattr(research, "gather", lambda strat, gcfg, now, fk, ak, **kw: (evidence, {"headlines_google_news": 1}))
    sent = []
    monkeypatch.setattr(report, "send_email", lambda cfg, s, t, h: sent.append((s, t, h)) or True)
    state["sent"] = sent
    cfg = load_config()
    cfg["llm"]["seconds_between_calls"] = 0
    return cfg, state


def test_config_has_five_etfs():
    cfg = load_config()
    assert [t["symbol"] for t in cfg["tickers"]] == ["SOXL", "BOIL", "USO", "BTC", "AGQ"]
    assert len(cfg["email"]["to"]) == 2


def test_email_to_secret_overrides_config(monkeypatch):
    cfg = load_config()
    cfg["email"]["to"] = ["a@example.com"]
    monkeypatch.setenv("EMAIL_TO", "x@example.com, y@example.com")
    assert report.recipients(cfg) == ["x@example.com", "y@example.com"]
    monkeypatch.delenv("EMAIL_TO")
    assert report.recipients(cfg) == ["a@example.com"]


def test_placeholder_secrets_are_ignored(monkeypatch):
    from agent.config import secret
    monkeypatch.setenv("GEMINI_API_KEY", "PASTE_YOUR_GEMINI_API_KEY_HERE")
    assert secret("GEMINI_API_KEY") == ""


def test_parse_json_handles_fences():
    assert parse_json('Sure:\n```json\n{"a": 1}\n```') == {"a": 1}


def test_full_cycle_predict_validate_improve_email(env):
    cfg, state = env
    # 6 AM run: predicts all five ETFs, one research call per group (4) + one prediction call
    state["now"] = datetime(2026, 10, 8, 6, 2, tzinfo=ET)
    info = agent_main.run(cfg, state["now"])
    rows = store.load_rows()
    assert len(rows) == 5 and all(r["status"] == "open" for r in rows)
    soxl = next(r for r in rows if r["ticker"] == "SOXL")
    assert float(soxl["low"]) < 40.0 * 1.05 and float(soxl["high"]) > 40.0  # caps applied (width<=1.4)
    subject, text, html = state["sent"][-1]
    assert "SOXL" in subject and "Previous accuracy:   No previous prediction yet" in text and "SOXL reasoning" in html
    assert "Previous prediction accuracy" in html
    assert "Diagnostics: Run time" in text

    # same slot again -> nothing new
    assert agent_main.run(cfg, state["now"]) is None

    # 6 PM run: scores the morning predictions
    state["prices"]["SOXL"] = 80.0  # far outside the range -> MISS
    state["now"] = datetime(2026, 10, 8, 18, 3, tzinfo=ET)
    agent_main.run(cfg, state["now"])
    rows = store.load_rows()
    am = [r for r in rows if r["slot_id"] == "2026-10-08-AM"]
    assert all(r["status"] == "validated" for r in am)
    assert next(r for r in am if r["ticker"] == "SOXL")["hit"] == "0"
    text = state["sent"][-1][1]
    # SOXL predicted up and doubled: direction right, but far bigger than predicted -> low score
    soxl_line = text.split("== SOXL ==")[1].splitlines()[1]
    assert "Direction right" in soxl_line and "range missed" in soxl_line
    # the others didn't move at all -> direction wrong -> 0%
    assert "Previous accuracy:   0% (Direction wrong" in text

    # fake 5 scored misses for SOXL -> next run rewrites the semiconductor strategy, with caps
    extra = []
    for i in range(5):
        extra.append({**am[0], "slot_id": f"2026-09-2{i}-AM", "ticker": "SOXL", "status": "validated",
                      "hit": "0", "direction_ok": "0", "actual": "1"})
    store.save_rows(extra + rows)
    state["now"] = datetime(2026, 10, 9, 6, 5, tzinfo=ET)  # Oct 8 PM predictions now due -> rescored
    info = agent_main.run(cfg, state["now"])
    strat = json.loads((store.data_dir() / "strategy" / "semiconductors.json").read_text())
    assert strat["news_focus"] == ["new focus"]
    assert len(strat["news_queries"]) == 6 and strat["market_indicators"] == ["NQ=F", "^SOX"]
    assert strat["calibration"]["SOXL"] == {"width_multiplier": 2.0, "llm_shift_cap": 0.2}
    assert info["notes"] and "semiconductors" in info["notes"][0]


def test_market_holiday_still_predicts_next_session(env, monkeypatch):
    cfg, state = env
    # Thanksgiving 2026 (Thu Nov 26), 6 AM: last trade was Wed 7:59 PM
    state["now"] = datetime(2026, 11, 26, 6, 0, tzinfo=ET)
    monkeypatch.setattr(market, "latest_price",
                        lambda sym, tz, key="": (10.0, datetime(2026, 11, 25, 19, 59, tzinfo=ET), "yahoo after-hours"))
    info = agent_main.run(cfg, state["now"])
    rows = store.load_rows()
    assert len(rows) == 5 and rows[0]["target_time"] == "2026-11-27T06:00-05:00"   # Friday's session
    assert "market holiday" in info["market_note"] and info["market_closed"]
    assert "Market closed." in state["sent"][-1][2]
    # switching the feature off restores the old behaviour
    cfg["schedule"]["run_on_closed_days"] = False
    state["now"] = datetime(2026, 11, 26, 18, 0, tzinfo=ET)
    assert agent_main.run(cfg, state["now"]) is None


def test_outside_window_and_weekend(env):
    cfg, state = env
    assert agent_main.run(cfg, datetime(2026, 10, 8, 12, 0, tzinfo=ET)) is None   # midday: no scheduled slot
    state["now"] = datetime(2026, 10, 10, 6, 0, tzinfo=ET)                          # Saturday 6 AM
    info = agent_main.run(cfg, state["now"])
    rows = store.load_rows()
    assert len(rows) == 5 and rows[0]["slot_id"] == "2026-10-10-AM"
    assert rows[0]["target_time"] == "2026-10-12T06:00-04:00"                     # Monday 6 AM
    assert "weekend" in info["market_note"] and "(next session)" in info["window"]


def test_adhoc_run_any_time_is_real_and_scored_later(env, monkeypatch):
    cfg, state = env
    # Thursday 8:20 PM: outside the windows, last trade 7:59 PM (after-hours) - still predicts
    state["now"] = datetime(2026, 10, 8, 20, 20, tzinfo=ET)
    monkeypatch.setattr(market, "latest_price",
                        lambda sym, tz, key="": (state["prices"][sym], datetime(2026, 10, 8, 19, 59, tzinfo=ET), "yahoo after-hours"))
    info = agent_main.run(cfg, state["now"], mode="adhoc")
    rows = store.load_rows()
    assert len(rows) == 5
    assert all(r["status"] == "open" and r["slot_id"] == "2026-10-08-2020-ADHOC" for r in rows)
    assert rows[0]["target_time"] == "2026-10-09T08:20-04:00"
    assert "yahoo after-hours" in rows[0]["price_source"]
    assert "ad-hoc run" in info["session_label"] and "Fri 8:20 AM" in info["window"]
    # a second ad-hoc run a few minutes later is also allowed (new slot)
    state["now"] = datetime(2026, 10, 8, 20, 25, tzinfo=ET)
    agent_main.run(cfg, state["now"], mode="adhoc")
    assert len(store.load_rows()) == 10
    # the 6 AM scheduled run is before the 8:20 target -> not scored yet, shown as due
    monkeypatch.setattr(market, "latest_price", lambda sym, tz, key="": (state["prices"][sym], state["now"], "test"))
    state["now"] = datetime(2026, 10, 9, 6, 0, tzinfo=ET)
    info = agent_main.run(cfg, state["now"])
    assert "Pending (due Fri" in state["sent"][-1][1]
    # the 6 PM run scores both ad-hoc runs using the price at their 8:20 / 8:25 AM targets
    state["now"] = datetime(2026, 10, 9, 18, 0, tzinfo=ET)
    agent_main.run(cfg, state["now"])
    adhoc = [r for r in store.load_rows() if r["session"] == "ADHOC"]
    assert all(r["status"] == "validated" and r["actual_time"].startswith("2026-10-09T08:2") for r in adhoc)


def test_weekend_targets_move_to_monday(env):
    cfg, state = env
    state["now"] = datetime(2026, 10, 9, 18, 0, tzinfo=ET)  # Friday 6 PM scheduled
    info = agent_main.run(cfg, state["now"])
    assert store.load_rows()[0]["target_time"] == "2026-10-12T06:00-04:00"
    assert not info["market_closed"] and "close for the weekend" in info["market_note"]
    assert "Market closure ahead." in state["sent"][-1][2]
    state["now"] = datetime(2026, 10, 10, 11, 0, tzinfo=ET)  # Saturday ad-hoc
    agent_main.run(cfg, state["now"], mode="adhoc")
    assert store.load_rows()[-1]["target_time"] == "2026-10-12T06:00-04:00"
    state["now"] = datetime(2026, 10, 8, 6, 0, tzinfo=ET)    # an ordinary weekday: no note
    info = agent_main.run(cfg, state["now"])
    assert info["market_note"] == "" and store.load_rows()[-1]["target_time"] == "2026-10-08T18:00-04:00"


def test_sessions_calendar():
    from agent import sessions
    h = sessions.holidays_from(load_config())
    mon6 = datetime(2026, 10, 12, 6, 0, tzinfo=ET)
    assert sessions.lookback_hours(mon6, h) == 58                                  # since Fri 8 PM
    assert sessions.lookback_hours(datetime(2026, 10, 11, 18, 0, tzinfo=ET), h) == 46  # Sunday 6 PM
    assert sessions.lookback_hours(datetime(2026, 10, 8, 6, 0, tzinfo=ET), h) == 12    # weekday minimum
    assert sessions.lookback_hours(datetime(2026, 11, 27, 6, 0, tzinfo=ET), h) == 34   # day after Thanksgiving
    t, moved = sessions.target_time(datetime(2026, 11, 25, 18, 0, tzinfo=ET), h)    # Wed before Thanksgiving
    assert moved and t == datetime(2026, 11, 27, 6, 0, tzinfo=ET)
    assert sessions.closed_reason(datetime(2026, 12, 25).date(), h) == "market holiday"
    # Sunday 12:24 PM -> 12:24 AM Monday has no trading -> Monday 6 AM
    t, moved = sessions.target_time(datetime(2026, 10, 11, 12, 24, tzinfo=ET), h)
    assert moved and t == datetime(2026, 10, 12, 6, 0, tzinfo=ET)
    # weekday 3 PM ad-hoc -> 3 AM is overnight -> 6 AM; weekday 7 PM -> 7 AM unchanged
    t, moved = sessions.target_time(datetime(2026, 10, 13, 15, 0, tzinfo=ET), h)
    assert moved and t == datetime(2026, 10, 14, 6, 0, tzinfo=ET)
    t, moved = sessions.target_time(datetime(2026, 10, 13, 19, 0, tzinfo=ET), h)
    assert not moved and t == datetime(2026, 10, 14, 7, 0, tzinfo=ET)


def test_validate_uses_price_at_target_and_expires_without_history():
    now = datetime(2026, 10, 20, 6, 0, tzinfo=ET)
    rows = [
        {"ticker": "SOXL", "status": "open", "slot_id": "a", "target_time": "2026-10-19T18:00-04:00",
         "low": "40", "high": "44", "mid": "42", "price": "41", "direction": "up"},
        {"ticker": "SOXL", "status": "open", "slot_id": "b", "target_time": "2026-10-10T18:00-04:00",
         "low": "40", "high": "44", "mid": "42", "price": "41", "direction": "up"},
        {"ticker": "SOXL", "status": "open", "slot_id": "c", "target_time": "2026-10-20T18:00-04:00",
         "low": "40", "high": "44", "mid": "42", "price": "41", "direction": "up"},
    ]
    lookup = lambda t: (43.0, t) if t.day == 19 else None  # noqa: E731
    scored = evaluate.validate(rows, "SOXL", now, lookup)
    assert [r["slot_id"] for r in scored] == ["a"] and rows[0]["hit"] == "1"
    assert rows[1]["status"] == "expired" and rows[2]["status"] == "open"


def test_latest_price_picks_newest_quote_field():
    info = {"regularMarketPrice": 40.0, "regularMarketTime": 1791489600,   # 16:00 ET
            "postMarketPrice": 41.2, "postMarketTime": 1791503940,         # 19:59 ET
            "overnightMarketPrice": 41.6, "overnightMarketTime": 1791511200}  # 22:00 ET
    c = market.quote_candidates(info, ET)
    best = max(c, key=lambda x: x[1])
    assert best[0] == 41.6 and best[2] == "yahoo overnight"


def test_no_gemini_key_skips_cleanly(env, monkeypatch):
    cfg, state = env
    monkeypatch.setenv("GEMINI_API_KEY", "PASTE_YOUR_GEMINI_API_KEY_HERE")
    state["now"] = datetime(2026, 10, 8, 6, 0, tzinfo=ET)
    assert agent_main.run(cfg, state["now"]) is None
    assert store.load_rows() == []


# ---------------------------------------------------------------- research feeds (parsers only)
class FakeResp:
    def __init__(self, content=b"", data=None, status=200):
        self.content, self._data, self.status_code = content, data, status

    def raise_for_status(self):
        if self.status_code >= 400:
            raise RuntimeError(self.status_code)

    def json(self):
        return self._data


def test_google_news_keeps_recent_unique_headlines(monkeypatch):
    now = datetime(2026, 10, 8, 6, 0, tzinfo=ET)
    rss = b"""<rss><channel>
<item><title>Chips rally on AI deal - Reuters</title><pubDate>Thu, 08 Oct 2026 09:00:00 GMT</pubDate></item>
<item><title>Chips rally on AI deal - Reuters</title><pubDate>Thu, 08 Oct 2026 09:05:00 GMT</pubDate></item>
<item><title>Old story</title><pubDate>Mon, 05 Oct 2026 09:00:00 GMT</pubDate></item>
</channel></rss>"""
    monkeypatch.setattr(research.requests, "get", lambda *a, **k: FakeResp(rss))
    out = research.google_news(["semiconductor stocks"], now)
    assert out == ["Thu 05:00 | Chips rally on AI deal - Reuters"]


def test_economic_calendar_window_and_impact(monkeypatch):
    research.reset_cache()
    now = datetime(2026, 10, 8, 6, 0, tzinfo=ET)
    data = [
        {"title": "Natural Gas Storage", "country": "USD", "date": "2026-10-08T10:30:00-04:00", "impact": "High", "forecast": "80B"},
        {"title": "CPI m/m", "country": "USD", "date": "2026-10-09T08:30:00-04:00", "impact": "High"},
        {"title": "Minor", "country": "USD", "date": "2026-10-08T09:00:00-04:00", "impact": "Low"},
    ]
    monkeypatch.setattr(research.requests, "get", lambda *a, **k: FakeResp(data=data))
    out = research.economic_calendar(now)
    assert len(out) == 1 and out[0].startswith("NEXT Thu 10:30 USD Natural Gas Storage")


def test_earnings_calendar_filters_group_tickers(monkeypatch):
    research.reset_cache()
    now = datetime(2026, 10, 8, 6, 0, tzinfo=ET)
    data = {"earningsCalendar": [{"symbol": "TSM", "date": "2026-10-08", "hour": "bmo", "epsEstimate": 2.1},
                                 {"symbol": "XYZ", "date": "2026-10-08", "hour": "amc"}]}
    monkeypatch.setattr(research.requests, "get", lambda *a, **k: FakeResp(data=data))
    assert research.earnings_calendar(["TSM", "NVDA"], now, "key") == ["2026-10-08 TSM before open EPS est 2.1"]


# ---------------------------------------------------------------- model fallback
def test_retired_model_is_skipped_and_next_model_used(monkeypatch):
    cfg = load_config()
    cfg["llm"]["seconds_between_calls"] = 0
    cfg["llm"]["models"] = ["gemini-old", "gemini-new"]
    monkeypatch.setenv("GEMINI_API_KEY", "k")
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    llm = LLM(cfg)
    llm._checked = True
    tried = []

    def fake(prompt, model, search, json_mode=False):
        tried.append(model)
        if model == "gemini-old":
            raise RuntimeError("404 NOT_FOUND. {'error': {'code': 404, 'message': 'This model models/gemini-old is no longer available to new users.'}}")
        return '{"ok": true}'
    monkeypatch.setattr(llm, "_gemini", fake)
    assert llm.ask_json("hi") == {"ok": True}
    assert llm.ask_json("again") == {"ok": True}
    assert tried == ["gemini-old", "gemini-new", "gemini-new"]  # retired model not retried


def test_all_models_failing_gives_readable_error(monkeypatch):
    cfg = load_config()
    cfg["llm"]["seconds_between_calls"] = 0
    cfg["llm"]["models"] = ["m1"]
    monkeypatch.setenv("GEMINI_API_KEY", "k")
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    llm = LLM(cfg)
    llm._checked = True
    monkeypatch.setattr(llm, "_gemini", lambda p, m, s, j=False: (_ for _ in ()).throw(
        RuntimeError("404 NOT_FOUND. {'error': {'code': 404, 'message': 'This model models/m1 is no longer available to new users.'}}")))
    with pytest.raises(LLMError):
        llm.ask("x")
    try:
        llm.ask("x")
    except LLMError as e:
        assert "no model available" in str(e) or "no longer available" in str(e)


def test_skip_email_env(monkeypatch):
    cfg = load_config()
    monkeypatch.setenv("SMTP_USERNAME", "a@b.c")
    monkeypatch.setenv("SMTP_PASSWORD", "pw")
    monkeypatch.setenv("SKIP_EMAIL", "1")
    assert report.send_email(cfg, "s", "t", "<p>h</p>") is False


# ---------------------------------------------------------------- workflow gate
def test_gate_runs_only_when_needed():
    from agent import gate
    text = (store.ROOT / "config.yaml").read_text()
    syms = ["SOXL", "BOIL", "USO", "BTC", "AGQ"]
    thu_am = datetime(2026, 10, 8, 5, 52, tzinfo=ET)
    assert gate.decide(thu_am, text, [])[0] is True
    some = [{"slot_id": "2026-10-08-AM", "ticker": s} for s in syms[:3]]
    assert gate.decide(thu_am, text, some)[0] is True          # two ETFs still to do
    full = [{"slot_id": "2026-10-08-AM", "ticker": s} for s in syms]
    assert gate.decide(thu_am, text, full)[0] is False         # slot complete
    assert gate.decide(datetime(2026, 10, 8, 18, 22, tzinfo=ET), text, full)[0] is True  # PM slot
    assert gate.decide(datetime(2026, 10, 8, 12, 0, tzinfo=ET), text, [])[0] is False   # midday
    assert gate.decide(datetime(2026, 10, 10, 6, 0, tzinfo=ET), text, [])[0] is True    # Saturday runs too
    off = text.replace("run_on_closed_days: true", "run_on_closed_days: false")
    assert gate.decide(datetime(2026, 10, 10, 6, 0, tzinfo=ET), off, [])[0] is False
    adhoc_rows = [{"slot_id": "2026-10-08-0545-ADHOC", "ticker": s} for s in syms]
    assert gate.decide(thu_am, text, adhoc_rows)[0] is True   # ad-hoc runs don't replace the 6 AM run


def test_schedule_covers_both_daylight_and_standard_time():
    """Every cron attempt, converted to ET, must give at least 2 attempts in each window,
    the first within 15 minutes of the window opening, in both EDT and EST."""
    import yaml
    from datetime import timedelta, timezone
    wf = yaml.safe_load(open(store.ROOT / ".github/workflows/predictor.yml"))
    crons = [c["cron"] for c in wf[True]["schedule"]]  # PyYAML reads the 'on' key as True

    def expand(field, lo, hi):
        out = set()
        for part in field.split(","):
            if part == "*":
                out |= set(range(lo, hi + 1))
            elif "-" in part:
                a, b = map(int, part.split("-"))
                out |= set(range(a, b + 1))
            else:
                out.add(int(part))
        return out

    for day in (datetime(2026, 10, 8), datetime(2026, 12, 10)):  # a Thursday in EDT and in EST
        hits = {"AM": [], "PM": []}
        for c in crons:
            mins, hours, _, _, dows = c.split()
            for h in expand(hours, 0, 23):
                for m in expand(mins, 0, 59):
                    for offset in (0, 1):
                        utc = datetime(day.year, day.month, day.day, h, m, tzinfo=timezone.utc) + timedelta(days=offset)
                        cron_dow = (utc.weekday() + 1) % 7
                        if cron_dow not in expand(dows, 0, 6):
                            continue
                        et = utc.astimezone(ET)
                        if et.date() != day.date():
                            continue
                        hm = et.strftime("%H:%M")
                        if "05:40" <= hm <= "08:59":
                            hits["AM"].append(hm)
                        if "17:40" <= hm <= "19:55":
                            hits["PM"].append(hm)
        for s, opens in (("AM", "05:55"), ("PM", "17:55")):
            assert len(hits[s]) >= 2 and min(hits[s]) <= opens, (day, s, sorted(hits[s]))


def test_busy_model_is_skipped_for_rest_of_run(monkeypatch):
    cfg = load_config()
    cfg["llm"]["seconds_between_calls"] = 0
    cfg["llm"]["models"] = ["busy-model", "ok-model"]
    monkeypatch.setenv("GEMINI_API_KEY", "k")
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    import agent.llm as llm_mod
    monkeypatch.setattr(llm_mod.time, "sleep", lambda s: None)
    llm = LLM(cfg)
    llm._checked = True
    tried = []

    def fake(prompt, model, search, json_mode=False):
        tried.append(model)
        if model == "busy-model":
            raise RuntimeError("503 UNAVAILABLE. {'error': {'code': 503, 'message': 'This model is currently experiencing high demand.'}}")
        return '{"ok": 1}'
    monkeypatch.setattr(llm, "_gemini", fake)
    for _ in range(3):
        llm.ask_json("x")
    assert tried == ["busy-model", "ok-model", "ok-model", "ok-model"]  # no waiting on a busy model


def test_expected_move_column_colour_and_sign():
    up = report._expected_move(40.0, {"mid": "41.00"})
    down = report._expected_move(40.0, {"mid": "38.00"})
    flat = report._expected_move(40.0, {"mid": "40.00"})
    assert up[0] == "+2.50%" and "#1b7f3b" in up[1] and "font-weight:bold" in up[1]
    assert down[0] == "-5.00%" and "#b42318" in down[1] and "font-weight:bold" in down[1]
    assert flat[0] == "0.00%" and report._expected_move(None, None)[0] == "n/a"
    run = {"session_label": "x", "items": [{"symbol": "SOXL", "price": 40.0, "current": {
        "low": "38", "high": "44", "mid": "41", "direction": "up", "confidence": "0.6", "reasoning": "r"}}]}
    subject, text, html = report.build_report(run)
    assert "Expected move:       +2.50%" in text and "Expected move" in html and "+2.50%" in html


def test_accuracy_score_direction_then_amount():
    from agent.evaluate import accuracy_score
    assert accuracy_score(40, 42, 42) == (True, 100.0)     # predicted +2, moved +2: exact
    assert accuracy_score(40, 42, 41) == (True, 50.0)      # moved +1: half the predicted move
    assert accuracy_score(40, 42, 44) == (True, 50.0)      # moved +4: double the predicted move
    assert accuracy_score(40, 42, 41.5) == (True, 75.0)    # moved +1.5 of +2
    assert accuracy_score(40, 42, 39) == (False, 0.0)      # went down: direction wrong -> 0
    assert accuracy_score(40, 42, 40) == (False, 0.0)      # didn't move: direction wrong -> 0
    assert accuracy_score(40, 38, 39) == (True, 50.0)      # down predictions work the same way
    assert accuracy_score(40, 38, 37) == (True, 66.7)      # moved -3 of a predicted -2
    assert accuracy_score(40, 38, 41) == (False, 0.0)


def test_previous_accuracy_cell():
    prev = {"created_at": "2026-10-08T06:02-04:00", "price": "40", "low": "38", "high": "44", "mid": "42",
            "status": "validated", "hit": "1", "actual": "41.50", "actual_time": "2026-10-08T18:02-04:00"}
    text, cell = report._prev_text(prev)
    assert text.startswith("75% (Direction right") and "#1b7f3b" in cell and "75%" in cell
    assert "predicted +5.00%, actual +3.75%" in text and "range hit" in text
    prev.update(hit="0", actual="39")
    text, cell = report._prev_text(prev)
    assert text.startswith("0% (Direction wrong") and "#b42318" in cell
    assert report._prev_text(None)[0] == "No previous prediction yet"


def test_rescore_all_applies_new_rules_to_old_rows():
    from agent import evaluate
    rows = [{"status": "validated", "price": "40", "mid": "42", "actual": "41", "score": "88.0", "direction_ok": "0"},
            {"status": "open", "price": "40", "mid": "42"}]
    evaluate.rescore_all(rows)
    assert rows[0]["score"] == "50.0" and rows[0]["direction_ok"] == "1"
    assert rows[0]["predicted_move_pct"] == "+5.00" and rows[0]["actual_move_pct"] == "+2.50"
    assert "score" not in rows[1]


def test_malformed_json_is_repaired_or_reasked(monkeypatch):
    cfg = load_config()
    cfg["llm"]["seconds_between_calls"] = 0
    cfg["llm"]["models"] = ["m"]
    monkeypatch.setenv("GEMINI_API_KEY", "k")
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    llm = LLM(cfg)
    llm._checked = True
    replies = iter(['{"a": 1,}',                       # trailing comma: repaired, no re-ask
                    'not json at all', '{"b": 2}'])     # unreadable: re-asked once
    monkeypatch.setattr(llm, "_gemini", lambda p, m, s, j=False: next(replies))
    assert llm.ask_json("x") == {"a": 1}
    assert llm.ask_json("y") == {"b": 2}
    assert "1 unreadable answers re-asked" in llm.diagnostics()


def test_overloaded_model_gets_another_chance_after_cooldown(monkeypatch):
    cfg = load_config()
    cfg["llm"]["seconds_between_calls"] = 0
    cfg["llm"]["models"] = ["big", "small"]
    monkeypatch.setenv("GEMINI_API_KEY", "k")
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    import agent.llm as llm_mod
    clock = {"t": 1000.0}
    monkeypatch.setattr(llm_mod.time, "time", lambda: clock["t"])
    monkeypatch.setattr(llm_mod.time, "sleep", lambda s: clock.__setitem__("t", clock["t"] + s))
    llm = LLM(cfg)
    llm._checked = True
    state = {"busy": True}
    tried = []

    def fake(prompt, model, search, json_mode=False):
        tried.append(model)
        if model == "big" and state["busy"]:
            raise RuntimeError("503 UNAVAILABLE high demand")
        return '{"ok": 1}'
    monkeypatch.setattr(llm, "_gemini", fake)
    llm.ask("1")                       # big fails twice -> small answers
    llm.ask("2")                       # big cooling down -> small
    clock["t"] += 200                  # cool-down over, overload passed
    state["busy"] = False
    llm.ask("3")                       # big is tried again and answers
    assert tried == ["big", "small", "small", "big"]


def test_prediction_failure_is_reported_in_problems(env, monkeypatch):
    cfg, state = env
    def failing(self, prompt, search=False, json_mode=False):
        if "You forecast ETF prices" in prompt:
            return "sorry, no JSON"
        return fake_ask(self, prompt, search)
    monkeypatch.setattr(LLM, "ask", failing)
    state["now"] = datetime(2026, 10, 13, 6, 0, tzinfo=ET)
    info = agent_main.run(cfg, state["now"])
    assert any("AI prediction step failed" in e for e in info["errors"])
    assert "AI prediction step failed" in state["sent"][-1][1]


def test_time_budget_stops_ai_calls_but_run_still_finishes(env, monkeypatch):
    cfg, state = env
    cfg["llm"]["run_time_budget_minutes"] = 0.01      # ~0.6 s: research must be skipped
    state["now"] = datetime(2026, 10, 13, 6, 0, tzinfo=ET)
    info = agent_main.run(cfg, state["now"])
    assert len(store.load_rows()) == 5                 # predictions still logged
    assert any("AI research skipped - run time budget" in e for e in info["errors"])
    assert state["sent"], "email still sent"


def test_ask_refuses_when_budget_used_up(monkeypatch):
    cfg = load_config()
    cfg["llm"]["models"] = ["m"]
    monkeypatch.setenv("GEMINI_API_KEY", "k")
    llm = LLM(cfg)
    llm._checked = True
    llm.deadline = 0
    with pytest.raises(LLMError):
        llm.ask("x")


def test_rewrite_is_pegged_to_direction_accuracy(env):
    cfg, state = env
    base = {"ticker": "SOXL", "session": "AM", "price": "40", "low": "36", "high": "46", "mid": "42",
            "direction": "up", "status": "validated", "created_at": "2026-09-01T06:00-04:00",
            "target_time": "2026-09-01T18:00-04:00", "validated_at": "2026-09-01T18:00-04:00"}
    # 6 scored: all inside the range (hit) but price fell every time -> direction 0% -> rewrite
    rows = [dict(base, slot_id=f"2026-09-0{i}-AM", actual="39", hit="1") for i in range(1, 7)]
    # one open prediction that becomes due now, so new scores arrive this run
    rows.append(dict(base, slot_id="2026-10-12-PM", status="open", created_at="2026-10-12T18:00-04:00",
                     target_time="2026-10-13T06:00-04:00", validated_at=""))
    store.save_rows(rows)
    state["prices"]["SOXL"] = 39.0
    state["now"] = datetime(2026, 10, 13, 6, 1, tzinfo=ET)
    info = agent_main.run(cfg, state["now"])
    assert info["notes"] and "direction right: SOXL 0%" in info["notes"][0]


def test_no_rewrite_when_direction_good_even_if_range_misses(env):
    cfg, state = env
    base = {"ticker": "SOXL", "session": "AM", "price": "40", "low": "41", "high": "42", "mid": "41.5",
            "direction": "up", "status": "validated", "created_at": "2026-09-01T06:00-04:00",
            "target_time": "2026-09-01T18:00-04:00", "validated_at": "2026-09-01T18:00-04:00"}
    # price rose every time (direction right) but overshot the range (miss)
    rows = [dict(base, slot_id=f"2026-09-0{i}-AM", actual="45", hit="0") for i in range(1, 7)]
    rows.append(dict(base, slot_id="2026-10-12-PM", status="open", created_at="2026-10-12T18:00-04:00",
                     target_time="2026-10-13T06:00-04:00", validated_at=""))
    store.save_rows(rows)
    state["prices"]["SOXL"] = 45.0
    state["now"] = datetime(2026, 10, 13, 6, 1, tzinfo=ET)
    info = agent_main.run(cfg, state["now"])
    assert not info["notes"]
