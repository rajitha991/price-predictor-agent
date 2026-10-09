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


def fake_ask(self, prompt, search=False):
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
    prices = {"SOXL": 40.0, "SOXS": 10.0, "BOIL": 30.0, "BTC": 50.0, "AGQ": 60.0}
    state = {"prices": prices, "now": None}
    monkeypatch.setattr(market, "latest_price",
                        lambda sym, tz, key="": (state["prices"][sym], state["now"], "test"))
    monkeypatch.setattr(market, "baseline_band", lambda sym, session, tz: (-0.04, 0.05, 120))
    monkeypatch.setattr(market, "proxy_move", lambda proxy, now: {"symbol": proxy, "change_12h_pct": 1.0})
    evidence = {"headlines_google_news": ["Thu 05:10 | Chip stocks rise"], "market_indicators": {"NQ=F": {"chg_12h_pct": 0.4}}}
    monkeypatch.setattr(research, "gather", lambda strat, gcfg, now, fk, ak: (evidence, {"headlines_google_news": 1}))
    sent = []
    monkeypatch.setattr(report, "send_email", lambda cfg, s, t, h: sent.append((s, t, h)) or True)
    state["sent"] = sent
    cfg = load_config()
    cfg["llm"]["seconds_between_calls"] = 0
    return cfg, state


def test_config_has_five_etfs():
    cfg = load_config()
    assert [t["symbol"] for t in cfg["tickers"]] == ["SOXL", "SOXS", "BOIL", "BTC", "AGQ"]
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
    assert "SOXL" in subject and "Previous prediction" in text and "SOXL reasoning" in html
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
    assert "MISS" in state["sent"][-1][1]

    # fake 5 scored misses for SOXL -> next run rewrites the semiconductor strategy, with caps
    extra = []
    for i in range(5):
        extra.append({**am[0], "slot_id": f"2026-09-2{i}-AM", "ticker": "SOXL", "status": "validated",
                      "hit": "0", "direction_ok": "0", "actual": "1"})
    store.save_rows(extra + rows)
    state["now"] = datetime(2026, 10, 9, 6, 1, tzinfo=ET)
    info = agent_main.run(cfg, state["now"])
    strat = json.loads((store.data_dir() / "strategy" / "semiconductors.json").read_text())
    assert strat["news_focus"] == ["new focus"]
    assert len(strat["news_queries"]) == 6 and strat["market_indicators"] == ["NQ=F", "^SOX"]
    assert strat["calibration"]["SOXL"] == {"width_multiplier": 2.0, "llm_shift_cap": 0.2}
    assert info["notes"] and "semiconductors" in info["notes"][0]


def test_stale_prices_skip_holiday(env, monkeypatch):
    cfg, state = env
    state["now"] = datetime(2026, 10, 8, 6, 0, tzinfo=ET)
    monkeypatch.setattr(market, "latest_price", lambda sym, tz, key="": (10.0, datetime(2026, 10, 7, 19, 59, tzinfo=ET), "test"))
    assert agent_main.run(cfg, state["now"]) is None
    assert store.load_rows() == []


def test_outside_window_and_weekend(env):
    cfg, state = env
    assert agent_main.run(cfg, datetime(2026, 10, 8, 12, 0, tzinfo=ET)) is None
    assert agent_main.run(cfg, datetime(2026, 10, 10, 6, 0, tzinfo=ET)) is None


def test_force_run_is_marked_test(env):
    cfg, state = env
    state["now"] = datetime(2026, 10, 10, 13, 0, tzinfo=ET)  # Saturday afternoon
    agent_main.run(cfg, state["now"], force=True)
    rows = store.load_rows()
    assert rows and all(r["status"] == "test" and r["slot_id"].endswith("-test") for r in rows)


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

    def fake(prompt, model, search):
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
    monkeypatch.setattr(llm, "_gemini", lambda p, m, s: (_ for _ in ()).throw(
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
    syms = ["SOXL", "SOXS", "BOIL", "BTC", "AGQ"]
    thu_am = datetime(2026, 10, 8, 5, 52, tzinfo=ET)
    assert gate.decide(thu_am, text, [])[0] is True
    some = [{"slot_id": "2026-10-08-AM", "ticker": s} for s in syms[:3]]
    assert gate.decide(thu_am, text, some)[0] is True          # two ETFs still to do
    full = [{"slot_id": "2026-10-08-AM", "ticker": s} for s in syms]
    assert gate.decide(thu_am, text, full)[0] is False         # slot complete
    assert gate.decide(datetime(2026, 10, 8, 18, 22, tzinfo=ET), text, full)[0] is True  # PM slot
    assert gate.decide(datetime(2026, 10, 8, 12, 0, tzinfo=ET), text, [])[0] is False   # midday
    assert gate.decide(datetime(2026, 10, 10, 6, 0, tzinfo=ET), text, [])[0] is False   # Saturday
    test_rows = [{"slot_id": "2026-10-08-AM-test", "ticker": s} for s in syms]
    assert gate.decide(thu_am, text, test_rows)[0] is True    # test runs don't count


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
