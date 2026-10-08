"""Offline tests: no network, no API keys. Prices and AI replies are simulated.
Run with:  python -m pytest -q
"""
import json
from datetime import datetime
from zoneinfo import ZoneInfo

import pytest

from agent import main as agent_main
from agent import market, report, store
from agent.config import load_config
from agent.llm import LLM, parse_json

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
        return json.dumps({"news_focus": ["new focus"], "calibration": {"SOXL": {"width_multiplier": 9,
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
