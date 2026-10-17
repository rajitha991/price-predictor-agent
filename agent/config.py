"""Configuration and secrets loading."""
import os
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent.parent

DEFAULTS = {
    "timezone": "America/New_York",
    "schedule": {"am_window": ["05:40", "08:59"], "pm_window": ["17:40", "19:55"]},
    "accuracy": {"direction_target": 0.60, "target": 0.80, "rolling_window": 20, "min_validated": 5, "stale_minutes": 90},
    "email": {"enabled": True, "to": [], "subject_prefix": "[Price Predictor]",
              "smtp_host": "smtp.gmail.com", "smtp_port": 465, "send_on_error": True},
    "llm": {"models": ["gemini-3.8-flash", "gemini-3.5-flash-lite", "gemini-flash-latest"],
            "groq_fallback_model": "openai/gpt-oss-120b", "seconds_between_calls": 6,
            "google_search_grounding": False, "thinking_level": "low",
            "request_timeout_seconds": 120, "run_time_budget_minutes": 18},
}


def load_env_file(path=None):
    """Read KEY=value lines from .env (local runs only). Placeholders are ignored."""
    path = Path(path or ROOT / ".env")
    if not path.exists():
        return
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key, value = key.strip(), value.strip().strip('"').strip("'")
        if key and key not in os.environ:
            os.environ[key] = value


def secret(name):
    """Return a secret from the environment, or '' if missing or still a placeholder."""
    value = os.environ.get(name, "").strip()
    if not value or value.upper().startswith("PASTE_"):
        return ""
    return value


def load_config(path=None):
    path = Path(path or os.environ.get("AGENT_CONFIG") or ROOT / "config.yaml")
    cfg = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    for section, values in DEFAULTS.items():
        if isinstance(values, dict):
            cfg[section] = {**values, **(cfg.get(section) or {})}
        else:
            cfg.setdefault(section, values)

    errors, seen = [], set()
    groups = cfg.get("groups") or {}
    tickers = cfg.get("tickers") or []
    if not tickers:
        errors.append("'tickers' is empty - list at least one ETF")
    for t in tickers:
        sym = str(t.get("symbol", "")).strip().upper()
        if not sym:
            errors.append(f"a ticker entry has no symbol: {t}")
            continue
        t["symbol"] = sym
        if sym in seen:
            errors.append(f"{sym} is listed twice")
        seen.add(sym)
        if t.get("group") not in groups:
            errors.append(f"{sym}: group '{t.get('group')}' is not defined under 'groups'")
        t.setdefault("description", sym)
        t.setdefault("overnight_proxy", "")
    for name, g in groups.items():
        g = g or {}
        for key in ("news_queries", "news_tickers", "finnhub_categories", "market_indicators",
                    "extras", "news_focus"):
            g[key] = list(g.get(key) or [])
        g.setdefault("news_rules", "")
        g.setdefault("sentiment_rules", "")
        g["alpha_vantage"] = g.get("alpha_vantage") or {}
        groups[name] = g
    cfg["groups"] = groups
    if errors:
        raise SystemExit("config.yaml has problems:\n - " + "\n - ".join(errors))
    return cfg
