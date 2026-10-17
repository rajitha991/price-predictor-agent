"""The prediction log (CSV) and the per-group research strategies (JSON)."""
import csv
import hashlib
import json
import os
from datetime import datetime
from pathlib import Path

from .config import ROOT

FIELDS = ["slot_id", "ticker", "created_at", "session", "target_time", "price", "price_source",
          "low", "high", "mid", "direction", "confidence", "news_score", "sentiment_score",
          "news_summary", "sentiment_summary", "reasoning", "strategy_version",
          "status", "actual", "hit", "direction_ok", "error_pct", "validated_at", "actual_time", "score",
          "predicted_move_pct", "actual_move_pct"]

# Strategy keys seeded from config.yaml and rewritten by self-improvement.
SEED_KEYS = ["news_queries", "news_tickers", "market_indicators", "news_focus", "news_rules", "sentiment_rules"]


def data_dir():
    d = Path(os.environ.get("AGENT_DATA_DIR") or ROOT / "data")
    d.mkdir(parents=True, exist_ok=True)
    return d


def pred_file():
    return data_dir() / "predictions.csv"


def load_rows():
    f = pred_file()
    if not f.exists():
        return []
    with f.open(newline="", encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def save_rows(rows):
    with pred_file().open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=FIELDS, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k, "") for k in FIELDS})


def _strategy_path(group):
    d = data_dir() / "strategy"
    d.mkdir(exist_ok=True)
    return d / f"{group}.json"


def load_strategy(group, gcfg, symbols, now):
    """Load the tuned strategy for a group, re-seeding it if config.yaml changed."""
    seed = {k: gcfg.get(k) for k in SEED_KEYS}
    seed_hash = hashlib.sha1(json.dumps(seed, sort_keys=True).encode()).hexdigest()[:10]
    path = _strategy_path(group)
    old = json.loads(path.read_text(encoding="utf-8")) if path.exists() else None
    if old is None or old.get("seed_hash") != seed_hash:
        version = (old or {}).get("version", 0) + 1
        note = "created from config.yaml" if old is None else "re-seeded because config.yaml changed"
        strat = {"group": group, "version": version, "seed_hash": seed_hash,
                 **json.loads(json.dumps(seed)),
                 "calibration": (old or {}).get("calibration", {}),
                 "changelog": ((old or {}).get("changelog", []) + [
                     {"version": version, "date": now.isoformat(timespec="minutes"), "note": note}])[-30:]}
    else:
        strat = old
    for sym in symbols:
        strat["calibration"].setdefault(sym, {"width_multiplier": 1.0, "llm_shift_cap": 0.5})
    return strat


def save_strategy(strat):
    _strategy_path(strat["group"]).write_text(json.dumps(strat, indent=2), encoding="utf-8")


def save_report(html):
    d = data_dir() / "reports"
    d.mkdir(exist_ok=True)
    (d / "latest.html").write_text(html, encoding="utf-8")


def parse_time(value):
    return datetime.fromisoformat(value) if value else None
