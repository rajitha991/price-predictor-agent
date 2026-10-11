"""Fast pre-check used by the GitHub workflow before installing anything.

The workflow is triggered several times around 6 AM and 6 PM (GitHub's scheduler is
best-effort and sometimes skips runs). This decides in a second, using only the Python
standard library, whether this trigger should do the full run:
  - weekday, and inside the AM or PM window from config.yaml (US Eastern)
  - this slot not already completed for every ETF in data/predictions.csv
Prints run=true/false (and writes it to $GITHUB_OUTPUT when present).
"""
import csv
import os
import re
import sys
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

ROOT = Path(__file__).resolve().parent.parent


def _windows(text):
    def find(name, default):
        m = re.search(rf'{name}:\s*\[\s*"?(\d\d:\d\d)"?\s*,\s*"?(\d\d:\d\d)"?\s*\]', text)
        return (m.group(1), m.group(2)) if m else default
    tz = re.search(r"^timezone:\s*([\w/]+)", text, re.M)
    return (find("am_window", ("05:40", "08:59")), find("pm_window", ("17:40", "19:55")),
            tz.group(1) if tz else "America/New_York")


def _symbols(text):
    block = text.split("\ntickers:", 1)[-1].split("\ngroups:", 1)[0]
    return {s.upper() for s in re.findall(r"-\s*symbol:\s*([A-Za-z0-9.\-^=]+)", block)}


def decide(now=None, config_text=None, rows=None):
    text = config_text if config_text is not None else (ROOT / "config.yaml").read_text(encoding="utf-8")
    am, pm, tzname = _windows(text)
    now = now or datetime.now(ZoneInfo(tzname))
    if re.search(r"^\s*run_on_closed_days:\s*false", text, re.M) and now.weekday() >= 5:
        return False, "weekend (run_on_closed_days is false)"
    hm = now.strftime("%H:%M")
    session = "AM" if am[0] <= hm <= am[1] else "PM" if pm[0] <= hm <= pm[1] else None
    if not session:
        return False, f"{hm} ET is outside the 6 AM / 6 PM windows"
    slot = f"{now:%Y-%m-%d}-{session}"
    if rows is None:
        f = ROOT / os.environ.get("AGENT_DATA_DIR", "data") / "predictions.csv"
        rows = list(csv.DictReader(f.open(encoding="utf-8"))) if f.exists() else []
    done = {r.get("ticker", "").upper() for r in rows if r.get("slot_id") == slot}
    todo = _symbols(text) - done
    if not todo:
        return False, f"{slot} already done for every ETF"
    return True, f"{slot}: {len(todo)} ETF(s) to predict"


def main():
    run, why = decide()
    print(f"run={'true' if run else 'false'} ({why})")
    out = os.environ.get("GITHUB_OUTPUT")
    if out:
        with open(out, "a", encoding="utf-8") as fh:
            fh.write(f"run={'true' if run else 'false'}\n")


if __name__ == "__main__":
    sys.exit(main())
