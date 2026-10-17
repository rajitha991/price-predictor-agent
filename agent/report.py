"""Email report: the last step of every run."""
import html
import os
import smtplib
import ssl
from email.message import EmailMessage

from .config import secret
from .evaluate import score_row
from .log import log

DISCLAIMER = "Automated research experiment - not financial advice."


def _fmt_time(iso):
    from datetime import datetime
    try:
        d = datetime.fromisoformat(iso)
        return f"{d:%a %b} {d.day}, {d.hour % 12 or 12}:{d:%M %p}"
    except Exception:  # noqa: BLE001
        return iso or ""


def _prev_text(prev):
    """Previous prediction accuracy: (plain text, html cell)."""
    if not prev:
        msg = "No previous prediction yet"
        return msg, f"<span style='color:#777'>{msg}</span>"
    made = (f"made {_fmt_time(prev['created_at'])} at {float(prev['price']):.2f}: "
            f"{float(prev['low']):.2f} - {float(prev['high']):.2f} (mid {float(prev['mid']):.2f})")
    if prev.get("status") == "validated":
        r = score_row(dict(prev))
        score, ok = float(r["score"]), r["direction_ok"] == "1"
        verdict = "Direction right" if ok else "Direction wrong"
        at = f" at {_fmt_time(prev['actual_time'])}" if prev.get("actual_time") else ""
        moves = f"predicted {r['predicted_move_pct']}%, actual {r['actual_move_pct']}%"
        rng = f"range {'hit' if prev.get('hit') == '1' else 'missed'}"
        made_short = f"made {_fmt_time(prev['created_at'])} at {float(prev['price']):.2f}; actual {prev['actual']}{at}"
        colour = "#1b7f3b" if ok else "#b42318"
        return (f"{score:.0f}% ({verdict}; {moves}; {rng}; {made_short})",
                f"<span style='color:{colour};font-weight:bold;font-size:15px'>{score:.0f}%</span> "
                f"<span style='color:{colour};font-weight:bold'>{verdict}</span><br>"
                f"<span style='color:#555;font-size:11px'>{html.escape(moves)} &middot; {rng}</span><br>"
                f"<span style='color:#777;font-size:11px'>{html.escape(made_short)}</span>")
    if prev.get("status") == "expired":
        msg = "Not scored (no price history at its target time)"
        return f"{msg} - {made}", (f"<span style='color:#777'>{msg}</span><br>"
                                   f"<span style='color:#777;font-size:11px'>{html.escape(made)}</span>")
    due = f"due {_fmt_time(prev['target_time'])}"
    return (f"Pending ({due}) - {made}",
            f"<span style='color:#777;font-weight:bold'>Pending</span> <span style='color:#777'>({due})</span><br>"
            f"<span style='color:#777;font-size:11px'>{html.escape(made)}</span>")


def _expected_move(price, cur):
    """Signed % change from the current price to the predicted mid: (text, html).
    Bold green for up, bold red for down, grey when flat or not predicted."""
    if price is None or not cur:
        return "n/a", "<span style='color:#777'>n/a</span>"
    pct = (float(cur["mid"]) / float(price) - 1) * 100
    label = f"{pct:+.2f}%"
    if round(pct, 2) > 0:
        colour = "#1b7f3b"
    elif round(pct, 2) < 0:
        colour = "#b42318"
    else:
        return "0.00%", "<span style='color:#777;font-weight:bold'>0.00%</span>"
    return label, f"<span style='color:{colour};font-weight:bold;font-size:14px'>{label}</span>"


def _acc_text(stats):
    if not stats or stats["hit_rate"] is None:
        return "no scored predictions yet"
    return (f"last {stats['n']}: direction right {stats['direction_rate']:.0%}, avg accuracy "
            f"{stats['avg_score']:.0f}%, range hit rate {stats['hit_rate']:.0%}, avg range width {stats['avg_width_pct']:.1f}%")


def _closed_banner(run):
    if not run.get("market_note"):
        return ""
    return ("<p style='margin:0 0 10px;padding:8px 10px;background:#fff4e5;border-left:4px solid #e3a008'>"
            f"<b>{'Market closed.' if run.get('market_closed') else 'Market closure ahead.'}</b> "
            f"{html.escape(run['market_note'])}</p>")


def build_report(run):
    """run = {"slot_id", "session_label", "items": [...], "notes": [...], "errors": [...]}"""
    subject_bits = []
    text = [f"{run['session_label']} - ETF price predictions", f"Forecast window: {run.get('window', '')} ET", ""]
    if run.get("market_note"):
        text[2:2] = [f"NOTE: {run['market_note']}", ""]
    rows_html = []
    for it in run["items"]:
        prev_txt, prev_html = _prev_text(it.get("previous"))
        cur = it.get("current")
        price = f"{it['price']:.2f}" if it.get("price") is not None else "n/a"
        if cur:
            cur_txt = (f"{float(cur['low']):.2f} - {float(cur['high']):.2f} (mid {float(cur['mid']):.2f}), "
                       f"{cur['direction']}, confidence {float(cur['confidence']):.2f}")
            reasoning = cur.get("reasoning", "")
            subject_bits.append(f"{it['symbol']} {float(cur['low']):.2f}-{float(cur['high']):.2f}")
        else:
            cur_txt, reasoning = "Not predicted", it.get("skip_reason", "")
        acc = _acc_text(it.get("stats"))
        move_txt, move_html = _expected_move(it.get("price"), cur)
        text += [f"== {it['symbol']} ==", f"Previous accuracy:   {prev_txt}", f"Current price:       {price}",
                 f"Current prediction:  {cur_txt}", f"Expected move:       {move_txt}",
                 f"Reasoning:           {reasoning}", f"Accuracy:            {acc}", ""]
        rows_html.append(
            "<tr>"
            f"<td style='{TD}font-weight:bold;white-space:nowrap'>{html.escape(it['symbol'])}</td>"
            f"<td style='{TD}'>{prev_html}</td>"
            f"<td style='{TD}'>{price}<br><span style='color:#777;font-size:11px'>{html.escape(it.get('price_source', ''))}</span></td>"
            f"<td style='{TD}'>{html.escape(cur_txt)}<br><span style='color:#777;font-size:11px'>{html.escape(acc)}</span></td>"
            f"<td style='{TD}text-align:right;white-space:nowrap'>{move_html}</td>"
            f"<td style='{TD}'>{html.escape(reasoning)}</td></tr>")
    extra_html = ""
    if run.get("notes"):
        text += ["Strategy changes this run:"] + [f" - {n}" for n in run["notes"]] + [""]
        extra_html += "<p><b>Strategy changes this run</b></p><ul>" + "".join(
            f"<li>{html.escape(n)}</li>" for n in run["notes"]) + "</ul>"
    if run.get("errors"):
        text += ["Problems this run:"] + [f" - {e}" for e in run["errors"]] + [""]
        extra_html += "<p><b>Problems this run</b></p><ul>" + "".join(
            f"<li>{html.escape(e)}</li>" for e in run["errors"]) + "</ul>"
    if run.get("diagnostics"):
        text += [f"Diagnostics: {run['diagnostics']}", ""]
    text.append(DISCLAIMER)
    body_html = f"""<html><body style="font-family:Arial,Helvetica,sans-serif;font-size:13px;color:#222">
<h2 style="margin:0 0 4px">{html.escape(run['session_label'])}</h2>
<p style="margin:0 0 8px;color:#555">Forecast window: {html.escape(run.get('window', ''))} ET</p>
{_closed_banner(run)}
<table style="border-collapse:collapse;width:100%">
<tr style="background:#1f4e79;color:#fff">
<th style="{TH}">ETF</th><th style="{TH}">Previous prediction accuracy</th><th style="{TH}">Current price</th>
<th style="{TH}">Current prediction (to forecast time)</th><th style="{TH}">Expected move<br>(mid vs price)</th>
<th style="{TH}">Reasoning</th></tr>
{''.join(rows_html)}
</table>{extra_html}
<p style="color:#777;font-size:11px">Diagnostics: {html.escape(run.get('diagnostics', ''))}</p>
<p style="color:#777;font-size:11px">{DISCLAIMER} Prices are the latest trade incl. pre-market/after-hours.</p>
</body></html>"""
    subject = f"{run['session_label']}: " + ("; ".join(subject_bits) if subject_bits else "no predictions")
    return subject, "\n".join(text), body_html


TD = "border:1px solid #ccc;padding:6px;vertical-align:top;"
TH = "border:1px solid #ccc;padding:6px;text-align:left;color:#fff;background:#1f4e79;"


def recipients(cfg):
    override = secret("EMAIL_TO")
    if override:
        return [a.strip() for a in override.split(",") if a.strip()]
    return list(cfg["email"].get("to") or [])


def send_email(cfg, subject, text, body_html):
    e = cfg["email"]
    to = recipients(cfg)
    user, password = secret("SMTP_USERNAME"), secret("SMTP_PASSWORD")
    if not e.get("enabled", True):
        log("email disabled in config.yaml")
        return False
    if os.environ.get("SKIP_EMAIL", "").strip().lower() in ("1", "true", "yes"):
        log("email skipped for this run (send email box unticked)")
        return False
    if not (user and password and to):
        log("email skipped: SMTP_USERNAME / SMTP_PASSWORD secrets or recipients missing")
        return False
    msg = EmailMessage()
    msg["Subject"] = f"{e.get('subject_prefix', '').strip()} {subject}".strip()
    msg["From"] = user
    msg["To"] = ", ".join(to)
    msg.set_content(text)
    msg.add_alternative(body_html, subtype="html")
    host, port = e["smtp_host"], int(e["smtp_port"])
    ctx = ssl.create_default_context()
    if port == 465:
        with smtplib.SMTP_SSL(host, port, context=ctx, timeout=60) as s:
            s.login(user, password)
            s.send_message(msg)
    else:
        with smtplib.SMTP(host, port, timeout=60) as s:
            s.starttls(context=ctx)
            s.login(user, password)
            s.send_message(msg)
    log(f"email sent to {', '.join(to)}")
    return True


def send_failure(cfg, error_text):
    if not cfg["email"].get("send_on_error", True):
        return
    run_url = ""
    if os.environ.get("GITHUB_RUN_ID"):
        run_url = (f"{os.environ.get('GITHUB_SERVER_URL', 'https://github.com')}/"
                   f"{os.environ.get('GITHUB_REPOSITORY')}/actions/runs/{os.environ['GITHUB_RUN_ID']}")
    body = f"The price predictor run failed.\n\n{error_text}\n\n{run_url}"
    try:
        send_email(cfg, "run FAILED", body, f"<pre>{html.escape(body)}</pre>")
    except Exception as e:  # noqa: BLE001
        log(f"could not send failure email ({e})")
