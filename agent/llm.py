"""Wrapper around the free Gemini API, with an optional Groq fallback.

- Checks which of the configured models this API key can actually use (Google retires
  models for new users without notice), and skips retired ones for the rest of the run.
- Retries on rate limits / overload, then moves to the next model.
- Google Search grounding is OFF by default: it is not part of the free tier for the
  current models. Research data is gathered by agent/research.py instead.
"""
import json
import re
import time

import requests

from .config import secret
from .log import log


class LLMError(RuntimeError):
    pass


def _repair_json(raw):
    """Fix the small mistakes models make in JSON: trailing commas, smart quotes, comments,
    Python literals."""
    s = raw.replace("\u201c", '"').replace("\u201d", '"').replace("\u2019", "'")
    s = re.sub(r"(?m)^\s*//.*$", "", s)                 # // comment lines
    s = re.sub(r",\s*([}\]])", r"\1", s)                # trailing commas
    s = re.sub(r"\bTrue\b", "true", s)
    s = re.sub(r"\bFalse\b", "false", s)
    s = re.sub(r"\bNone\b", "null", s)
    return s


def parse_json(text):
    """Pull the JSON object out of a model reply (tolerates ```json fences, prose and small
    syntax slips such as trailing commas)."""
    m = re.search(r"\{.*\}", text or "", re.S)
    if not m:
        raise LLMError(f"no JSON in reply: {(text or '')[:200]}")
    raw = m.group(0)
    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        try:
            return json.loads(_repair_json(raw))
        except json.JSONDecodeError as e:
            raise LLMError(f"invalid JSON from model ({e})") from e


def _short(err):
    """One-line reason from an API error."""
    msg = str(err)
    m = re.search(r"'message': '([^']+)'", msg) or re.search(r'"message": "([^"]+)"', msg)
    text = m.group(1) if m else msg
    code = re.match(r"\s*(\d{3})", msg)
    return ((code.group(1) + " ") if code else "") + text[:140]


class LLM:
    def __init__(self, cfg):
        c = cfg["llm"]
        self.models = [m.strip() for m in c.get("models") or c.get("reasoning_models") or [] if m.strip()]
        self.groq_model = c.get("groq_fallback_model")
        self.pause = float(c.get("seconds_between_calls", 6))
        self.grounding = bool(c.get("google_search_grounding", False))
        self.gemini_key = secret("GEMINI_API_KEY")
        self.groq_key = secret("GROQ_API_KEY")
        self._client = None
        self._last = 0.0
        self._dead = set()          # retired / out of daily quota: skip for the whole run
        self._cool = {}             # overloaded (503): skip until this time, then try again
        self._checked = False
        self.calls = 0
        self.used = {}
        self.trace = []  # (model, seconds, outcome) for the run diagnostics

    # ------------------------------------------------------------------ gemini
    def _gemini_client(self):
        if self._client is None:
            from google import genai
            self._client = genai.Client(api_key=self.gemini_key)
        return self._client

    def check_models(self):
        """Drop configured models this key cannot use. Never fails the run."""
        if self._checked or not self.gemini_key:
            return
        self._checked = True
        try:
            names = {m.name.split("/")[-1] for m in self._gemini_client().models.list()}
        except Exception as e:  # noqa: BLE001
            log(f"could not list Gemini models ({_short(e)}); trying the configured list")
            return
        usable = [m for m in self.models if m in names or m.endswith("-latest")]
        missing = [m for m in self.models if m not in usable]
        if missing:
            log(f"Gemini models not offered to this key, skipped: {', '.join(missing)}")
        if usable:
            self.models = usable
        else:
            log("none of the configured Gemini models are listed for this key; trying them anyway")

    def _wait(self):
        gap = time.time() - self._last
        if gap < self.pause:
            time.sleep(self.pause - gap)
        self._last = time.time()

    def _gemini(self, prompt, model, search, json_mode=False):
        from google.genai import types
        tools = [types.Tool(google_search=types.GoogleSearch())] if search else None
        extra = {"response_mime_type": "application/json"} if json_mode and not search else {}
        resp = self._gemini_client().models.generate_content(
            model=model, contents=prompt,
            config=types.GenerateContentConfig(tools=tools, temperature=0.2, **extra))
        if not resp.text:
            raise LLMError("empty reply")
        return resp.text

    # ------------------------------------------------------------------ groq
    def _groq(self, prompt, json_mode=False):
        body = {"model": self.groq_model, "temperature": 0.2,
                "messages": [{"role": "user", "content": prompt}]}
        if json_mode:
            body["response_format"] = {"type": "json_object"}
        r = requests.post("https://api.groq.com/openai/v1/chat/completions", timeout=120,
                          headers={"Authorization": f"Bearer {self.groq_key}"}, json=body)
        if r.status_code >= 400:
            raise LLMError(f"{r.status_code} {r.text[:140]}")
        return r.json()["choices"][0]["message"]["content"]

    # ------------------------------------------------------------------ public
    def ask(self, prompt, search=False, json_mode=False):
        search = search and self.grounding
        errors = []
        if self.gemini_key:
            self.check_models()
            for model in self.models:
                if model in self._dead or time.time() < self._cool.get(model, 0):
                    continue
                for attempt in range(2):
                    t0 = time.time()
                    try:
                        self._wait()
                        t0 = time.time()
                        self.calls += 1
                        text = self._gemini(prompt, model, search, json_mode)
                        self.used[model] = self.used.get(model, 0) + 1
                        self.trace.append((model, round(time.time() - t0), "ok"))
                        return text
                    except Exception as e:  # noqa: BLE001 - any API failure -> retry / next model
                        msg = str(e)
                        reason = _short(e)
                        self.trace.append((model, round(time.time() - t0), reason[:60]))
                        if any(s in msg for s in ("404", "NOT_FOUND", "no longer available", "not found for API")):
                            self._dead.add(model)
                            errors.append(f"{model}: {reason}")
                            log(f"Gemini {model} unavailable: {reason}")
                            break
                        quota = "429" in msg or "RESOURCE_EXHAUSTED" in msg
                        busy = quota or any(s in msg for s in ("503", "UNAVAILABLE", "500", "overloaded", "high demand"))
                        if busy and attempt < 1:
                            wait = 10
                            log(f"Gemini {model} busy/limited ({reason}); retrying in {wait}s")
                            time.sleep(wait)
                            continue
                        errors.append(f"{model}: {reason}")
                        log(f"Gemini {model} failed: {reason}")
                        if quota:
                            self._dead.add(model)  # daily quota used up: skip for this run
                        elif busy:
                            # overloaded: skip it for 2 minutes, then give it another chance
                            # (overload usually passes; the next model is often weaker)
                            self._cool[model] = time.time() + 120
                        break
        else:
            errors.append("GEMINI_API_KEY is not set")
        if self.groq_key and self.groq_model:
            try:
                self.calls += 1
                text = self._groq(prompt, json_mode)
                self.used[f"groq:{self.groq_model}"] = self.used.get(f"groq:{self.groq_model}", 0) + 1
                return text
            except Exception as e:  # noqa: BLE001
                errors.append(f"groq: {_short(e)}")
        raise LLMError(" | ".join(errors[-3:]) or "no model available")

    def diagnostics(self):
        ok = [t for t in self.trace if t[2] == "ok"]
        bad = [t for t in self.trace if t[2] != "ok"]
        bad_json = sum(1 for t in bad if t[2] == "invalid JSON")
        parts = [f"{len(ok)} AI answers ({', '.join(f'{m}: {n}' for m, n in self.used.items()) or 'none'})"]
        if ok:
            parts.append(f"answer time {min(t[1] for t in ok)}-{max(t[1] for t in ok)}s")
        if bad:
            parts.append(f"{len(bad)} failed attempts, e.g. {bad[0][0]}: {bad[0][2]}")
        if bad_json:
            parts.append(f"{bad_json} unreadable answers re-asked")
        return "; ".join(parts)

    def ask_json(self, prompt, search=False, attempts=3):
        """Ask for JSON (JSON mode where supported). If the reply still can't be read, ask
        again - up to `attempts` times - so one malformed answer doesn't lose the step."""
        last = None
        for i in range(attempts):
            text = self.ask(prompt if i == 0 else prompt + "\n\nReturn ONLY valid JSON (no trailing commas, no comments).",
                            search=search, json_mode=True)
            try:
                return parse_json(text)
            except LLMError as e:
                last = e
                model = self.trace[-1][0] if self.trace else "model"
                self.trace.append((model, 0, "invalid JSON"))
                log(f"{model} returned invalid JSON ({e}); asking again")
        raise last
