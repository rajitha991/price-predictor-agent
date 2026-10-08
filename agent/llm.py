"""Thin wrapper around the free Gemini API (with Google Search grounding) and an
optional Groq fallback for calls that do not need web search."""
import json
import re
import time

import requests

from .config import secret
from .log import log


class LLMError(RuntimeError):
    pass


def parse_json(text):
    """Pull the JSON object out of a model reply (tolerates ```json fences and prose)."""
    m = re.search(r"\{.*\}", text or "", re.S)
    if not m:
        raise LLMError(f"no JSON in reply: {(text or '')[:200]}")
    return json.loads(m.group(0))


class LLM:
    def __init__(self, cfg):
        c = cfg["llm"]
        self.search_models = list(c["search_models"])
        self.reasoning_models = list(c["reasoning_models"])
        self.groq_model = c.get("groq_fallback_model")
        self.pause = float(c.get("seconds_between_calls", 6))
        self.gemini_key = secret("GEMINI_API_KEY")
        self.groq_key = secret("GROQ_API_KEY")
        self._client = None
        self._last = 0.0
        self.calls = 0

    def _wait(self):
        gap = time.time() - self._last
        if gap < self.pause:
            time.sleep(self.pause - gap)
        self._last = time.time()

    def _gemini(self, prompt, model, search):
        from google import genai
        from google.genai import types
        if self._client is None:
            self._client = genai.Client(api_key=self.gemini_key)
        tools = [types.Tool(google_search=types.GoogleSearch())] if search else None
        resp = self._client.models.generate_content(
            model=model, contents=prompt,
            config=types.GenerateContentConfig(tools=tools, temperature=0.2))
        if not resp.text:
            raise LLMError("empty reply")
        return resp.text

    def _groq(self, prompt):
        r = requests.post("https://api.groq.com/openai/v1/chat/completions", timeout=90,
                          headers={"Authorization": f"Bearer {self.groq_key}"},
                          json={"model": self.groq_model, "temperature": 0.2,
                                "messages": [{"role": "user", "content": prompt}]})
        r.raise_for_status()
        return r.json()["choices"][0]["message"]["content"]

    def ask(self, prompt, search=False):
        errors = []
        if self.gemini_key:
            for model in (self.search_models if search else self.reasoning_models):
                for attempt in range(3):
                    try:
                        self._wait()
                        self.calls += 1
                        return self._gemini(prompt, model.strip(), search)
                    except Exception as e:  # noqa: BLE001 - any API failure -> retry / next model
                        msg = str(e)
                        errors.append(f"{model}: {msg[:160]}")
                        busy = any(s in msg for s in ("429", "RESOURCE_EXHAUSTED", "503", "UNAVAILABLE", "500"))
                        if busy and attempt < 2:
                            wait = 20 * (attempt + 1)
                            log(f"Gemini {model} busy/limited; retrying in {wait}s")
                            time.sleep(wait)
                            continue
                        break
        else:
            errors.append("GEMINI_API_KEY is not set")
        if not search and self.groq_key:
            try:
                self.calls += 1
                return self._groq(prompt)
            except Exception as e:  # noqa: BLE001
                errors.append(f"groq: {str(e)[:160]}")
        raise LLMError("; ".join(errors[-4:]))

    def ask_json(self, prompt, search=False):
        return parse_json(self.ask(prompt, search=search))
