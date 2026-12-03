"""LLM connection: sends page images + instructions, returns text or a recorded error.

OpenAICompatClient Mistral / OpenRouter / Groq / ... (any OpenAI-compatible API with images)
GeminiClient      Google AI Studio (GEMINI_API_KEY in .env)  <- default, see config.yaml
AnthropicClient   Anthropic API (ANTHROPIC_API_KEY)
MockClient        offline simulator for testing the pipeline and dashboard ONLY.
                  Its numbers say nothing about a real model; runs are labelled model="mock-simulator".
"""
from __future__ import annotations

import base64
import json
import os
import random
import time
import zlib
from dataclasses import dataclass, field
from typing import Optional

from pathlib import Path

from dotenv import dotenv_values, load_dotenv

from .document_loader import Page
from .schema import FIELDS

ROOT_ENV = Path(__file__).resolve().parents[1] / ".env"
load_dotenv(ROOT_ENV)

USER_INSTRUCTION = "Extract the invoice fields from the attached invoice page image(s) and return the JSON object."


@dataclass
class LLMResponse:
    text: Optional[str]
    error: Optional[str]
    error_type: Optional[str]
    latency_s: float
    model: str
    usage: dict = field(default_factory=dict)


class AnthropicClient:
    def __init__(self, model: str, max_tokens: int = 1024, temperature: Optional[float] = 0,
                 timeout_s: float = 120, max_retries: int = 3):
        import anthropic

        if not os.environ.get("ANTHROPIC_API_KEY"):
            raise RuntimeError("ANTHROPIC_API_KEY is not set. Copy .env.example to .env and add your key.")
        self._anthropic = anthropic
        self.client = anthropic.Anthropic(timeout=timeout_s, max_retries=max_retries)
        self.model = os.environ.get("LLM_MODEL") or model
        self.max_tokens = max_tokens
        self.temperature = temperature
        self.temperature_dropped = False

    def _call(self, prompt: str, pages: list[Page], use_temperature: bool):
        content = []
        for p in pages:
            if len(pages) > 1:
                content.append({"type": "text", "text": f"Page {p.index} of {len(pages)}:"})
            content.append({"type": "image", "source": {
                "type": "base64", "media_type": p.media_type,
                "data": base64.b64encode(p.data).decode()}})
        content.append({"type": "text", "text": USER_INSTRUCTION})
        kwargs = dict(model=self.model, max_tokens=self.max_tokens, system=prompt,
                      messages=[{"role": "user", "content": content}])
        if use_temperature and self.temperature is not None:
            kwargs["temperature"] = self.temperature
        return self.client.messages.create(**kwargs)

    def complete(self, prompt: str, pages: list[Page], context: Optional[dict] = None) -> LLMResponse:
        t0 = time.perf_counter()
        try:
            try:
                msg = self._call(prompt, pages, use_temperature=not self.temperature_dropped)
            except (self._anthropic.BadRequestError, TypeError) as exc:  # TypeError: SDK lacks the parameter
                if "temperature" in str(exc).lower() and not self.temperature_dropped:
                    self.temperature_dropped = True  # model does not accept the parameter
                    msg = self._call(prompt, pages, use_temperature=False)
                else:
                    raise
            text = "".join(b.text for b in msg.content if getattr(b, "type", "") == "text")
            usage = {"input_tokens": msg.usage.input_tokens, "output_tokens": msg.usage.output_tokens,
                     "stop_reason": msg.stop_reason}
            return LLMResponse(text, None, None, time.perf_counter() - t0, self.model, usage)
        except Exception as exc:  # recorded, never raised: failures stay visible in results
            return LLMResponse(None, str(exc)[:500], type(exc).__name__, time.perf_counter() - t0, self.model)


class GeminiClient:
    """Google AI Studio (Gemini API). Key from GEMINI_API_KEY (or GOOGLE_API_KEY)."""

    def __init__(self, model: str, max_tokens: int = 4096, temperature: Optional[float] = 0,
                 timeout_s: float = 120, max_retries: int = 3, request_interval_s: float = 0):
        from google import genai
        from google.genai import types

        # GEMINI_API_KEY is used first; GEMINI_API_KEY_2, _3 are fallbacks used only once the previous key's
        # DAILY quota is used up. (Quota is per Google Cloud project, so a fallback only helps if it belongs
        # to a different project than the first key.)
        # .env is re-read here (not only at import) so keys added while a Streamlit page is open are picked up.
        env = {**os.environ, **{k: v for k, v in dotenv_values(ROOT_ENV).items() if v}}
        names = sorted((n for n in env if n.startswith("GEMINI_API_KEY")), key=lambda n: (len(n), n)) + ["GOOGLE_API_KEY"]
        keys = [k for k in (env.get(n) for n in names) if k]
        if not keys:
            raise RuntimeError("GEMINI_API_KEY is not set. Copy .env.example to .env and add your key.")
        self._types = types
        self.clients = [genai.Client(api_key=k, http_options=types.HttpOptions(timeout=int(timeout_s * 1000)))
                        for k in dict.fromkeys(keys)]
        self.slot = 0  # index of the key currently in use
        self.model = os.environ.get("LLM_MODEL") or model
        self.max_tokens, self.temperature = max_tokens, temperature
        self.max_retries, self.interval = max_retries, request_interval_s
        self.temperature_dropped = False
        self._last = 0.0

    def complete(self, prompt: str, pages: list[Page], context: Optional[dict] = None) -> LLMResponse:
        t = self._types
        parts = []
        for p in pages:
            if len(pages) > 1:
                parts.append(t.Part.from_text(text=f"Page {p.index} of {len(pages)}:"))
            parts.append(t.Part.from_bytes(data=p.data, mime_type=p.media_type))
        parts.append(t.Part.from_text(text=USER_INSTRUCTION))
        cfg = t.GenerateContentConfig(system_instruction=prompt, max_output_tokens=self.max_tokens,
                                      temperature=self.temperature)
        t0 = time.perf_counter()
        for attempt in range(self.max_retries + len(self.clients)):
            wait = self.interval - (time.monotonic() - self._last)  # free-tier rate limit throttle
            if wait > 0:
                time.sleep(wait)
            self._last = time.monotonic()
            try:
                resp = self.clients[self.slot].models.generate_content(model=self.model, contents=parts, config=cfg)
                um = resp.usage_metadata
                usage = {"key_slot": self.slot + 1,
                         "input_tokens": getattr(um, "prompt_token_count", None),
                         "output_tokens": getattr(um, "candidates_token_count", None),
                         "thinking_tokens": getattr(um, "thoughts_token_count", None),
                         "finish_reason": str(resp.candidates[0].finish_reason) if resp.candidates else None}
                return LLMResponse(resp.text, None, None, time.perf_counter() - t0, self.model, usage)
            except Exception as exc:  # recorded, never raised
                code = getattr(exc, "code", None)
                msg = str(exc)
                if code == 429 and ("per day" in msg.lower() or "perday" in msg.lower()):
                    if self.slot + 1 < len(self.clients):  # this key's daily quota is gone: use the next key
                        self.slot += 1
                        print(f"  [daily quota used up on key {self.slot}; switching to key {self.slot + 1}]")
                        continue
                    # all keys exhausted: retrying is pointless, the runner stops and can resume later
                    return LLMResponse(None, msg[:1500], "DailyQuotaExceeded", time.perf_counter() - t0, self.model)
                if code == 403 and self.slot > 0:
                    # a fallback key that cannot be used (e.g. its project has no free tier / billing off)
                    if self.slot + 1 < len(self.clients):  # skip it and try the next key
                        self.slot += 1
                        print(f"  [key {self.slot} unusable (403); switching to key {self.slot + 1}]")
                        continue
                    # no usable key left: stop cleanly instead of saving every invoice as a failed request
                    return LLMResponse(None, f"fallback key {self.slot + 1} unusable: {msg[:300]}", "DailyQuotaExceeded",
                                       time.perf_counter() - t0, self.model)
                if code in (429, 500, 503, 504) and attempt < self.max_retries + len(self.clients) - 1:
                    time.sleep(min(60, 8 * 2 ** attempt))  # back off, then retry
                    continue
                return LLMResponse(None, msg[:1500], type(exc).__name__, time.perf_counter() - t0, self.model)


class OpenAICompatClient:
    """Any OpenAI-compatible chat API with image input: Mistral, OpenRouter, Groq, GitHub Models, NVIDIA NIM...
    Configure provider/base_url/api_key_env/name in config.yaml; the key comes from that environment variable."""

    def __init__(self, model: str, base_url: str, api_key_env: str, max_tokens: int = 4096,
                 temperature: Optional[float] = 0, timeout_s: float = 120, max_retries: int = 3,
                 request_interval_s: float = 0):
        import openai

        key = os.environ.get(api_key_env)
        if not key:
            raise RuntimeError(f"{api_key_env} is not set. Add it to .env (see .env.example).")
        self.client = openai.OpenAI(api_key=key, base_url=base_url, timeout=timeout_s, max_retries=max_retries)
        self.model = os.environ.get("LLM_MODEL") or model
        self.max_tokens, self.temperature, self.interval = max_tokens, temperature, request_interval_s
        self.temperature_dropped = False
        self._last = 0.0

    def complete(self, prompt: str, pages: list[Page], context: Optional[dict] = None) -> LLMResponse:
        content = []
        for p in pages:
            if len(pages) > 1:
                content.append({"type": "text", "text": f"Page {p.index} of {len(pages)}:"})
            b64 = base64.b64encode(p.data).decode()
            content.append({"type": "image_url", "image_url": {"url": f"data:{p.media_type};base64,{b64}"}})
        content.append({"type": "text", "text": USER_INSTRUCTION})
        kwargs = dict(model=self.model, max_tokens=self.max_tokens,
                      messages=[{"role": "system", "content": prompt}, {"role": "user", "content": content}])
        if self.temperature is not None:
            kwargs["temperature"] = self.temperature
        wait = self.interval - (time.monotonic() - self._last)  # free-tier rate limit throttle
        if wait > 0:
            time.sleep(wait)
        self._last = time.monotonic()
        t0 = time.perf_counter()
        try:
            resp = self.client.chat.completions.create(**kwargs)
            text = resp.choices[0].message.content
            if isinstance(text, list):  # some providers return content chunks
                text = "".join(getattr(c, "text", None) or (c.get("text", "") if isinstance(c, dict) else "") for c in text)
            u = resp.usage
            usage = {"input_tokens": getattr(u, "prompt_tokens", None), "output_tokens": getattr(u, "completion_tokens", None),
                     "finish_reason": resp.choices[0].finish_reason}
            return LLMResponse(text, None, None, time.perf_counter() - t0, self.model, usage)
        except Exception as exc:  # recorded, never raised
            msg = str(exc)
            low = msg.lower()
            if getattr(exc, "status_code", None) == 429 and any(k in low for k in ("per day", "per-day", "perday", "daily")):
                return LLMResponse(None, msg[:1500], "DailyQuotaExceeded", time.perf_counter() - t0, self.model)
            return LLMResponse(None, msg[:1500], type(exc).__name__, time.perf_counter() - t0, self.model)


class MockClient:
    """Deterministic fake model that perturbs the expected answer. For pipeline/dashboard testing only."""

    model = "mock-simulator"
    temperature_dropped = False

    def complete(self, prompt: str, pages: list[Page], context: Optional[dict] = None) -> LLMResponse:
        ctx = context or {}
        expected = ctx["expected"]
        version = ctx.get("prompt_version", "baseline")
        rng = random.Random(zlib.crc32(f"{ctx.get('case_id')}|{version}".encode()))
        improved = version == "improved"
        p_wrong, p_null, p_fill = (0.04, 0.03, 0.05) if improved else (0.09, 0.05, 0.25)
        out = {}
        for f in FIELDS:
            v = expected.get(f)
            r = rng.random()
            if v is None:
                out[f] = "2026-01-15" if (r < p_fill and "date" in f) else ("0.00" if r < p_fill else None)
            elif r < p_null:
                out[f] = None
            elif r < p_null + p_wrong:
                out[f] = v[:-1] + str((int(v[-1]) + 1) % 10) if v[-1].isdigit() else v + "X"
            else:
                out[f] = v
        r = rng.random()
        text = json.dumps(out)
        if r < (0.01 if improved else 0.04):
            text = "I could not read this invoice clearly, sorry."
        elif r < (0.02 if improved else 0.07):
            out.pop("due_date", None)
            text = json.dumps(out)
        latency = round(rng.uniform(1.5, 4.5), 3)
        return LLMResponse(text, None, None, latency, self.model, {"simulated": True})


def make_client(cfg: dict, mock: bool = False):
    if mock:
        return MockClient()
    m = cfg["model"]
    if m.get("provider") == "openai_compatible":
        return OpenAICompatClient(m["name"], m["base_url"], m["api_key_env"], m.get("max_tokens", 4096), m.get("temperature"),
                                  m.get("timeout_s", 120), m.get("max_retries", 3), m.get("request_interval_s", 0))
    if m.get("provider") == "gemini":
        return GeminiClient(m["name"], m.get("max_tokens", 4096), m.get("temperature"), m.get("timeout_s", 120),
                            m.get("max_retries", 3), m.get("request_interval_s", 0))
    return AnthropicClient(m["name"], m.get("max_tokens", 1024), m.get("temperature"),
                           m.get("timeout_s", 120), m.get("max_retries", 3))
