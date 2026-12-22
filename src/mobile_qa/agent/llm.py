"""LLM client abstraction and Google Gemini structured-output implementation."""

from __future__ import annotations

import base64
import re
import time
from collections import deque
from collections.abc import Callable
from pathlib import Path
from typing import Generic, Protocol, TypeVar

import requests
from google import genai
from google.genai import types
from pydantic import BaseModel

from mobile_qa.models import AgentAction

T = TypeVar("T", bound=BaseModel)

_TRANSIENT_KEYWORDS = (
    "429",
    "503",
    "resource_exhausted",
    "unavailable",
    "quota",
    "rate limit",
    "rate_limit",
    "timed out",
    "timeout",
    "temporarily",
)


class StructuredLLMResponse(BaseModel, Generic[T]):
    """Generic structured LLM output with usage telemetry."""

    data: T
    input_tokens: int = 0
    output_tokens: int = 0
    latency_sec: float = 0.0


class LLMResponse(BaseModel):
    """Structured LLM decision along with usage telemetry."""

    action: AgentAction
    input_tokens: int = 0
    output_tokens: int = 0
    latency_sec: float = 0.0


class BaseLLMClient(Protocol):
    """Minimal provider-agnostic interface for choosing the next QA action."""

    def decide_action(
        self,
        system_prompt: str,
        user_prompt: str,
        screenshot_path: Path | None = None,
    ) -> LLMResponse: ...


def _is_transient_error(exc: Exception) -> bool:
    if isinstance(exc, (TimeoutError, ConnectionError)):
        return True
    msg = str(exc).lower()
    return any(keyword in msg for keyword in _TRANSIENT_KEYWORDS)


class SlidingWindowRateLimiter:
    """Rolling-window RPM limiter with an optional minimum gap between requests."""

    def __init__(
        self,
        max_requests: int = 14,
        window_sec: float = 61.0,
        min_interval_sec: float = 0.2,
        clock: Callable[[], float] = time.monotonic,
        sleeper: Callable[[float], None] = time.sleep,
    ) -> None:
        self.max_requests = max_requests
        self.window_sec = window_sec
        self.min_interval_sec = max(0.0, min_interval_sec)
        self._clock = clock
        self._sleeper = sleeper
        self._timestamps: deque[float] = deque()

    def _prune(self, now: float) -> None:
        cutoff = now - self.window_sec
        while self._timestamps and self._timestamps[0] <= cutoff:
            self._timestamps.popleft()

    def acquire(self) -> float:
        """Block only as long as needed to stay within RPM and min_interval limits."""
        slept = 0.0
        now = self._clock()

        if self.min_interval_sec > 0 and self._timestamps:
            gap = self.min_interval_sec - (now - self._timestamps[-1])
            if gap > 0:
                self._sleeper(gap)
                slept += gap
                now = self._clock()

        if self.max_requests > 0:
            self._prune(now)
            if len(self._timestamps) >= self.max_requests:
                wait = self.window_sec - (now - self._timestamps[0])
                if wait > 0:
                    self._sleeper(wait)
                    slept += wait
                    now = self._clock()
                self._prune(now)

        self._timestamps.append(now)
        return slept


class GeminiClient:
    """Gemini client using native Pydantic structured outputs and retry pacing."""

    def __init__(
        self,
        api_key: str,
        model: str = "gemini-2.5-flash",
        min_interval_sec: float = 0.2,
        max_retries: int = 4,
        thinking_budget: int = 0,
        max_rpm: int = 14,
    ) -> None:
        self.model = model
        self.min_interval_sec = max(0.0, min_interval_sec)
        self.max_retries = max(1, max_retries)
        self.thinking_budget = thinking_budget
        self.max_rpm = max_rpm
        self._client = genai.Client(api_key=api_key)
        self._rate_limiter = SlidingWindowRateLimiter(
            max_requests=max_rpm,
            window_sec=61.0,
            min_interval_sec=self.min_interval_sec,
        )

    def _pace_request(self) -> None:
        self._rate_limiter.acquire()

    def _build_contents(self, user_prompt: str, screenshot_path: Path | None):
        if screenshot_path is not None and screenshot_path.is_file():
            image_bytes = screenshot_path.read_bytes()
            image_part = types.Part.from_bytes(data=image_bytes, mime_type="image/png")
            return [user_prompt, image_part]
        return user_prompt

    def _parse_model(self, response, response_model: type[T]) -> T:
        parsed = getattr(response, "parsed", None)
        if isinstance(parsed, response_model):
            return parsed
        if isinstance(parsed, dict):
            return response_model.model_validate(parsed)
        text = getattr(response, "text", None) or ""
        if not text.strip():
            raise ValueError("Gemini returned an empty response body.")
        return response_model.model_validate_json(text)

    def generate_structured(
        self,
        system_prompt: str,
        user_prompt: str,
        response_model: type[T],
        screenshot_path: Path | None = None,
        think_override: bool | None = None,
        num_predict_override: int | None = None,
        num_ctx_override: int | None = None,
    ) -> StructuredLLMResponse[T]:
        """Request any Pydantic-validated structured output from Gemini."""
        if think_override is False:
            effective_budget = 0
        elif think_override is True:
            effective_budget = max(self.thinking_budget, 512)
        else:
            effective_budget = self.thinking_budget

        config = types.GenerateContentConfig(
            system_instruction=system_prompt,
            temperature=0.2,
            response_mime_type="application/json",
            response_schema=response_model,
            thinking_config=types.ThinkingConfig(thinking_budget=effective_budget),
        )
        contents = self._build_contents(user_prompt, screenshot_path)

        last_exc: Exception | None = None
        for attempt in range(self.max_retries):
            self._pace_request()
            start = time.monotonic()
            try:
                response = self._client.models.generate_content(
                    model=self.model,
                    contents=contents,
                    config=config,
                )
                latency = time.monotonic() - start

                data = self._parse_model(response, response_model)
                usage = getattr(response, "usage_metadata", None)
                input_tokens = int(getattr(usage, "prompt_token_count", 0) or 0)
                output_tokens = int(getattr(usage, "candidates_token_count", 0) or 0)

                return StructuredLLMResponse[T](
                    data=data,
                    input_tokens=input_tokens,
                    output_tokens=output_tokens,
                    latency_sec=latency,
                )
            except Exception as exc:
                last_exc = exc
                if attempt + 1 < self.max_retries and _is_transient_error(exc):
                    backoff = 4.0 * (2**attempt)
                    time.sleep(backoff)
                    continue
                raise

        assert last_exc is not None
        raise last_exc

    def decide_action(
        self,
        system_prompt: str,
        user_prompt: str,
        screenshot_path: Path | None = None,
        think_override: bool | None = None,
    ) -> LLMResponse:
        """Request the next structured AgentAction from Gemini with retry backoff."""
        resp = self.generate_structured(
            system_prompt=system_prompt,
            user_prompt=user_prompt,
            response_model=AgentAction,
            screenshot_path=screenshot_path,
            think_override=think_override,
        )
        return LLMResponse(
            action=resp.data,
            input_tokens=resp.input_tokens,
            output_tokens=resp.output_tokens,
            latency_sec=resp.latency_sec,
        )


_THINK_TAG_RE = re.compile(r"<think>.*?</think>", re.DOTALL | re.IGNORECASE)
_CODE_FENCE_RE = re.compile(r"^```(?:json)?\s*|\s*```$", re.IGNORECASE)


def _clean_json_text(raw: str) -> str:
    """Strip optional <think> blocks and markdown code fences around JSON."""
    cleaned = _THINK_TAG_RE.sub("", raw or "").strip()
    cleaned = _CODE_FENCE_RE.sub("", cleaned).strip()
    return cleaned


def check_ollama_status(
    base_url: str = "http://127.0.0.1:11434",
    timeout_sec: float = 3.0,
) -> tuple[bool, list[str]]:
    """Return (reachable, installed_model_names) for a local Ollama server."""
    url = f"{base_url.rstrip('/')}/api/tags"
    try:
        resp = requests.get(url, timeout=timeout_sec)
        if resp.status_code != 200:
            return False, []
        data = resp.json()
        models = [m.get("name", "") for m in data.get("models", []) if m.get("name")]
        return True, models
    except Exception:
        return False, []


class OllamaClient:
    """Local Ollama client supporting reasoning (`think`) and JSON schema outputs."""

    def __init__(
        self,
        model: str = "qwen3:8b",
        base_url: str = "http://127.0.0.1:11434",
        think: bool = True,
        num_ctx: int = 4096,
        num_predict: int = 768,
        timeout_sec: float = 120.0,
        max_retries: int = 2,
    ) -> None:
        self.model = model
        self.base_url = base_url.rstrip("/")
        self.think = think
        self.num_ctx = num_ctx
        self.num_predict = num_predict
        self.timeout_sec = timeout_sec
        self.max_retries = max(1, max_retries)

    def generate_structured(
        self,
        system_prompt: str,
        user_prompt: str,
        response_model: type[T],
        screenshot_path: Path | None = None,
        think_override: bool | None = None,
        num_predict_override: int | None = None,
        num_ctx_override: int | None = None,
    ) -> StructuredLLMResponse[T]:
        """Request any Pydantic-validated structured output from the local Ollama server."""
        effective_think = self.think if think_override is None else think_override
        if num_predict_override is not None:
            effective_predict = num_predict_override
        else:
            effective_predict = self.num_predict if effective_think else min(self.num_predict, 256)
        effective_ctx = num_ctx_override if num_ctx_override is not None else self.num_ctx

        user_message: dict = {"role": "user", "content": user_prompt}
        if screenshot_path is not None and screenshot_path.is_file():
            user_message["images"] = [
                base64.b64encode(screenshot_path.read_bytes()).decode("ascii")
            ]

        url = f"{self.base_url}/api/chat"
        last_exc: Exception | None = None
        for attempt in range(self.max_retries):
            payload = {
                "model": self.model,
                "stream": False,
                "think": effective_think,
                "format": response_model.model_json_schema(),
                "options": {
                    "temperature": 0.2,
                    "num_ctx": effective_ctx,
                    "num_predict": effective_predict,
                },
                "messages": [
                    {"role": "system", "content": system_prompt},
                    user_message,
                ],
            }
            start = time.monotonic()
            try:
                resp = requests.post(url, json=payload, timeout=self.timeout_sec)
                resp.raise_for_status()
                latency = time.monotonic() - start
                data = resp.json()

                raw_content = (data.get("message") or {}).get("content", "")
                cleaned = _clean_json_text(raw_content)
                if not cleaned:
                    if effective_think and attempt + 1 < self.max_retries:
                        # Thinking consumed num_predict without emitting JSON; retry fast.
                        effective_think = False
                        effective_predict = max(effective_predict, 1024)
                        last_exc = ValueError("Ollama returned an empty message.content body.")
                        continue
                    raise ValueError("Ollama returned an empty message.content body.")
                parsed = response_model.model_validate_json(cleaned)

                input_tokens = int(data.get("prompt_eval_count") or 0)
                output_tokens = int(data.get("eval_count") or 0)
                return StructuredLLMResponse[T](
                    data=parsed,
                    input_tokens=input_tokens,
                    output_tokens=output_tokens,
                    latency_sec=latency,
                )
            except Exception as exc:
                last_exc = exc
                if attempt + 1 < self.max_retries:
                    time.sleep(1.0)
                    continue
                raise

        assert last_exc is not None
        raise last_exc

    def decide_action(
        self,
        system_prompt: str,
        user_prompt: str,
        screenshot_path: Path | None = None,
        think_override: bool | None = None,
    ) -> LLMResponse:
        """Request the next structured AgentAction from the local Ollama server."""
        resp = self.generate_structured(
            system_prompt=system_prompt,
            user_prompt=user_prompt,
            response_model=AgentAction,
            screenshot_path=screenshot_path,
            think_override=think_override,
        )
        return LLMResponse(
            action=resp.data,
            input_tokens=resp.input_tokens,
            output_tokens=resp.output_tokens,
            latency_sec=resp.latency_sec,
        )
