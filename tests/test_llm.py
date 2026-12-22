"""Unit tests for SlidingWindowRateLimiter and OllamaClient."""

import json

import pytest
import requests

from mobile_qa.agent.llm import OllamaClient, SlidingWindowRateLimiter


def _make_fake_clock(start: float = 100.0):
    now = [start]
    sleeps: list[float] = []

    def clock() -> float:
        return now[0]

    def sleeper(dt: float) -> None:
        sleeps.append(dt)
        now[0] += dt

    return now, sleeps, clock, sleeper


def test_first_14_requests_do_not_wait_on_window() -> None:
    now, sleeps, clock, sleeper = _make_fake_clock()
    limiter = SlidingWindowRateLimiter(
        max_requests=14,
        window_sec=61.0,
        min_interval_sec=0.0,
        clock=clock,
        sleeper=sleeper,
    )

    for _ in range(14):
        assert limiter.acquire() == 0.0
        now[0] += 1.0

    assert sleeps == []


def test_15th_request_waits_exact_remaining_window() -> None:
    now, sleeps, clock, sleeper = _make_fake_clock(start=0.0)
    limiter = SlidingWindowRateLimiter(
        max_requests=14,
        window_sec=61.0,
        min_interval_sec=0.0,
        clock=clock,
        sleeper=sleeper,
    )

    for _ in range(14):
        limiter.acquire()
        now[0] += 2.0  # 14th acquired at t=26, now is t=28

    waited = limiter.acquire()
    # First request was at t=0; window expires at t=61 -> must wait 61 - 28 = 33s
    assert waited == pytest.approx(33.0)
    assert sleeps == [pytest.approx(33.0)]
    assert now[0] == pytest.approx(61.0)


def test_requests_after_window_expires_do_not_sleep() -> None:
    now, sleeps, clock, sleeper = _make_fake_clock(start=0.0)
    limiter = SlidingWindowRateLimiter(
        max_requests=14,
        window_sec=61.0,
        min_interval_sec=0.0,
        clock=clock,
        sleeper=sleeper,
    )

    for _ in range(14):
        limiter.acquire()

    now[0] += 62.0
    assert limiter.acquire() == 0.0
    assert sleeps == []


def test_zero_max_requests_disables_window_limit() -> None:
    now, sleeps, clock, sleeper = _make_fake_clock(start=0.0)
    limiter = SlidingWindowRateLimiter(
        max_requests=0,
        window_sec=61.0,
        min_interval_sec=0.0,
        clock=clock,
        sleeper=sleeper,
    )

    for _ in range(30):
        assert limiter.acquire() == 0.0

    assert sleeps == []


class _FakeResponse:
    def __init__(self, body: dict, status_code: int = 200) -> None:
        self._body = body
        self.status_code = status_code

    def raise_for_status(self) -> None:
        if self.status_code >= 400:
            raise requests.HTTPError(f"HTTP {self.status_code}")

    def json(self) -> dict:
        return self._body


def test_ollama_client_parses_standard_chat_response(monkeypatch: pytest.MonkeyPatch) -> None:
    def fake_post(url: str, json: dict, timeout: float):
        assert url == "http://127.0.0.1:11434/api/chat"
        return _FakeResponse(
            {
                "message": {
                    "content": '{"action":"tap","element_id":2,"text":null,"direction":null,"test_category":"exploration","rationale":"Open cart"}'
                },
                "prompt_eval_count": 321,
                "eval_count": 45,
            }
        )

    monkeypatch.setattr(requests, "post", fake_post)
    client = OllamaClient(model="qwen3:8b", think=True)
    resp = client.decide_action("sys", "user")

    assert resp.action.action == "tap"
    assert resp.action.element_id == 2
    assert resp.action.rationale == "Open cart"
    assert resp.input_tokens == 321
    assert resp.output_tokens == 45


def test_ollama_client_cleans_think_tags_and_code_fences(monkeypatch: pytest.MonkeyPatch) -> None:
    raw = (
        "<think>Checking which button to press next.</think>\n"
        "```json\n"
        '{"action":"back","element_id":null,"text":null,"direction":null,"test_category":"recovery","rationale":"Return to catalog"}\n'
        "```"
    )

    def fake_post(url: str, json: dict, timeout: float):
        return _FakeResponse({"message": {"content": raw}, "prompt_eval_count": 100, "eval_count": 20})

    monkeypatch.setattr(requests, "post", fake_post)
    client = OllamaClient(model="qwen3:8b", think=True)
    resp = client.decide_action("sys", "user")

    assert resp.action.action == "back"
    assert resp.action.test_category == "recovery"


def test_ollama_client_sends_schema_format_and_think_flag(monkeypatch: pytest.MonkeyPatch) -> None:
    captured: dict = {}

    def fake_post(url: str, json: dict, timeout: float):
        captured["payload"] = json
        return _FakeResponse(
            {
                "message": {
                    "content": '{"action":"wait","element_id":null,"text":null,"direction":null,"test_category":"exploration","rationale":"Wait for load"}'
                },
                "prompt_eval_count": 50,
                "eval_count": 10,
            }
        )

    monkeypatch.setattr(requests, "post", fake_post)
    client = OllamaClient(model="qwen3:8b", think=True)
    client.decide_action("sys prompt", "user prompt")

    payload = captured["payload"]
    assert payload["model"] == "qwen3:8b"
    assert payload["stream"] is False
    assert payload["think"] is True
    assert payload["options"]["num_ctx"] == 4096
    assert payload["options"]["num_predict"] == 768
    assert isinstance(payload["format"], dict)
    assert "properties" in payload["format"]
    assert "action" in payload["format"]["properties"]
    assert json.loads(json.dumps(payload["format"])) == payload["format"]


def test_ollama_client_falls_back_to_no_think_on_empty_content(monkeypatch: pytest.MonkeyPatch) -> None:
    seen_think_flags: list[bool] = []
    seen_predict: list[int] = []

    def fake_post(url: str, json: dict, timeout: float):
        seen_think_flags.append(json["think"])
        seen_predict.append(json["options"]["num_predict"])
        if len(seen_think_flags) == 1:
            return _FakeResponse({"message": {"content": ""}, "prompt_eval_count": 200, "eval_count": 768})
        return _FakeResponse(
            {
                "message": {
                    "content": '{"action":"back","element_id":null,"text":null,"direction":null,"test_category":"recovery","rationale":"Fallback ok"}'
                },
                "prompt_eval_count": 200,
                "eval_count": 30,
            }
        )

    monkeypatch.setattr(requests, "post", fake_post)
    client = OllamaClient(model="qwen3:8b", think=True, max_retries=2)
    resp = client.decide_action("sys", "user")

    assert seen_think_flags == [True, False]
    assert seen_predict[1] >= 1024
    assert resp.action.action == "back"
