"""Unit tests for AgentRunner Observe -> Decide -> Act -> Verify loop."""

from __future__ import annotations

import json
from pathlib import Path

from rich.console import Console

from mobile_qa.agent.llm import LLMResponse
from mobile_qa.agent.runner import AgentRunner
from mobile_qa.config import Settings
from mobile_qa.models import AgentAction, Bounds, CrashEvent, ScreenState, UIElement


def _screen(
    screen_hash: str,
    activity: str,
    text: str = "Next",
    package: str = "com.example.app",
    content_hash: str = "",
    visible_texts: list[str] | None = None,
) -> ScreenState:
    return ScreenState(
        package_name=package,
        activity_name=activity,
        screen_hash=screen_hash,
        content_hash=content_hash or screen_hash,
        elements=[
            UIElement(
                index=0,
                class_name="Button",
                resource_id="btn_next",
                text=text,
                clickable=True,
                bounds=Bounds(left=0, top=0, right=200, bottom=100),
            )
        ],
        visible_texts=visible_texts or [],
    )


class FakeDevice:
    def __init__(self, screens: list[ScreenState], running_seq: list[bool] | None = None) -> None:
        self.serial = "emulator-5554"
        self.adb_path = "adb"
        self._screens = list(screens)
        self._idx = 0
        self._running_seq = list(running_seq) if running_seq is not None else []
        self.launched_count = 0
        self.dump_count = 0
        self.executed: list[AgentAction] = []
        self.screenshots: list[Path] = []

    def launch_app(self, package_name: str, clear_data: bool = False, wait_sec: float = 0.0) -> None:
        self.launched_count += 1

    def get_screen_state(self, max_elements: int = 80) -> ScreenState:
        self.dump_count += 1
        screen = self._screens[min(self._idx, len(self._screens) - 1)]
        if self._idx < len(self._screens) - 1:
            self._idx += 1
        return screen

    def execute_action(self, action: AgentAction, screen: ScreenState, target_package: str | None = None) -> str:
        self.executed.append(action)
        return f"{action.action}(el={action.element_id})"

    def is_app_running(self, package_name: str) -> bool:
        if self._running_seq:
            return self._running_seq.pop(0)
        return True

    def screenshot(self, output_path: Path) -> Path:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_bytes(b"fake-png")
        self.screenshots.append(output_path)
        return output_path


class FakeLLM:
    def __init__(self, responses: list[LLMResponse]) -> None:
        self._responses = list(responses)
        self.calls = 0

    def decide_action(self, system_prompt: str, user_prompt: str, screenshot_path: Path | None = None) -> LLMResponse:
        resp = self._responses[min(self.calls, len(self._responses) - 1)]
        self.calls += 1
        return resp


class FakeLogcat:
    def __init__(self, events_by_drain: list[list[CrashEvent]] | None = None) -> None:
        self._queue = list(events_by_drain) if events_by_drain is not None else []
        self.started = False
        self.stopped = False

    def start(self, clear_first: bool = True) -> None:
        self.started = True

    def drain_events(self) -> list[CrashEvent]:
        if self._queue:
            return self._queue.pop(0)
        return []

    def stop(self) -> None:
        self.stopped = True


def test_runner_normal_exploration_writes_trace_and_metrics(tmp_path: Path) -> None:
    device = FakeDevice(
        screens=[
            _screen("h1", ".Main"),
            _screen("h2", ".Detail"),
            _screen("h3", ".Cart"),
        ]
    )
    llm = FakeLLM(
        [
            LLMResponse(
                action=AgentAction(action="tap", element_id=0, test_category="exploration", rationale="Open item"),
                input_tokens=100,
                output_tokens=20,
            ),
            LLMResponse(
                action=AgentAction(action="tap", element_id=0, test_category="happy_path", rationale="Add to cart"),
                input_tokens=120,
                output_tokens=25,
            ),
        ]
    )
    logcat = FakeLogcat()
    settings = Settings(runs_dir=tmp_path, step_delay_sec=0.0)

    runner = AgentRunner(
        device=device,
        llm_client=llm,
        package_name="com.example.app",
        settings=settings,
        max_steps=2,
        console=Console(quiet=True),
        logcat_monitor=logcat,
    )
    run_dir, metrics = runner.run()

    assert logcat.started and logcat.stopped
    # Single XML dump reuse: 1 initial + 1 per step = 3 dumps for 2 steps
    assert device.dump_count == 3
    assert metrics.total_steps == 2
    assert metrics.api_calls == 2
    assert metrics.total_input_tokens == 220
    assert metrics.total_output_tokens == 45
    assert metrics.unique_screens == 3
    assert metrics.unique_activities == 3
    assert metrics.unique_crashes == 0
    assert metrics.total_crashes == 0

    trace_lines = (run_dir / "trace.jsonl").read_text(encoding="utf-8").strip().splitlines()
    assert len(trace_lines) == 2
    first_rec = json.loads(trace_lines[0])
    assert first_rec["ui_changed"] is True

    saved_metrics = json.loads((run_dir / "metrics.json").read_text(encoding="utf-8"))
    assert saved_metrics["total_steps"] == 2


def test_runner_detects_content_change_and_system_dialog_in_visible_texts(tmp_path: Path) -> None:
    device = FakeDevice(
        screens=[
            _screen("h1", ".Checkout", content_hash="c1", visible_texts=["Shipping"]),
            _screen(
                "h1",
                ".Checkout",
                content_hash="c2",
                visible_texts=["Shipping", "Please provide your full name"],
            ),
            _screen(
                "h1",
                ".Checkout",
                content_hash="c3",
                visible_texts=["Demo App keeps stopping"],
            ),
        ]
    )
    llm = FakeLLM(
        [
            LLMResponse(action=AgentAction(action="tap", element_id=0, test_category="validation")),
            LLMResponse(action=AgentAction(action="tap", element_id=0, test_category="exploration")),
        ]
    )
    logcat = FakeLogcat()
    settings = Settings(runs_dir=tmp_path, step_delay_sec=0.0)

    runner = AgentRunner(
        device=device,
        llm_client=llm,
        package_name="com.example.app",
        settings=settings,
        max_steps=2,
        console=Console(quiet=True),
        logcat_monitor=logcat,
    )
    run_dir, metrics = runner.run()

    trace_lines = [json.loads(line) for line in (run_dir / "trace.jsonl").read_text(encoding="utf-8").splitlines()]
    assert trace_lines[0]["ui_changed"] is True
    assert trace_lines[0]["screen_before_hash"] == trace_lines[0]["screen_after_hash"]
    assert metrics.unique_crashes == 1
    assert trace_lines[1]["crashes"][0]["kind"] == "system_dialog"


def test_runner_captures_crash_screenshot_and_restarts(tmp_path: Path) -> None:
    crash = CrashEvent(
        kind="fatal_exception",
        package_name="com.example.app",
        summary="NullPointerException",
        stack_trace="FATAL EXCEPTION",
        signature="deadbeef0001",
    )
    device = FakeDevice(screens=[_screen("h1", ".Main"), _screen("h1", ".Main")])
    llm = FakeLLM(
        [
            LLMResponse(
                action=AgentAction(action="tap", element_id=0),
                input_tokens=50,
                output_tokens=10,
            )
        ]
    )
    logcat = FakeLogcat(events_by_drain=[[crash]])
    settings = Settings(runs_dir=tmp_path, step_delay_sec=0.0)

    runner = AgentRunner(
        device=device,
        llm_client=llm,
        package_name="com.example.app",
        settings=settings,
        max_steps=1,
        console=Console(quiet=True),
        logcat_monitor=logcat,
    )
    run_dir, metrics = runner.run()

    assert metrics.unique_crashes == 1
    assert metrics.total_crashes == 1
    # Initial launch + restart after crash
    assert device.launched_count == 2
    assert (run_dir / "screenshots" / "crash_step_1.png").exists()
    assert (run_dir / "screenshots" / "screen_h1.png").exists()


def test_runner_handles_invalid_element_id_safely(tmp_path: Path) -> None:
    device = FakeDevice(screens=[_screen("h1", ".Main"), _screen("h1", ".Main")])
    llm = FakeLLM(
        [
            LLMResponse(
                action=AgentAction(action="tap", element_id=99),
                input_tokens=40,
                output_tokens=10,
            )
        ]
    )
    logcat = FakeLogcat()
    settings = Settings(runs_dir=tmp_path, step_delay_sec=0.0)

    runner = AgentRunner(
        device=device,
        llm_client=llm,
        package_name="com.example.app",
        settings=settings,
        max_steps=1,
        console=Console(quiet=True),
        logcat_monitor=logcat,
    )
    _, metrics = runner.run()

    assert metrics.total_steps == 1
    assert device.executed[0].action == "back"
    assert device.executed[0].test_category == "recovery"
