"""Unit tests for the Two-Stage QA architecture (Fast Explorer + Post-Run Auditor)."""

from __future__ import annotations

import json
from pathlib import Path

from rich.console import Console

from mobile_qa.agent.auditor import SessionAuditor, audit_run_dir, build_audit_prompt
from mobile_qa.agent.llm import StructuredLLMResponse
from mobile_qa.agent.runner import AgentRunner
from mobile_qa.config import Settings
from mobile_qa.models import (
    AgentAction,
    AuditBugFinding,
    Bounds,
    ScreenSnapshot,
    ScreenState,
    SessionAuditDecision,
    SessionLog,
    SessionStepLog,
    StateDiff,
    UIElement,
)
from mobile_qa.reporting.reporter import rebuild_report_from_dir


def _rich_screen(
    screen_hash: str,
    activity: str = ".MainActivity",
    content_hash: str = "",
    visible_texts: list[str] | None = None,
) -> ScreenState:
    return ScreenState(
        package_name="com.example.shop",
        activity_name=activity,
        screen_hash=screen_hash,
        content_hash=content_hash or screen_hash,
        elements=[
            UIElement(
                index=0,
                class_name="Button",
                resource_id="submit_btn",
                text="Submit",
                clickable=True,
                bounds=Bounds(left=0, top=0, right=200, bottom=100),
            ),
            UIElement(
                index=1,
                class_name="Button",
                resource_id="next_btn",
                text="Next",
                clickable=True,
                bounds=Bounds(left=210, top=0, right=400, bottom=100),
            ),
        ],
        visible_texts=visible_texts or [],
    )


class FakeDevice:
    def __init__(self, screens: list[ScreenState]) -> None:
        self.serial = "emulator-5554"
        self.adb_path = "adb"
        self._screens = list(screens)
        self._idx = 0
        self.screenshots: list[Path] = []

    def launch_app(self, package_name: str, clear_data: bool = False, wait_sec: float = 0.0) -> None:
        pass

    def get_screen_state(self, max_elements: int = 80) -> ScreenState:
        screen = self._screens[min(self._idx, len(self._screens) - 1)]
        if self._idx < len(self._screens) - 1:
            self._idx += 1
        return screen

    def execute_action(self, action: AgentAction, screen: ScreenState, target_package: str | None = None) -> str:
        return f"{action.action}(el={action.element_id})"

    def is_app_running(self, package_name: str) -> bool:
        return True

    def screenshot(self, output_path: Path) -> Path:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_bytes(b"fake-png")
        self.screenshots.append(output_path)
        return output_path


class FakeLogcat:
    def start(self, clear_first: bool = True) -> None:
        pass

    def drain_events(self):
        return []

    def stop(self) -> None:
        pass


class FakeTwoStageLLM:
    def __init__(self, actions: list[AgentAction], audit_decision: SessionAuditDecision) -> None:
        self.actions = list(actions)
        self.audit_decision = audit_decision
        self.calls: list[tuple[str, bool | None]] = []

    def generate_structured(
        self,
        system_prompt: str,
        user_prompt: str,
        response_model,
        screenshot_path: Path | None = None,
        think_override: bool | None = None,
        num_predict_override: int | None = None,
        num_ctx_override: int | None = None,
    ):
        self.calls.append((response_model.__name__, think_override))
        if response_model is AgentAction:
            action = self.actions.pop(0)
            return StructuredLLMResponse(data=action, input_tokens=80, output_tokens=20)
        if response_model is SessionAuditDecision:
            assert num_predict_override == 2560
            return StructuredLLMResponse(data=self.audit_decision, input_tokens=500, output_tokens=150)
        raise AssertionError(f"Unexpected model: {response_model}")

    def decide_action(self, system_prompt: str, user_prompt: str, screenshot_path: Path | None = None):
        raise AssertionError("Should use generate_structured when available")


def test_two_stage_runs_fast_explore_then_single_deep_audit(tmp_path: Path) -> None:
    device = FakeDevice(
        screens=[
            _rich_screen("h1", ".Catalog", visible_texts=["Shop"]),
            _rich_screen("h2", ".Form", visible_texts=["Checkout"]),
            _rich_screen("h2", ".Form", content_hash="c2", visible_texts=["Checkout", "Order Placed"]),
        ]
    )
    audit_decision = SessionAuditDecision(
        app_summary="E-commerce demo app with catalog and checkout flow.",
        flows_tested=["Catalog -> Form -> Empty Submit"],
        bugs=[
            AuditBugFinding(
                step_index=2,
                confidence="high",
                category="validation_bypass",
                severity="high",
                title="Empty form accepted without validation error",
                expected="Show validation error",
                actual="Order Placed appeared directly",
                reasoning="Submitting empty required fields jumped to confirmation.",
            ),
            AuditBugFinding(
                step_index=1,
                confidence="low",
                category="ui_anomaly",
                severity="low",
                title="Uncertain spacing",
                expected="Normal spacing",
                actual="Not sure",
                reasoning="Low evidence.",
            ),
        ],
    )
    llm = FakeTwoStageLLM(
        actions=[
            AgentAction(action="tap", element_id=1, test_category="exploration"),
            AgentAction(action="tap", element_id=0, test_category="validation"),
        ],
        audit_decision=audit_decision,
    )
    settings = Settings(runs_dir=tmp_path, step_delay_sec=0.0)
    runner = AgentRunner(
        device=device,
        llm_client=llm,
        package_name="com.example.shop",
        settings=settings,
        max_steps=2,
        console=Console(quiet=True),
        logcat_monitor=FakeLogcat(),
        thinking_mode="two_stage",
    )

    run_dir, metrics = runner.run()

    # Exact call sequence: ALL explore actions fast (False), then ONE deep audit (True)
    assert llm.calls == [
        ("AgentAction", False),
        ("AgentAction", False),
        ("SessionAuditDecision", True),
    ]

    assert metrics.thinking_mode == "two_stage"
    assert metrics.audit_completed is True
    assert metrics.semantic_bugs_found == 1
    assert metrics.api_calls == 3

    # Screen catalog + screenshots created
    assert (run_dir / "session_log.json").is_file()
    assert (run_dir / "screenshots" / "screen_h1.png").is_file()
    assert (run_dir / "screenshots" / "screen_h2.png").is_file()
    assert (run_dir / "audit.json").is_file()

    bugs_data = json.loads((run_dir / "bugs.json").read_text(encoding="utf-8"))
    assert len(bugs_data["semantic_bugs"]) == 1
    assert bugs_data["semantic_bugs"][0]["title"] == "Empty form accepted without validation error"
    assert len(bugs_data["semantic_bugs"][0]["reproduction_steps"]) == 2

    report_text = (run_dir / "report.md").read_text(encoding="utf-8")
    assert "## 1. Koşu Özeti" in report_text
    assert "## 2. Uygulama Özeti ve Test Edilen Akışlar" in report_text
    assert "## 3. Keşfedilen Ekran Kataloğu" in report_text
    assert "Empty form accepted without validation error" in report_text
    assert "BUG-01" in report_text

    # Standalone re-audit command helper works without an emulator
    report_path, re_decision, re_bugs = audit_run_dir(run_dir, llm, think=True)
    assert report_path == run_dir / "report.md"
    assert len(re_bugs) == 1
    assert re_decision.app_summary.startswith("E-commerce")

    # Rebuild report works
    assert rebuild_report_from_dir(run_dir).is_file()


def test_build_audit_prompt_never_truncates_steps_even_with_large_catalog() -> None:
    screens = {
        f"hash{i}": ScreenSnapshot(
            screen_hash=f"hash{i}",
            activity_name=".MainActivity",
            package_name="com.example.shop",
            elements_summary=[
                f'[{j}] Button id="very_long_element_name_{i}_{j}" text="Long description text {j}" @0,0-200,100'
                for j in range(40)
            ],
            visible_texts=[f"Label {i}"],
        )
        for i in range(5)
    }
    steps = [
        SessionStepLog(
            step_index=k,
            screen_before_hash="hash0",
            activity_before=".MainActivity",
            action=AgentAction(action="tap", element_id=0),
            step_desc=f'Tap [0] Button "btn_{k} (Action {k})"',
            screen_after_hash="hash1",
            activity_after=".MainActivity",
            diff=StateDiff(screen_changed=True),
        )
        for k in range(1, 16)
    ]
    log = SessionLog(package_name="com.example.shop", screens=screens, steps=steps)

    prompt = build_audit_prompt(log, max_chars=4000)
    assert "Valid step indices: 1..15" in prompt
    assert "Step 1 " in prompt
    assert "Step 15 " in prompt
    assert "truncated for context window" not in prompt


def test_auditor_rejects_hallucinated_step_index() -> None:
    steps = [
        SessionStepLog(
            step_index=1,
            screen_before_hash="h1",
            activity_before=".Main",
            action=AgentAction(action="tap", element_id=0),
            step_desc='Tap [0] Button "removeBt (Remove Item)"',
            screen_after_hash="h2",
            activity_after=".Main",
            diff=StateDiff(screen_changed=True),
        ),
        SessionStepLog(
            step_index=2,
            screen_before_hash="h2",
            activity_before=".Main",
            action=AgentAction(action="tap", element_id=0),
            step_desc='Tap [0] Button "shoppingBt (Go Shopping)"',
            screen_after_hash="h1",
            activity_after=".Main",
            diff=StateDiff(screen_changed=True),
        ),
    ]
    log = SessionLog(package_name="com.example.shop", screens={}, steps=steps)
    decision = SessionAuditDecision(
        app_summary="Shop app",
        flows_tested=["Remove item"],
        bugs=[
            AuditBugFinding(
                step_index=99,
                confidence="high",
                category="ui_anomaly",
                severity="high",
                title="Hallucinated bug on nonexistent step",
                expected="N/A",
                actual="N/A",
                reasoning="Hallucination",
            )
        ],
    )
    llm = FakeTwoStageLLM(actions=[], audit_decision=decision)
    _, bugs, _, _ = SessionAuditor(llm).audit(log, think=True)
    assert bugs == []
