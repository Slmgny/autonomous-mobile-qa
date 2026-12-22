"""Core Pydantic data models for UI state, agent actions, crashes, and metrics."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Literal

from pydantic import BaseModel, Field

ActionType = Literal[
    "tap",
    "long_tap",
    "input_text",
    "clear_and_type",
    "swipe",
    "back",
    "enter",
    "wait",
    "restart_app",
]

SwipeDirection = Literal["up", "down", "left", "right"]

TestCategory = Literal[
    "exploration",
    "happy_path",
    "validation",
    "boundary_value",
    "state_conflict",
    "recovery",
]

CrashKind = Literal[
    "fatal_exception",
    "anr",
    "native_crash",
    "process_died",
    "system_dialog",
]

ThinkingMode = Literal["two_stage", "fast", "deep"]
OracleConfidence = Literal["low", "medium", "high"]
BugSeverity = Literal["low", "medium", "high"]
SemanticBugCategory = Literal[
    "logic_error",
    "validation_bypass",
    "unresponsive_control",
    "state_inconsistency",
    "ui_anomaly",
]


class Bounds(BaseModel):
    """Bounding box of a UI element in screen pixel coordinates."""

    left: int
    top: int
    right: int
    bottom: int

    @property
    def width(self) -> int:
        return max(0, self.right - self.left)

    @property
    def height(self) -> int:
        return max(0, self.bottom - self.top)

    @property
    def area(self) -> int:
        return self.width * self.height

    @property
    def center(self) -> tuple[int, int]:
        return ((self.left + self.right) // 2, (self.top + self.bottom) // 2)

    @property
    def is_valid(self) -> bool:
        return self.right > self.left and self.bottom > self.top


class UIElement(BaseModel):
    """Compact representation of a visible, meaningful Android UI node."""

    index: int
    class_name: str
    resource_id: str = ""
    text: str = ""
    content_desc: str = ""
    hint: str = ""
    clickable: bool = False
    long_clickable: bool = False
    scrollable: bool = False
    checkable: bool = False
    checked: bool = False
    editable: bool = False
    enabled: bool = True
    focused: bool = False
    bounds: Bounds

    @property
    def is_interactive(self) -> bool:
        return (
            self.clickable
            or self.long_clickable
            or self.scrollable
            or self.checkable
            or self.editable
        )

    @property
    def signature_key(self) -> str:
        """Scroll-invariant stable element identifier for tracking interactions."""
        visible = (self.text or self.content_desc).strip()[:32]
        if self.editable and self.resource_id:
            return f"{self.class_name}:{self.resource_id}"
        if self.resource_id and visible:
            return f"{self.class_name}:{self.resource_id}:{visible}"
        if self.resource_id:
            return f"{self.class_name}:{self.resource_id}"
        if visible:
            return f"{self.class_name}:{visible}"
        return f"{self.class_name}:{self.bounds.left},{self.bounds.top}"

    def to_prompt_line(self, tried_marker: str = "") -> str:
        """Render a compact, LLM-friendly single-line summary."""
        parts = [f"[{self.index}] {self.class_name}"]
        if self.resource_id:
            parts.append(f'id="{self.resource_id}"')
        if self.text:
            parts.append(f'text="{_truncate(self.text, 60)}"')
        if self.content_desc and self.content_desc != self.text:
            parts.append(f'desc="{_truncate(self.content_desc, 60)}"')
        if self.hint:
            parts.append(f'hint="{_truncate(self.hint, 40)}"')

        flags: list[str] = []
        if self.editable:
            flags.append("editable")
        if self.clickable:
            flags.append("clickable")
        if self.scrollable:
            flags.append("scrollable")
        if self.checkable:
            flags.append("checked" if self.checked else "unchecked")
        if not self.enabled:
            flags.append("disabled")
        if flags:
            parts.append(f"({', '.join(flags)})")
        if tried_marker:
            parts.append(tried_marker)
        return " ".join(parts)


class ScreenState(BaseModel):
    """Snapshot of the active Android screen after XML parsing."""

    package_name: str
    activity_name: str
    screen_hash: str
    content_hash: str = ""
    elements: list[UIElement] = Field(default_factory=list)
    visible_texts: list[str] = Field(default_factory=list)
    timestamp: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    raw_xml_length: int = 0

    def get_element(self, element_id: int) -> UIElement | None:
        for el in self.elements:
            if el.index == element_id:
                return el
        return None

    def to_prompt_text(
        self,
        tried_element_ids: set[int] | None = None,
        blocked_element_ids: set[int] | None = None,
        tried_counts: dict[int, int] | None = None,
    ) -> str:
        """Format the screen state for the LLM prompt."""
        tried = tried_element_ids or set()
        blocked = blocked_element_ids or set()
        counts = tried_counts or {}
        lines = [
            f"Package: {self.package_name}",
            f"Activity: {self.activity_name}",
            f"ScreenHash: {self.screen_hash}",
            f"Interactive Elements ({len(self.elements)}):",
        ]
        if not self.elements:
            lines.append("  (No interactive elements detected)")
        for el in self.elements:
            marker = ""
            if el.index in blocked:
                marker = "[AVOID: failed/repeated]"
            elif el.index in counts:
                marker = f"[TRIED x{counts[el.index]}]"
            elif el.index in tried:
                marker = "[TRIED]"
            lines.append("  " + el.to_prompt_line(marker))
        if self.visible_texts:
            lines.append("Visible Texts (read-only, do NOT tap):")
            for txt in self.visible_texts:
                lines.append(f'  - "{_truncate(txt, 100)}"')
        return "\n".join(lines)


class AgentAction(BaseModel):
    """Structured action returned by the LLM or recovery guardrails."""

    action: ActionType
    element_id: int | None = None
    text: str | None = None
    direction: SwipeDirection | None = None
    test_category: TestCategory = "exploration"
    rationale: str = ""
    expected_outcome: str = ""


class CharterDecision(BaseModel):
    """LLM-generated test plan for a newly discovered screen."""

    screen_purpose: str
    test_goals: list[str] = Field(default_factory=list)


class ScreenCharter(BaseModel):
    """Persisted test charter linked to a screen hash."""

    screen_hash: str
    activity_name: str = ""
    screen_purpose: str
    test_goals: list[str] = Field(default_factory=list)


class OracleVerdict(BaseModel):
    """LLM assessment comparing expected outcome against actual post-action state."""

    is_bug: bool
    confidence: OracleConfidence = "low"
    category: Literal[
        "none",
        "logic_error",
        "validation_bypass",
        "unresponsive_control",
        "state_inconsistency",
        "ui_anomaly",
    ] = "none"
    severity: BugSeverity = "medium"
    title: str = ""
    actual_observation: str = ""
    reasoning: str = ""


class SemanticBug(BaseModel):
    """Deduplicated non-crash functional, validation, or UI anomaly."""

    bug_id: str
    step_index: int
    category: SemanticBugCategory
    severity: BugSeverity = "medium"
    title: str
    expected: str
    actual: str
    evidence: str = ""
    signature: str
    reproduction_steps: list[str] = Field(default_factory=list)
    screenshot_path: str | None = None


class CrashEvent(BaseModel):
    """Captured crash, ANR, or abnormal process termination."""

    timestamp: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    kind: CrashKind
    package_name: str
    summary: str
    stack_trace: str = ""
    signature: str


class StepRecord(BaseModel):
    """Single step persisted to trace.jsonl."""

    step_index: int
    timestamp: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    screen_before_hash: str
    activity_before: str
    action: AgentAction
    target_element: str | None = None
    screen_after_hash: str
    activity_after: str
    ui_changed: bool
    outcome_note: str = ""
    crashes: list[CrashEvent] = Field(default_factory=list)
    semantic_bugs: list[SemanticBug] = Field(default_factory=list)
    screenshot_path: str | None = None


class BugReport(BaseModel):
    """Deduplicated bug report with deterministic reproduction steps."""

    bug_id: str
    signature: str
    crash: CrashEvent
    reproduction_steps: list[str] = Field(default_factory=list)
    screenshot_path: str | None = None


class StateDiff(BaseModel):
    """Rich diff between pre-action and post-action Android screens."""

    screen_changed: bool = False
    content_changed: bool = False
    added_texts: list[str] = Field(default_factory=list)
    removed_texts: list[str] = Field(default_factory=list)
    element_changes: list[str] = Field(default_factory=list)
    layout_changes: list[str] = Field(default_factory=list)

    @property
    def ui_changed(self) -> bool:
        return (
            self.screen_changed
            or self.content_changed
            or bool(self.element_changes)
            or bool(self.layout_changes)
        )


class ScreenSnapshot(BaseModel):
    """Full catalog entry for a unique visited screen."""

    screen_hash: str
    activity_name: str = ""
    package_name: str = ""
    screenshot_path: str | None = None
    elements_summary: list[str] = Field(default_factory=list)
    visible_texts: list[str] = Field(default_factory=list)


class SessionStepLog(BaseModel):
    """Chronological step entry stored in session_log.json for post-run auditing."""

    step_index: int
    screen_before_hash: str
    activity_before: str
    action: AgentAction
    step_desc: str
    screen_after_hash: str
    activity_after: str
    diff: StateDiff
    crashes: list[CrashEvent] = Field(default_factory=list)


class SessionLog(BaseModel):
    """Complete catalog + chronological diff trace of an exploration run."""

    package_name: str
    started_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    screens: dict[str, ScreenSnapshot] = Field(default_factory=dict)
    steps: list[SessionStepLog] = Field(default_factory=list)


class AuditBugFinding(BaseModel):
    """Single bug finding emitted by the whole-session auditor."""

    step_index: int
    confidence: OracleConfidence = "low"
    category: Literal[
        "none",
        "logic_error",
        "validation_bypass",
        "unresponsive_control",
        "state_inconsistency",
        "ui_anomaly",
    ] = "none"
    severity: BugSeverity = "medium"
    title: str = ""
    expected: str = ""
    actual: str = ""
    reasoning: str = ""


class SessionAuditDecision(BaseModel):
    """Structured output of the post-run whole-session QA audit."""

    app_summary: str = ""
    flows_tested: list[str] = Field(default_factory=list)
    bugs: list[AuditBugFinding] = Field(default_factory=list)


class RunMetrics(BaseModel):
    """Common evaluation metrics for both Autonomous Agent and Android Monkey."""

    tool: Literal["agent", "monkey"]
    package_name: str
    started_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    finished_at: datetime | None = None
    duration_sec: float = 0.0
    total_steps: int = 0
    unique_activities: int = 0
    unique_screens: int = 0
    unique_elements_interacted: int = 0
    unique_crashes: int = 0
    total_crashes: int = 0
    semantic_bugs_found: int = 0
    charters_created: int = 0
    oracle_checks: int = 0
    audit_completed: bool = False
    thinking_mode: str = "two_stage"
    api_calls: int = 0
    total_input_tokens: int = 0
    total_output_tokens: int = 0


def _truncate(value: str, limit: int) -> str:
    cleaned = " ".join(value.split())
    if len(cleaned) <= limit:
        return cleaned
    return cleaned[: limit - 3] + "..."
