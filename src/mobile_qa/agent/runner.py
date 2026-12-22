"""Two-stage autonomous exploration loop: fast online explorer + post-run whole-session auditor."""

from __future__ import annotations

import json
import time
from datetime import datetime, timezone
from pathlib import Path

from rich.console import Console

from mobile_qa.agent.auditor import SessionAuditor
from mobile_qa.agent.llm import BaseLLMClient
from mobile_qa.agent.memory import ExplorationMemory
from mobile_qa.agent.prompts import SYSTEM_PROMPT, build_user_prompt
from mobile_qa.android.device import AndroidDevice
from mobile_qa.android.diff import build_screen_snapshot, compute_state_diff, format_diff_summary
from mobile_qa.android.logcat import LogcatMonitor, compute_crash_signature
from mobile_qa.config import Settings
from mobile_qa.models import (
    AgentAction,
    BugReport,
    CrashEvent,
    RunMetrics,
    ScreenState,
    SemanticBug,
    SessionAuditDecision,
    SessionLog,
    SessionStepLog,
    StepRecord,
    ThinkingMode,
)
from mobile_qa.reporting.reporter import generate_markdown_report

_ELEMENT_TARGETED_ACTIONS = {"tap", "long_tap", "input_text", "clear_and_type"}
_CRASH_DIALOG_PHRASES = (
    "keeps stopping",
    "has stopped",
    "isn't responding",
)


def detect_system_crash_dialog(screen: ScreenState, target_package: str) -> CrashEvent | None:
    """Detect Android system crash / ANR dialogs present in the UI hierarchy."""
    candidates: list[str] = list(screen.visible_texts)
    for el in screen.elements:
        combined = f"{el.text} {el.content_desc}".strip()
        if combined:
            candidates.append(combined)

    for text in candidates:
        lowered = text.lower()
        for phrase in _CRASH_DIALOG_PHRASES:
            if phrase in lowered:
                summary = text[:160]
                return CrashEvent(
                    kind="system_dialog",
                    package_name=target_package,
                    summary=summary,
                    stack_trace=f"Detected system dialog text on {screen.activity_name}: {summary}",
                    signature=compute_crash_signature(
                        "system_dialog",
                        target_package,
                        phrase,
                        summary,
                    ),
                )
    return None


class AgentRunner:
    """Stage 1 fast explorer recording full catalog/diffs + Stage 2 whole-session auditor."""

    def __init__(
        self,
        device: AndroidDevice,
        llm_client: BaseLLMClient,
        package_name: str,
        settings: Settings | None = None,
        max_steps: int = 25,
        use_vision: bool = False,
        clear_data: bool = False,
        console: Console | None = None,
        logcat_monitor: LogcatMonitor | None = None,
        thinking_mode: ThinkingMode = "two_stage",
        audit_client: BaseLLMClient | None = None,
    ) -> None:
        self.device = device
        self.llm_client = llm_client
        self.audit_client = audit_client
        self.package_name = package_name
        self.settings = settings or Settings()
        self.max_steps = max_steps
        self.use_vision = use_vision
        self.clear_data = clear_data
        self.console = console or Console()
        self._injected_monitor = logcat_monitor
        self.thinking_mode: ThinkingMode = thinking_mode

    def _create_run_dir(self) -> tuple[Path, Path]:
        ts = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
        run_dir = self.settings.runs_dir / f"{self.package_name}_{ts}"
        screenshots_dir = run_dir / "screenshots"
        screenshots_dir.mkdir(parents=True, exist_ok=True)
        return run_dir, screenshots_dir

    def _canonicalize_screen(self, screen: ScreenState, memory: ExplorationMemory) -> ScreenState:
        canonical = memory.resolve_canonical_hash(screen)
        if canonical and canonical != screen.screen_hash:
            return screen.model_copy(update={"screen_hash": canonical})
        return screen

    def _record_catalog_screen(
        self,
        screen: ScreenState,
        session_log: SessionLog,
        screenshots_dir: Path,
    ) -> None:
        if not screen.screen_hash or screen.screen_hash in session_log.screens:
            return
        shot_path = screenshots_dir / f"screen_{screen.screen_hash}.png"
        saved_path: str | None = None
        try:
            self.device.screenshot(shot_path)
            saved_path = str(shot_path)
        except Exception:
            saved_path = None
        session_log.screens[screen.screen_hash] = build_screen_snapshot(
            screen,
            screenshot_path=saved_path,
        )

    def _validate_action(
        self,
        action: AgentAction,
        screen: ScreenState,
        blocked_ids: set[int] | None = None,
    ) -> AgentAction:
        if action.action in _ELEMENT_TARGETED_ACTIONS:
            if action.element_id is None or screen.get_element(action.element_id) is None:
                return AgentAction(
                    action="back",
                    test_category="recovery",
                    rationale=f"Fallback: LLM returned invalid element_id ({action.element_id}).",
                )
            if blocked_ids and action.element_id in blocked_ids:
                return AgentAction(
                    action="back",
                    test_category="recovery",
                    rationale=(
                        f"Guardrail: element [{action.element_id}] is blocked ([AVOID]); pressing BACK."
                    ),
                )
        return action

    def run(self) -> tuple[Path, RunMetrics]:
        """Execute Stage 1 exploration, persist session_log.json, then run Stage 2 deep audit."""
        run_dir, screenshots_dir = self._create_run_dir()
        trace_path = run_dir / "trace.jsonl"
        session_log_path = run_dir / "session_log.json"
        audit_path = run_dir / "audit.json"
        metrics_path = run_dir / "metrics.json"
        bugs_path = run_dir / "bugs.json"

        memory = ExplorationMemory(target_package=self.package_name)
        session_log = SessionLog(package_name=self.package_name)
        metrics = RunMetrics(
            tool="agent",
            package_name=self.package_name,
            thinking_mode=self.thinking_mode,
        )
        unique_crash_sigs: set[str] = set()
        crash_reports: list[BugReport] = []
        semantic_bugs: list[SemanticBug] = []
        audit_decision: SessionAuditDecision | None = None
        all_records: list[StepRecord] = []
        current_episode_steps: list[str] = []
        start_mono = time.monotonic()

        has_structured = callable(getattr(self.llm_client, "generate_structured", None))
        action_think = self.thinking_mode == "deep"

        monitor = self._injected_monitor or LogcatMonitor(
            target_package=self.package_name,
            serial=self.device.serial,
            adb_path=self.device.adb_path,
        )

        vision_tmp_path = screenshots_dir / "_current_step.png"
        steps_completed = 0
        cached_screen: ScreenState | None = None

        try:
            monitor.start(clear_first=True)
            self.device.launch_app(self.package_name, clear_data=self.clear_data)

            with trace_path.open("w", encoding="utf-8") as trace_file:
                for step_index in range(1, self.max_steps + 1):
                    # 1. Observe (reuse previous step's screen_after when available)
                    if cached_screen is not None:
                        screen_before = cached_screen
                    else:
                        screen_before = self._canonicalize_screen(
                            self.device.get_screen_state(),
                            memory,
                        )
                        memory.record_screen(screen_before)
                        self._record_catalog_screen(screen_before, session_log, screenshots_dir)

                    # 2. Decide (guardrail recovery first, otherwise fast LLM action)
                    action = memory.get_recovery_action(screen_before)
                    source_tag = "GUARD"
                    if action is None:
                        source_tag = "LLM"
                        tried_counts, blocked_ids = memory.get_element_markers(screen_before)
                        user_prompt = build_user_prompt(
                            screen=screen_before,
                            target_package=self.package_name,
                            step_index=step_index,
                            max_steps=self.max_steps,
                            unique_screens=len(memory.visited_screens),
                            unique_activities=len(memory.visited_activities),
                            recent_history=memory.format_recent_history(limit=8),
                            tried_ids=set(tried_counts.keys()),
                            blocked_ids=blocked_ids,
                            tried_counts=tried_counts,
                            explored_summary=memory.format_explored_summary(limit=10),
                        )
                        shot_arg: Path | None = None
                        if self.use_vision:
                            self.device.screenshot(vision_tmp_path)
                            shot_arg = vision_tmp_path

                        if has_structured:
                            action_resp = self.llm_client.generate_structured(
                                system_prompt=SYSTEM_PROMPT,
                                user_prompt=user_prompt,
                                response_model=AgentAction,
                                screenshot_path=shot_arg,
                                think_override=action_think,
                            )
                            metrics.api_calls += 1
                            metrics.total_input_tokens += action_resp.input_tokens
                            metrics.total_output_tokens += action_resp.output_tokens
                            raw_action = action_resp.data
                        else:
                            llm_resp = self.llm_client.decide_action(
                                system_prompt=SYSTEM_PROMPT,
                                user_prompt=user_prompt,
                                screenshot_path=shot_arg,
                            )
                            metrics.api_calls += 1
                            metrics.total_input_tokens += llm_resp.input_tokens
                            metrics.total_output_tokens += llm_resp.output_tokens
                            raw_action = llm_resp.action
                        action = self._validate_action(
                            raw_action,
                            screen_before,
                            blocked_ids=blocked_ids,
                        )

                    target_el = (
                        screen_before.get_element(action.element_id)
                        if action.element_id is not None
                        else None
                    )
                    target_sig = target_el.signature_key if target_el is not None else None
                    target_label = (
                        f"[{target_el.index}] {target_el.class_name} "
                        f"{target_el.resource_id or target_el.text or target_el.content_desc}"
                        if target_el is not None
                        else None
                    )

                    # 3. Act
                    step_desc = self.device.execute_action(
                        action,
                        screen_before,
                        target_package=self.package_name,
                    )
                    current_episode_steps.append(f"Step {step_index}: {step_desc}")
                    if self.settings.step_delay_sec > 0:
                        time.sleep(self.settings.step_delay_sec)

                    # 4. Verify & record rich diff
                    screen_after = self._canonicalize_screen(
                        self.device.get_screen_state(),
                        memory,
                    )
                    memory.record_screen(screen_after)
                    self._record_catalog_screen(screen_after, session_log, screenshots_dir)

                    diff = compute_state_diff(screen_before, screen_after)
                    ui_changed = diff.ui_changed
                    outcome_note = format_diff_summary(diff)

                    if diff.screen_changed:
                        change_tag = "CHANGED"
                    elif ui_changed:
                        change_tag = outcome_note.replace("content changed", "CONTENT", 1)
                    else:
                        change_tag = "SAME"

                    crashes: list[CrashEvent] = list(monitor.drain_events())

                    dialog_crash = detect_system_crash_dialog(screen_after, self.package_name)
                    if dialog_crash is not None and not any(
                        c.signature == dialog_crash.signature for c in crashes
                    ):
                        crashes.append(dialog_crash)

                    if (
                        not crashes
                        and action.action != "restart_app"
                        and not self.device.is_app_running(self.package_name)
                    ):
                        crashes.append(
                            CrashEvent(
                                kind="process_died",
                                package_name=self.package_name,
                                summary="Target process terminated unexpectedly",
                                stack_trace=f"Process not running after step {step_index}: {step_desc}",
                                signature=compute_crash_signature(
                                    "process_died",
                                    self.package_name,
                                    "process_died",
                                    screen_before.activity_name,
                                ),
                            )
                        )

                    crash_shot_path: str | None = None
                    if crashes:
                        shot_file = screenshots_dir / f"crash_step_{step_index}.png"
                        self.device.screenshot(shot_file)
                        crash_shot_path = str(shot_file)
                        for crash in crashes:
                            if crash.signature not in unique_crash_sigs:
                                unique_crash_sigs.add(crash.signature)
                                crash_reports.append(
                                    BugReport(
                                        bug_id=f"CRASH-{len(crash_reports) + 1:02d}",
                                        signature=crash.signature,
                                        crash=crash,
                                        reproduction_steps=list(current_episode_steps),
                                        screenshot_path=crash_shot_path,
                                    )
                                )
                        metrics.total_crashes += len(crashes)
                        self.device.launch_app(self.package_name, clear_data=False)
                        cached_screen = None
                        current_episode_steps.clear()
                    else:
                        cached_screen = screen_after
                        if action.action == "restart_app":
                            current_episode_steps.clear()

                    # 5. Record step
                    session_log.steps.append(
                        SessionStepLog(
                            step_index=step_index,
                            screen_before_hash=screen_before.screen_hash,
                            activity_before=screen_before.activity_name,
                            action=action,
                            step_desc=step_desc,
                            screen_after_hash=screen_after.screen_hash,
                            activity_after=screen_after.activity_name,
                            diff=diff,
                            crashes=crashes,
                        )
                    )
                    readable_label: str | None = None
                    if target_el is not None:
                        vis = (target_el.text or target_el.content_desc).strip()[:24]
                        if target_el.resource_id and vis:
                            readable_label = f"{target_el.resource_id} ({vis})"
                        else:
                            readable_label = target_el.resource_id or vis or target_el.class_name
                    memory.record_step(
                        step_index=step_index,
                        screen_before=screen_before,
                        action=action,
                        target_element_sig=target_sig,
                        step_desc=step_desc,
                        screen_after=screen_after,
                        ui_changed=ui_changed,
                        outcome_note=outcome_note,
                        target_label=readable_label,
                    )
                    record = StepRecord(
                        step_index=step_index,
                        screen_before_hash=screen_before.screen_hash,
                        activity_before=screen_before.activity_name,
                        action=action,
                        target_element=target_label,
                        screen_after_hash=screen_after.screen_hash,
                        activity_after=screen_after.activity_name,
                        ui_changed=ui_changed,
                        outcome_note=outcome_note,
                        crashes=crashes,
                        screenshot_path=crash_shot_path,
                    )
                    all_records.append(record)
                    trace_file.write(json.dumps(record.model_dump(mode="json")) + "\n")
                    trace_file.flush()
                    steps_completed = step_index

                    crash_tag = f" [red]CRASH({len(crashes)})[/red]" if crashes else ""
                    self.console.print(
                        f"[{step_index:02d}/{self.max_steps:02d}] "
                        f"[{source_tag}:{action.test_category}] {step_desc} "
                        f"-> {change_tag}{crash_tag}"
                    )
        finally:
            monitor.stop()
            if vision_tmp_path.exists():
                try:
                    vision_tmp_path.unlink()
                except OSError:
                    pass

            # Always persist Stage 1 session log before running Stage 2 audit.
            session_log_path.write_text(session_log.model_dump_json(indent=2), encoding="utf-8")

            # Stage 2: Single post-run whole-session deep audit
            auditor_llm = self.audit_client or self.llm_client
            if (
                self.thinking_mode in ("two_stage", "deep")
                and steps_completed > 0
                and callable(getattr(auditor_llm, "generate_structured", None))
            ):
                self.console.print(
                    f"[cyan][AUDIT][/cyan] Running whole-session deep analysis on "
                    f"{len(session_log.screens)} screens and {len(session_log.steps)} steps..."
                )
                try:
                    audit_decision, semantic_bugs, in_tok, out_tok = SessionAuditor(
                        auditor_llm
                    ).audit(session_log, think=True)
                    metrics.api_calls += 1
                    metrics.total_input_tokens += in_tok
                    metrics.total_output_tokens += out_tok
                    metrics.oracle_checks = 1
                    metrics.audit_completed = True
                    audit_path.write_text(
                        audit_decision.model_dump_json(indent=2),
                        encoding="utf-8",
                    )
                except Exception as exc:
                    self.console.print(f"[yellow][AUDIT skipped: {exc}][/yellow]")

            metrics.finished_at = datetime.now(timezone.utc)
            metrics.duration_sec = round(time.monotonic() - start_mono, 2)
            metrics.total_steps = steps_completed
            metrics.unique_activities = len(memory.visited_activities)
            metrics.unique_screens = len(memory.visited_screens)
            metrics.unique_elements_interacted = len(memory.interacted_elements)
            metrics.unique_crashes = len(unique_crash_sigs)
            metrics.semantic_bugs_found = len(semantic_bugs)

            metrics_path.write_text(metrics.model_dump_json(indent=2), encoding="utf-8")
            bugs_path.write_text(
                json.dumps(
                    {
                        "crashes": [b.model_dump(mode="json") for b in crash_reports],
                        "semantic_bugs": [b.model_dump(mode="json") for b in semantic_bugs],
                    },
                    indent=2,
                ),
                encoding="utf-8",
            )
            generate_markdown_report(
                run_dir=run_dir,
                metrics=metrics,
                crash_reports=crash_reports,
                semantic_bugs=semantic_bugs,
                steps=all_records,
                session_log=session_log,
                audit_decision=audit_decision,
            )

        return run_dir, metrics
