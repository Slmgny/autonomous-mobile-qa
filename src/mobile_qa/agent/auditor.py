"""Post-run whole-session QA auditor (Stage 2 of the two-stage architecture)."""

from __future__ import annotations

import inspect
import json
from pathlib import Path

from mobile_qa.agent.llm import BaseLLMClient
from mobile_qa.android.logcat import compute_crash_signature
from mobile_qa.models import (
    BugReport,
    RunMetrics,
    SemanticBug,
    SessionAuditDecision,
    SessionLog,
    StepRecord,
)
from mobile_qa.reporting.reporter import generate_markdown_report

AUDIT_SYSTEM_PROMPT = """You are a senior mobile QA auditor reviewing a COMPLETE recorded Android test session.
You are given:
1. `Screen Catalog`: every unique screen visited once, with its interactive elements, bounds, and read-only texts.
2. `Chronological Steps`: every action executed in order, with screen transitions, element-state changes (`enabled`, `checked`, `text`), layout shifts (`moved dx/dy`), added/removed texts, and crashes.

Your job is to understand the ENTIRE user journey first, then report:
- `app_summary`: 1-2 sentences describing what the app does based on the session.
- `flows_tested`: short bullet strings summarizing the user flows exercised.
- `bugs`: ONLY genuine, evidence-backed non-crash bugs (leave empty `[]` if none!).

CRITICAL false-positive rules — do NOT report these as bugs:
- Decrementing a product quantity to 0 and disabling an "Add to Cart" button until quantity is >= 1 is normal UX.
- Submitting an empty or invalid form and seeing a validation error message is EXPECTED CORRECT BEHAVIOR.
- Tapping an already-selected option (e.g., an active color/tab) causing no change is normal UX.
- Different product color/size variants having the same price is normal.
- Small visual adjustments or scrolling when navigating between views are normal.
- Do NOT re-report Java/native crashes already listed in `crashes`; focus on non-crash semantic, validation, state, or layout defects.

Only report bugs where the FULL session trace clearly proves something went wrong:
- `validation_bypass`: invalid/empty submission accepted without error.
- `logic_error`: math/count/price mismatch or inverted behavior across steps.
- `unresponsive_control`: an enabled primary control failed repeatedly across the session.
- `state_inconsistency`: contradictory UI state, deleted item remaining, or badge/total out of sync.
- `ui_anomaly`: unexpected large element shift/overlap clearly indicated by `layout_changes` or corrupted text.
Use `confidence`: "high", "medium", or "low". Be conservative and accurate.
"""


def build_audit_prompt(session_log: SessionLog, max_chars: int = 12000) -> str:
    """Serialize the Screen Catalog and Chronological Steps without ever truncating steps."""
    valid_range = f"1..{len(session_log.steps)}" if session_log.steps else "none"
    header = (
        f"Target Package: {session_log.package_name}\n"
        f"Valid step indices: {valid_range} (do NOT cite any step index outside this range)"
    )

    step_lines: list[str] = [f"Chronological Steps ({len(session_log.steps)} total):"]
    for step in session_log.steps:
        d = step.diff
        tags: list[str] = []
        if d.screen_changed:
            tags.append(f"SCREEN {step.screen_before_hash}->{step.screen_after_hash}")
        if d.element_changes:
            tags.append("ELEMENT_CHANGES: " + "; ".join(d.element_changes))
        if d.layout_changes:
            tags.append("LAYOUT_CHANGES: " + "; ".join(d.layout_changes))
        if d.added_texts:
            tags.append("ADDED_TEXTS: " + ", ".join(f'"{t[:50]}"' for t in d.added_texts))
        if d.removed_texts:
            tags.append("REMOVED_TEXTS: " + ", ".join(f'"{t[:50]}"' for t in d.removed_texts))
        if step.crashes:
            tags.append("CRASHES: " + "; ".join(f"{c.kind}: {c.summary}" for c in step.crashes))
        if not tags:
            tags.append("NO_CHANGE")
        step_lines.append(
            f"  Step {step.step_index} [{step.action.test_category}] {step.step_desc} -> {' | '.join(tags)}"
        )
    steps_text = "\n".join(step_lines)

    catalog_budget = max(800, max_chars - len(header) - len(steps_text) - 32)
    screen_count = max(1, len(session_log.screens))
    per_screen_budget = max(200, catalog_budget // screen_count)

    catalog_lines: list[str] = [f"Screen Catalog ({len(session_log.screens)} unique screens):"]
    for shash, snap in session_log.screens.items():
        block_lines = [f"\n[{shash}] Activity: {snap.activity_name}"]
        texts_line = ""
        if snap.visible_texts:
            texts_preview = ", ".join(f'"{t[:60]}"' for t in snap.visible_texts[:15])
            texts_line = f"  Visible Texts: {texts_preview}"

        used = len(block_lines[0]) + (len(texts_line) + 1 if texts_line else 0)
        omitted = 0
        for el_line in snap.elements_summary[:30]:
            projected = used + len(el_line) + 3
            if projected > per_screen_budget:
                omitted += 1
                continue
            block_lines.append(f"  {el_line}")
            used = projected
        if omitted:
            block_lines.append(f"  ... ({omitted} more element(s) omitted)")
        if texts_line:
            block_lines.append(texts_line)
        catalog_lines.extend(block_lines)

    catalog_text = "\n".join(catalog_lines)
    return "\n\n".join([header, catalog_text, steps_text])


def _repro_steps_for_index(session_log: SessionLog, target_step_index: int) -> list[str]:
    episode: list[str] = []
    for step in session_log.steps:
        episode.append(f"Step {step.step_index}: {step.step_desc}")
        if step.step_index == target_step_index:
            return episode
        if step.crashes or step.action.action == "restart_app":
            episode.clear()
    return episode


class SessionAuditor:
    """Runs a single deep reasoning pass over a completed SessionLog."""

    def __init__(self, llm_client: BaseLLMClient) -> None:
        self.llm_client = llm_client

    def audit(
        self,
        session_log: SessionLog,
        think: bool = True,
    ) -> tuple[SessionAuditDecision, list[SemanticBug], int, int]:
        """Audit the entire session and return (decision, filtered_bugs, in_tokens, out_tokens)."""
        prompt = build_audit_prompt(session_log)
        gen_fn = self.llm_client.generate_structured  # type: ignore[attr-defined]
        sig = inspect.signature(gen_fn)

        kwargs: dict = {
            "system_prompt": AUDIT_SYSTEM_PROMPT,
            "user_prompt": prompt,
            "response_model": SessionAuditDecision,
        }
        if "think_override" in sig.parameters:
            kwargs["think_override"] = think
        if "num_predict_override" in sig.parameters:
            kwargs["num_predict_override"] = 2560
        if "num_ctx_override" in sig.parameters:
            kwargs["num_ctx_override"] = 6144

        resp = gen_fn(**kwargs)
        decision: SessionAuditDecision = resp.data

        step_map = {s.step_index: s for s in session_log.steps}
        seen_sigs: set[str] = set()
        semantic_bugs: list[SemanticBug] = []

        for finding in decision.bugs:
            if finding.confidence not in ("medium", "high") or finding.category == "none":
                continue
            if finding.step_index not in step_map:
                continue
            title = finding.title.strip() or f"{finding.category} at step {finding.step_index}"
            bug_sig = compute_crash_signature(
                "system_dialog",
                session_log.package_name,
                finding.category,
                title,
            )
            if bug_sig in seen_sigs:
                continue
            seen_sigs.add(bug_sig)

            step_obj = step_map.get(finding.step_index)
            shot_path: str | None = None
            if step_obj is not None:
                snap = session_log.screens.get(step_obj.screen_after_hash)
                if snap is not None:
                    shot_path = snap.screenshot_path

            semantic_bugs.append(
                SemanticBug(
                    bug_id=f"BUG-{len(semantic_bugs) + 1:02d}",
                    step_index=finding.step_index,
                    category=finding.category,
                    severity=finding.severity,
                    title=title,
                    expected=finding.expected,
                    actual=finding.actual,
                    evidence=finding.reasoning,
                    signature=bug_sig,
                    reproduction_steps=_repro_steps_for_index(session_log, finding.step_index),
                    screenshot_path=shot_path,
                )
            )

        return decision, semantic_bugs, resp.input_tokens, resp.output_tokens


def audit_run_dir(
    run_dir: Path,
    llm_client: BaseLLMClient,
    think: bool = True,
) -> tuple[Path, SessionAuditDecision, list[SemanticBug]]:
    """Re-run Stage 2 whole-session auditing on an existing run directory without an emulator."""
    session_path = run_dir / "session_log.json"
    if not session_path.is_file():
        raise FileNotFoundError(f"session_log.json not found in {run_dir}")
    metrics_path = run_dir / "metrics.json"
    if not metrics_path.is_file():
        raise FileNotFoundError(f"metrics.json not found in {run_dir}")

    session_log = SessionLog.model_validate_json(session_path.read_text(encoding="utf-8"))
    metrics = RunMetrics.model_validate_json(metrics_path.read_text(encoding="utf-8"))

    steps: list[StepRecord] = []
    trace_path = run_dir / "trace.jsonl"
    if trace_path.is_file():
        for line in trace_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                steps.append(StepRecord.model_validate_json(line))

    crash_reports: list[BugReport] = []
    bugs_path = run_dir / "bugs.json"
    if bugs_path.is_file():
        raw_bugs = json.loads(bugs_path.read_text(encoding="utf-8"))
        crash_reports = [BugReport.model_validate(item) for item in raw_bugs.get("crashes", [])]

    decision, semantic_bugs, in_tokens, out_tokens = SessionAuditor(llm_client).audit(
        session_log=session_log,
        think=think,
    )

    metrics.api_calls += 1
    metrics.total_input_tokens += in_tokens
    metrics.total_output_tokens += out_tokens
    metrics.oracle_checks += 1
    metrics.audit_completed = True
    metrics.semantic_bugs_found = len(semantic_bugs)

    (run_dir / "audit.json").write_text(decision.model_dump_json(indent=2), encoding="utf-8")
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
    metrics_path.write_text(metrics.model_dump_json(indent=2), encoding="utf-8")

    report_path = generate_markdown_report(
        run_dir=run_dir,
        metrics=metrics,
        charters=[],
        crash_reports=crash_reports,
        semantic_bugs=semantic_bugs,
        steps=steps,
        session_log=session_log,
        audit_decision=decision,
    )
    return report_path, decision, semantic_bugs
