"""Prompt templates for autonomous exploration, Test Charters, and Semantic Bug Oracle."""

from __future__ import annotations

from collections.abc import Sequence

from mobile_qa.models import AgentAction, ScreenCharter, ScreenState

SYSTEM_PROMPT = """You are an autonomous Android QA engineer exploring a live mobile app.
Your goal is to act like a thoughtful human tester: discover screens and user flows,
follow active screen test goals, and probe realistic usage and edge cases.

Rules:
1. Choose exactly ONE action per step based on the current simplified UI hierarchy.
2. Only pick `element_id` values from `Interactive Elements`. Texts in `Visible Texts (read-only)`
   are for context only (titles, prices, validation errors) and CANNOT be tapped.
3. Do NOT `tap` purely scrollable containers like `ScrollView` or `RecyclerView`; use `swipe` instead.
4. Maximize exploration coverage: when `PRIORITY UNTRIED ON THIS SCREEN` lists elements,
   STRONGLY prefer picking one of them over `[TRIED xN]` elements.
   - [TRIED xN]: already tested; only reuse navigation/gatekeeper controls (Login, Menu, Cart, Back)
     when needed to reach an unexplored flow or when no meaningful untried elements remain.
   - [AVOID: failed/repeated]: temporarily blocked (no effect or repeated right now); do not pick.
5. Form-filling rule: when empty editable fields (`EditText`) are present on screen, fill them using
   `input_text` with realistic values (or test empty submission ONCE as `validation`, then fill values)
   instead of repeatedly tapping Submit or swiping.
6. Swipe discipline: if the previous `swipe` caused no UI or content change, do NOT repeat the same `swipe`.
7. Supported actions and required fields:
   - tap / long_tap: provide a valid `element_id` from `Interactive Elements`.
   - input_text / clear_and_type: provide a valid `element_id` (prefer editable fields) and `text`.
   - swipe: provide `direction` ("up", "down", "left", or "right"). Use "up" to scroll down a list.
   - back / enter / wait / restart_app: leave `element_id` as null.
8. Stay inside the target app. Avoid external links, share sheets, or system settings if avoidable.
9. Set `test_category` to one of:
   "exploration", "happy_path", "validation", "boundary_value", "state_conflict".
10. Provide a concise 1-sentence `rationale` explaining why you chose this action.
11. Provide a concise 1-sentence `expected_outcome` describing what SHOULD happen on screen
    after this single action (e.g., "Cart badge count increases by 1" or "Validation error appears").
"""

CHARTER_SYSTEM_PROMPT = """You are a senior mobile QA lead inspecting a newly discovered Android screen.
Infer the screen's purpose purely from its UI elements and visible texts (app-agnostic).
Return:
- `screen_purpose`: 1 concise sentence describing what this screen does.
- `test_goals`: 2 to 4 concrete, actionable QA test goals covering both normal flows
  and realistic edge cases (e.g., validation, boundary values, state conflicts, or UI consistency).
"""

ORACLE_SYSTEM_PROMPT = """You are a strict, evidence-based Android QA oracle checking whether a SINGLE action
revealed a real functional, validation, state, or UI bug (without necessarily crashing).

Compare the `Before Screen`, the `Action`, the tester's `Expected Outcome`, and the `After Screen`.

CRITICAL false-positive rules:
- When empty or invalid input is submitted and the app shows a validation error / stays on the form,
  that is EXPECTED CORRECT BEHAVIOR (`is_bug: false`).
- Normal navigation changes, minor wording differences, or unverified assumptions are NOT bugs.
- Only set `is_bug: true` when there is clear evidence on the `After Screen` of:
  - `validation_bypass`: invalid/empty submission accepted without error when validation should block it.
  - `logic_error`: arithmetic/count/price mismatch, wrong item displayed, or inverted behavior.
  - `unresponsive_control`: an enabled primary control produced zero UI/content change when change is expected.
  - `state_inconsistency`: deleted item remains, badge/total disagrees with list, or contradictory labels.
  - `ui_anomaly`: broken, duplicated, or obviously malformed visible state.
- Set `confidence` to `"high"`, `"medium"`, or `"low"`. If uncertain, set `is_bug: false` or `confidence: "low"`.
- If `is_bug` is `false`, set `category` to `"none"`.
"""


def _detect_edge_case_hints(screen: ScreenState) -> list[str]:
    hints: list[str] = []
    empty_editables = [el for el in screen.elements if el.editable and not el.text]
    if empty_editables:
        field_desc = ", ".join(
            f"[{el.index}] {el.resource_id or el.hint or el.class_name}"
            for el in empty_editables[:8]
        )
        hints.append(
            f"Empty editable field(s): {field_desc}. Use `input_text` to fill required fields "
            "before repeatedly tapping Submit; you may test empty/invalid input ONCE as `validation`."
        )
    elif any(el.editable for el in screen.elements):
        hints.append(
            "Editable field(s) detected: consider probing boundary values (very long text, special chars, 0/-1/99999)."
        )

    labels = " ".join(
        f"{el.resource_id} {el.text} {el.content_desc}".lower() for el in screen.elements
    )
    if any(tok in labels for tok in ("plus", "minus", "qty", "quantity", "count")):
        hints.append(
            "Quantity/counter controls detected: check whether decrementing below minimum or incrementing updates totals consistently."
        )
    if any(tok in labels for tok in ("remove", "delete", "trash", "clear")):
        hints.append(
            "Delete/remove control detected: verify item is actually removed and empty state / total updates."
        )
    if any(tok in labels for tok in ("search", "filter", "sort")):
        hints.append(
            "Search/sort/filter control detected: consider verifying list ordering or empty-query handling."
        )
    return hints


def build_user_prompt(
    screen: ScreenState,
    target_package: str,
    step_index: int,
    max_steps: int,
    unique_screens: int,
    unique_activities: int,
    recent_history: Sequence[str],
    tried_ids: set[int],
    blocked_ids: set[int],
    charter: ScreenCharter | None = None,
    tried_counts: dict[int, int] | None = None,
    explored_summary: Sequence[str] | None = None,
) -> str:
    """Assemble the per-step user prompt from progress, routing hints, history, and UI state."""
    sections: list[str] = [
        f"Target Package: {target_package}",
        (
            f"Progress: Step {step_index}/{max_steps} | "
            f"Unique screens: {unique_screens} | Unique activities: {unique_activities}"
        ),
    ]

    if charter is not None and charter.test_goals:
        goal_lines = "\n".join(f"  - {g}" for g in charter.test_goals)
        sections.append(
            f"Active Screen Test Goals ({charter.screen_purpose}):\n{goal_lines}"
        )

    if explored_summary:
        sections.append(
            "Already Explored (prefer new flows unless needed for navigation):\n  - "
            + ", ".join(explored_summary)
        )

    all_tried = set(tried_ids)
    if tried_counts:
        all_tried.update(tried_counts.keys())
    untried_priority: list[str] = []
    for el in screen.elements:
        if el.index in all_tried or el.index in blocked_ids:
            continue
        if el.scrollable and not el.clickable and not el.editable:
            continue
        label = (el.text or el.content_desc or el.resource_id or el.class_name).strip()[:32]
        untried_priority.append(f"[{el.index}] {label}")
        if len(untried_priority) >= 10:
            break
    if untried_priority:
        sections.append(
            "PRIORITY UNTRIED ON THIS SCREEN (pick one of these to explore new flows):\n  - "
            + ", ".join(untried_priority)
        )

    if recent_history:
        history_lines = "\n".join(f"  - {entry}" for entry in recent_history[-8:])
        sections.append(f"Recent History:\n{history_lines}")
    else:
        sections.append("Recent History:\n  - (Run just started)")

    sections.append(
        "Current Screen:\n"
        + screen.to_prompt_text(
            tried_element_ids=tried_ids,
            blocked_element_ids=blocked_ids,
            tried_counts=tried_counts,
        )
    )

    hints = _detect_edge_case_hints(screen)
    if hints:
        hint_lines = "\n".join(f"  - {h}" for h in hints)
        sections.append(f"QA Hints:\n{hint_lines}")

    sections.append("Return the single best next action (including `expected_outcome`) as JSON.")
    return "\n\n".join(sections)


def build_charter_prompt(screen: ScreenState, target_package: str) -> str:
    """Build prompt to generate a Test Charter for a newly discovered screen."""
    return "\n\n".join(
        [
            f"Target Package: {target_package}",
            "Newly Discovered Screen:\n" + screen.to_prompt_text(),
            "Produce `screen_purpose` and 2-4 concrete QA `test_goals` for this screen as JSON.",
        ]
    )


def build_oracle_prompt(
    screen_before: ScreenState,
    action: AgentAction,
    step_desc: str,
    screen_after: ScreenState,
    outcome_note: str,
    added_texts: Sequence[str],
) -> str:
    """Build prompt for the Semantic Bug Oracle to verify one action's outcome."""
    added_line = ", ".join(f'"{t}"' for t in added_texts) if added_texts else "(none)"
    return "\n\n".join(
        [
            f"Action Executed: {step_desc} (category={action.test_category})",
            f"Expected Outcome: {action.expected_outcome or '(not specified)'}",
            f"Observed Diff: {outcome_note}",
            f"Newly Appeared Texts: {added_line}",
            "Before Screen:\n" + screen_before.to_prompt_text(),
            "After Screen:\n" + screen_after.to_prompt_text(),
            "Judge whether this reveals a real bug (`is_bug`, `confidence`, `category`, `severity`, `title`, `actual_observation`, `reasoning`).",
        ]
    )
