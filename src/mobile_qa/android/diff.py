"""Rich state and layout diff utilities for whole-session QA auditing."""

from __future__ import annotations

from collections import defaultdict

from mobile_qa.models import ScreenSnapshot, ScreenState, StateDiff, UIElement


def build_screen_snapshot(
    screen: ScreenState,
    screenshot_path: str | None = None,
) -> ScreenSnapshot:
    """Create a compact ScreenSnapshot catalog entry including element bounds."""
    elements_summary = [
        f"{el.to_prompt_line()} @{el.bounds.left},{el.bounds.top}-{el.bounds.right},{el.bounds.bottom}"
        for el in screen.elements
    ]
    return ScreenSnapshot(
        screen_hash=screen.screen_hash,
        activity_name=screen.activity_name,
        package_name=screen.package_name,
        screenshot_path=screenshot_path,
        elements_summary=elements_summary,
        visible_texts=list(screen.visible_texts),
    )


def _index_elements(elements: list[UIElement]) -> dict[tuple[str, str, int], UIElement]:
    counts: dict[tuple[str, str], int] = defaultdict(int)
    indexed: dict[tuple[str, str, int], UIElement] = {}
    for el in elements:
        key_base = (el.class_name, el.resource_id)
        occ = counts[key_base]
        counts[key_base] += 1
        indexed[(el.class_name, el.resource_id, occ)] = el
    return indexed


def _element_label(el: UIElement) -> str:
    return el.resource_id or el.content_desc or el.text[:24] or el.class_name


def compute_state_diff(
    screen_before: ScreenState,
    screen_after: ScreenState,
    shift_threshold_px: int = 40,
) -> StateDiff:
    """Compute structural, text, element-state, and layout-shift diffs between two screens."""
    screen_changed = (
        screen_after.screen_hash != screen_before.screen_hash
        or screen_after.activity_name != screen_before.activity_name
    )
    content_changed = (
        not screen_changed
        and bool(screen_after.content_hash)
        and screen_after.content_hash != screen_before.content_hash
    )

    before_texts = set(screen_before.visible_texts)
    after_texts = set(screen_after.visible_texts)
    added_texts = [t for t in screen_after.visible_texts if t not in before_texts][:8]
    removed_texts = [t for t in screen_before.visible_texts if t not in after_texts][:8]

    element_changes: list[str] = []
    layout_changes: list[str] = []

    if not screen_changed:
        before_map = _index_elements(screen_before.elements)
        after_map = _index_elements(screen_after.elements)

        for key, before_el in before_map.items():
            after_el = after_map.get(key)
            if after_el is None:
                continue
            label = _element_label(after_el)

            if before_el.enabled != after_el.enabled:
                element_changes.append(
                    f"{label}: enabled {before_el.enabled} -> {after_el.enabled}"
                )
            if before_el.checked != after_el.checked:
                element_changes.append(
                    f"{label}: checked {before_el.checked} -> {after_el.checked}"
                )

            b_txt = (before_el.text or before_el.content_desc).strip()
            a_txt = (after_el.text or after_el.content_desc).strip()
            if b_txt != a_txt:
                element_changes.append(f'{label}: text "{b_txt[:30]}" -> "{a_txt[:30]}"')

            if before_el.resource_id:
                dx = after_el.bounds.left - before_el.bounds.left
                dy = after_el.bounds.top - before_el.bounds.top
                if abs(dx) > shift_threshold_px or abs(dy) > shift_threshold_px:
                    layout_changes.append(f"{label}: moved dx={dx:+d}, dy={dy:+d}")

    return StateDiff(
        screen_changed=screen_changed,
        content_changed=content_changed,
        added_texts=added_texts,
        removed_texts=removed_texts,
        element_changes=element_changes[:10],
        layout_changes=layout_changes[:10],
    )


def format_diff_summary(diff: StateDiff) -> str:
    """Render a compact 1-line summary of a StateDiff."""
    if diff.screen_changed:
        return "UI changed"
    parts: list[str] = []
    if diff.element_changes:
        parts.append("el: " + "; ".join(diff.element_changes[:2]))
    if diff.layout_changes:
        parts.append("layout: " + "; ".join(diff.layout_changes[:2]))
    if diff.added_texts:
        preview = ", ".join(f'"{t[:40]}"' for t in diff.added_texts[:3])
        parts.append(f"+texts: {preview}")
    if diff.removed_texts and not parts:
        preview = ", ".join(f'"{t[:40]}"' for t in diff.removed_texts[:2])
        parts.append(f"-texts: {preview}")
    if parts:
        return "content changed (" + " | ".join(parts) + ")"
    if diff.content_changed:
        return "content changed"
    return "no UI change"
