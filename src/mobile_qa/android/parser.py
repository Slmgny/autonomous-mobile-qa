"""UIAutomator XML parser, interactive element extractor, and screen hash calculator."""

from __future__ import annotations

import hashlib
import re
import xml.etree.ElementTree as ET
from datetime import datetime, timezone

from mobile_qa.models import Bounds, ScreenState, UIElement

_BOUNDS_RE = re.compile(r"\[(-?\d+),(-?\d+)\]\[(-?\d+),(-?\d+)\]")
_DIGITS_RE = re.compile(r"\d+")

_EDITABLE_CLASSES = {
    "EditText",
    "AutoCompleteTextView",
    "MultiAutoCompleteTextView",
    "AppCompatEditText",
    "TextInputEditText",
}


def parse_bounds(bounds_str: str) -> Bounds | None:
    """Parse Android UIAutomator bounds string like '[0,100][1080,240]'."""
    match = _BOUNDS_RE.fullmatch(bounds_str.strip())
    if not match:
        return None
    left, top, right, bottom = (int(v) for v in match.groups())
    bounds = Bounds(left=left, top=top, right=right, bottom=bottom)
    return bounds if bounds.is_valid else None


def short_class_name(full_class: str) -> str:
    """Shorten 'android.widget.Button' to 'Button'."""
    if not full_class:
        return "View"
    return full_class.rsplit(".", 1)[-1]


def short_resource_id(resource_id: str) -> str:
    """Shorten 'com.example.app:id/login_btn' to 'login_btn'."""
    if not resource_id:
        return ""
    if "/" in resource_id:
        return resource_id.rsplit("/", 1)[-1]
    return resource_id


def _is_true(value: str | None) -> bool:
    return (value or "").lower() == "true"


def _collect_non_interactive_text(node: ET.Element, max_parts: int = 4) -> list[str]:
    """Gather readable text from non-interactive descendants of a clickable container."""
    texts: list[str] = []
    for child in node:
        child_interactive = (
            _is_true(child.attrib.get("clickable"))
            or _is_true(child.attrib.get("long-clickable"))
            or _is_true(child.attrib.get("checkable"))
            or short_class_name(child.attrib.get("class", "")) in _EDITABLE_CLASSES
        )
        if child_interactive:
            continue
        txt = (child.attrib.get("text") or "").strip()
        desc = (child.attrib.get("content-desc") or "").strip()
        label = txt or desc
        if label and label not in texts:
            texts.append(label)
        if len(texts) >= max_parts:
            return texts
        for sub in _collect_non_interactive_text(child, max_parts=max_parts - len(texts)):
            if sub not in texts:
                texts.append(sub)
            if len(texts) >= max_parts:
                return texts
    return texts


def compute_screen_hash(
    package_name: str,
    activity_name: str,
    elements: list[UIElement],
) -> str:
    """Compute a structural fingerprint resilient to clocks, counters, and dynamic text."""
    tokens: list[str] = [f"pkg={package_name}", f"act={activity_name}"]
    for el in elements:
        if el.is_interactive:
            # Strip digits from fallback labels so timers/prices don't create false states.
            fallback_label = ""
            if not el.resource_id:
                raw_label = (el.content_desc or el.text)[:24].strip().lower()
                fallback_label = _DIGITS_RE.sub("#", raw_label)
            tokens.append(
                f"{el.class_name}|{el.resource_id}|{fallback_label}|"
                f"c={int(el.clickable)}|e={int(el.editable)}|s={int(el.scrollable)}|k={int(el.checkable)}"
            )
    payload = "\n".join(tokens).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()[:12]


def compute_content_hash(
    elements: list[UIElement],
    visible_texts: list[str],
) -> str:
    """Compute a content-sensitive fingerprint preserving digits, texts, and error messages."""
    tokens: list[str] = []
    for el in elements:
        tokens.append(
            f"{el.class_name}|{el.resource_id}|{el.text}|{el.content_desc}|"
            f"k={int(el.checked)}|f={int(el.focused)}"
        )
    for txt in visible_texts:
        tokens.append(f"txt={txt}")
    payload = "\n".join(tokens).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()[:12]


def parse_ui_xml(
    xml_content: str,
    package_name: str = "",
    activity_name: str = "",
    screen_size: tuple[int, int] | None = None,
    max_elements: int = 80,
    max_visible_texts: int = 30,
) -> ScreenState:
    """Parse raw UIAutomator XML into interactive elements and read-only visible texts."""
    if not xml_content or not xml_content.strip():
        empty_hash = compute_screen_hash(package_name, activity_name, [])
        empty_content_hash = compute_content_hash([], [])
        return ScreenState(
            package_name=package_name,
            activity_name=activity_name,
            screen_hash=empty_hash,
            content_hash=empty_content_hash,
            elements=[],
            visible_texts=[],
            timestamp=datetime.now(timezone.utc),
            raw_xml_length=len(xml_content or ""),
        )

    root = ET.fromstring(xml_content)
    interactive_elements: list[UIElement] = []
    visible_texts: list[str] = []
    seen_texts: set[str] = set()
    seen_keys: set[tuple[str, str, str, int, int, int, int]] = set()
    consumed_descendants: set[int] = set()

    def _mark_non_interactive_descendants(node: ET.Element) -> None:
        for child in node:
            child_interactive = (
                _is_true(child.attrib.get("clickable"))
                or _is_true(child.attrib.get("long-clickable"))
                or _is_true(child.attrib.get("checkable"))
                or short_class_name(child.attrib.get("class", "")) in _EDITABLE_CLASSES
            )
            if not child_interactive:
                consumed_descendants.add(id(child))
                _mark_non_interactive_descendants(child)

    def _walk(node: ET.Element) -> None:
        if node.tag == "node":
            node_pkg = node.attrib.get("package", "")
            # Filter out system UI bars when inspecting a regular app.
            if (
                package_name
                and package_name != "com.android.systemui"
                and node_pkg == "com.android.systemui"
            ):
                return

            bounds = parse_bounds(node.attrib.get("bounds", ""))
            if bounds is not None and bounds.area >= 4:
                in_viewport = True
                if screen_size is not None:
                    sw, sh = screen_size
                    if bounds.right <= 0 or bounds.bottom <= 0 or bounds.left >= sw or bounds.top >= sh:
                        in_viewport = False

                if in_viewport:
                    cls_name = short_class_name(node.attrib.get("class", ""))
                    res_id = short_resource_id(node.attrib.get("resource-id", ""))
                    text = (node.attrib.get("text") or "").strip()
                    content_desc = (node.attrib.get("content-desc") or "").strip()
                    hint = (node.attrib.get("hint") or "").strip()

                    clickable = _is_true(node.attrib.get("clickable"))
                    long_clickable = _is_true(node.attrib.get("long-clickable"))
                    scrollable = _is_true(node.attrib.get("scrollable"))
                    checkable = _is_true(node.attrib.get("checkable"))
                    checked = _is_true(node.attrib.get("checked"))
                    enabled = _is_true(node.attrib.get("enabled")) if "enabled" in node.attrib else True
                    focused = _is_true(node.attrib.get("focused"))
                    editable = cls_name in _EDITABLE_CLASSES

                    is_interactive = clickable or long_clickable or scrollable or checkable or editable

                    if is_interactive and not text and not content_desc and not scrollable:
                        aggregated = _collect_non_interactive_text(node)
                        if aggregated:
                            text = " | ".join(aggregated)
                            _mark_non_interactive_descendants(node)

                    if is_interactive:
                        dedup_key = (
                            cls_name,
                            res_id,
                            text or content_desc,
                            bounds.left,
                            bounds.top,
                            bounds.right,
                            bounds.bottom,
                        )
                        if dedup_key not in seen_keys:
                            seen_keys.add(dedup_key)
                            element = UIElement(
                                index=-1,
                                class_name=cls_name,
                                resource_id=res_id,
                                text=text,
                                content_desc=content_desc,
                                hint=hint,
                                clickable=clickable,
                                long_clickable=long_clickable,
                                scrollable=scrollable,
                                checkable=checkable,
                                checked=checked,
                                editable=editable,
                                enabled=enabled,
                                focused=focused,
                                bounds=bounds,
                            )
                            interactive_elements.append(element)
                    elif id(node) not in consumed_descendants and (text or content_desc):
                        label = text or content_desc
                        if label not in seen_texts and len(visible_texts) < max_visible_texts:
                            seen_texts.add(label)
                            visible_texts.append(label)

        for child in node:
            _walk(child)

    _walk(root)

    indexed = [
        el.model_copy(update={"index": idx})
        for idx, el in enumerate(interactive_elements[:max_elements])
    ]
    screen_hash = compute_screen_hash(package_name, activity_name, indexed)
    content_hash = compute_content_hash(indexed, visible_texts)

    return ScreenState(
        package_name=package_name,
        activity_name=activity_name,
        screen_hash=screen_hash,
        content_hash=content_hash,
        elements=indexed,
        visible_texts=visible_texts,
        timestamp=datetime.now(timezone.utc),
        raw_xml_length=len(xml_content),
    )
