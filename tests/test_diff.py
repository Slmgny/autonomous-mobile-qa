"""Unit tests for rich state and layout diff computation."""

from mobile_qa.android.diff import build_screen_snapshot, compute_state_diff, format_diff_summary
from mobile_qa.models import Bounds, ScreenState, UIElement


def _el(
    index: int,
    class_name: str,
    resource_id: str,
    text: str = "",
    enabled: bool = True,
    checked: bool = False,
    bounds: tuple[int, int, int, int] = (0, 0, 200, 100),
) -> UIElement:
    left, top, right, bottom = bounds
    return UIElement(
        index=index,
        class_name=class_name,
        resource_id=resource_id,
        text=text,
        clickable=True,
        enabled=enabled,
        checked=checked,
        bounds=Bounds(left=left, top=top, right=right, bottom=bottom),
    )


def test_detects_enabled_checked_text_and_layout_shifts() -> None:
    before = ScreenState(
        package_name="com.example.app",
        activity_name=".ProductActivity",
        screen_hash="h1",
        content_hash="c1",
        elements=[
            _el(0, "Button", "cartBt", text="Add to Cart", enabled=True, bounds=(100, 500, 400, 600)),
            _el(1, "CheckBox", "giftCB", text="Gift", checked=False, bounds=(100, 700, 400, 780)),
            _el(2, "ImageView", "logoIV", bounds=(200, 50, 350, 150)),
        ],
        visible_texts=["$29.99", "In stock"],
    )
    after = ScreenState(
        package_name="com.example.app",
        activity_name=".ProductActivity",
        screen_hash="h1",
        content_hash="c2",
        elements=[
            _el(0, "Button", "cartBt", text="Out of Stock", enabled=False, bounds=(100, 500, 400, 600)),
            _el(1, "CheckBox", "giftCB", text="Gift", checked=True, bounds=(100, 700, 400, 780)),
            _el(2, "ImageView", "logoIV", bounds=(200, 220, 350, 320)),
        ],
        visible_texts=["$29.99", "Unavailable"],
    )

    diff = compute_state_diff(before, after, shift_threshold_px=40)
    assert diff.screen_changed is False
    assert diff.content_changed is True
    assert diff.ui_changed is True
    assert "Unavailable" in diff.added_texts
    assert "In stock" in diff.removed_texts
    assert any("cartBt: enabled True -> False" in c for c in diff.element_changes)
    assert any("giftCB: checked False -> True" in c for c in diff.element_changes)
    assert any('cartBt: text "Add to Cart" -> "Out of Stock"' in c for c in diff.element_changes)
    assert any("logoIV: moved dx=+0, dy=+170" in c for c in diff.layout_changes)

    summary = format_diff_summary(diff)
    assert "content changed" in summary
    assert "layout:" in summary


def test_screen_snapshot_includes_bounds() -> None:
    screen = ScreenState(
        package_name="com.example.app",
        activity_name=".Home",
        screen_hash="abc123",
        content_hash="def456",
        elements=[_el(0, "Button", "okBtn", text="OK", bounds=(10, 20, 110, 120))],
        visible_texts=["Welcome"],
    )
    snap = build_screen_snapshot(screen, screenshot_path="runs/x/screenshots/screen_abc123.png")
    assert snap.screen_hash == "abc123"
    assert snap.visible_texts == ["Welcome"]
    assert "@10,20-110,120" in snap.elements_summary[0]
