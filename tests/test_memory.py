"""Unit tests for ExplorationMemory and loop recovery guardrails."""

from mobile_qa.agent.memory import ExplorationMemory
from mobile_qa.models import AgentAction, Bounds, ScreenState, UIElement


def _make_screen(
    screen_hash: str,
    package_name: str = "com.example.app",
    activity_name: str = ".MainActivity",
    scrollable: bool = False,
) -> ScreenState:
    elements = [
        UIElement(
            index=0,
            class_name="Button",
            resource_id="btn_ok",
            text="OK",
            clickable=True,
            scrollable=scrollable,
            bounds=Bounds(left=0, top=0, right=200, bottom=100),
        )
    ]
    return ScreenState(
        package_name=package_name,
        activity_name=activity_name,
        screen_hash=screen_hash,
        elements=elements,
    )


def test_tried_and_blocked_element_marking() -> None:
    memory = ExplorationMemory("com.example.app")
    screen = _make_screen("hash_a")
    sig = screen.elements[0].signature_key
    action = AgentAction(action="tap", element_id=0)

    tried, blocked = memory.get_tried_and_blocked_ids(screen)
    assert tried == set()
    assert blocked == set()

    # First failed attempt -> TRIED only
    memory.record_step(1, screen, action, sig, "Tap [0]", screen, ui_changed=False)
    tried, blocked = memory.get_tried_and_blocked_ids(screen)
    assert tried == {0}
    assert blocked == set()

    # Second failed attempt -> TRIED and AVOID/blocked
    memory.record_step(2, screen, action, sig, "Tap [0]", screen, ui_changed=False)
    tried, blocked = memory.get_tried_and_blocked_ids(screen)
    assert tried == {0}
    assert blocked == {0}


def test_out_of_app_recovery_back_then_restart() -> None:
    memory = ExplorationMemory("com.example.app")
    outside = _make_screen("hash_ext", package_name="com.android.chrome", activity_name=".Browser")

    first = memory.get_recovery_action(outside)
    assert first is not None
    assert first.action == "back"
    assert first.test_category == "recovery"

    memory.record_step(1, outside, first, None, "Press BACK", outside, ui_changed=False)

    second = memory.get_recovery_action(outside)
    assert second is not None
    assert second.action == "restart_app"
    assert second.test_category == "recovery"


def test_stagnation_recovery_prefers_swipe_when_scrollable() -> None:
    memory = ExplorationMemory("com.example.app")
    scrollable = _make_screen("hash_s", scrollable=True)
    non_scrollable = _make_screen("hash_s", scrollable=False)
    tap_action = AgentAction(action="tap", element_id=0)

    for i in range(1, 4):
        memory.record_step(i, scrollable, tap_action, scrollable.elements[0].signature_key, "Tap", scrollable, False)

    rec1 = memory.get_recovery_action(scrollable)
    assert rec1 is not None
    assert rec1.action == "swipe"
    assert rec1.direction == "up"

    rec2 = memory.get_recovery_action(non_scrollable)
    assert rec2 is not None
    assert rec2.action == "back"

    memory.record_step(4, non_scrollable, rec2, None, "Press BACK", non_scrollable, False)
    rec3 = memory.get_recovery_action(non_scrollable)
    assert rec3 is not None
    assert rec3.action == "restart_app"


def test_ping_pong_loop_breaker() -> None:
    memory = ExplorationMemory("com.example.app")
    screen_a = _make_screen("hash_A", activity_name=".A")
    screen_b = _make_screen("hash_B", activity_name=".B")

    for s in (screen_a, screen_b, screen_a, screen_b):
        memory.record_screen(s)

    rec = memory.get_recovery_action(screen_b)
    assert rec is not None
    assert rec.action == "back"
    assert rec.test_category == "recovery"

    memory.last_action_type = "back"
    rec_after_back = memory.get_recovery_action(screen_b)
    assert rec_after_back is not None
    assert rec_after_back.action == "restart_app"


def test_blocks_element_and_recovers_on_repeated_same_element_even_with_content_change() -> None:
    memory = ExplorationMemory("com.example.app")
    screen = _make_screen("hash_login")
    sig = screen.elements[0].signature_key
    type_action = AgentAction(action="input_text", element_id=0, text="abc")

    for i in range(1, 4):
        memory.record_step(i, screen, type_action, sig, f'Type "abc" ({i})', screen, ui_changed=True)

    tried, blocked = memory.get_tried_and_blocked_ids(screen)
    assert 0 in tried
    assert 0 in blocked

    rec = memory.get_recovery_action(screen)
    assert rec is not None
    assert rec.action == "back"
    assert rec.test_category == "recovery"


def test_recovers_after_10_steps_on_same_screen_even_with_content_change() -> None:
    memory = ExplorationMemory("com.example.app")
    screen = _make_screen("hash_stuck")

    for i in range(1, 11):
        action = AgentAction(action="tap", element_id=0)
        # Alternate element signatures so only the same-screen guard triggers
        memory.record_step(i, screen, action, f"sig_{i}", f"Tap {i}", screen, ui_changed=True)

    rec = memory.get_recovery_action(screen)
    assert rec is not None
    assert rec.action == "back"
    assert rec.test_category == "recovery"


def test_signature_key_is_scroll_invariant_and_distinguishes_menu_items() -> None:
    btn_top = UIElement(
        index=0,
        class_name="Button",
        resource_id="cartBt",
        text="Add to cart",
        clickable=True,
        bounds=Bounds(left=100, top=2600, right=400, bottom=2700),
    )
    btn_scrolled = btn_top.model_copy(
        update={"bounds": Bounds(left=100, top=2300, right=400, bottom=2400)}
    )
    assert btn_top.signature_key == btn_scrolled.signature_key

    menu_login = UIElement(
        index=0,
        class_name="TextView",
        resource_id="itemTV",
        text="Log In",
        clickable=True,
        bounds=Bounds(left=0, top=200, right=300, bottom=280),
    )
    menu_webview = menu_login.model_copy(update={"text": "WebView"})
    assert menu_login.signature_key != menu_webview.signature_key


def test_jaccard_deduplicates_scrolled_same_screen() -> None:
    memory = ExplorationMemory("com.example.app")
    base_elements = [
        UIElement(
            index=i,
            class_name="Button",
            resource_id=f"btn_{i}",
            text=f"Btn {i}",
            clickable=True,
            bounds=Bounds(left=0, top=i * 100, right=200, bottom=i * 100 + 80),
        )
        for i in range(10)
    ]
    scrolled_elements = [
        el.model_copy(update={"bounds": Bounds(left=0, top=el.bounds.top - 200, right=200, bottom=el.bounds.bottom - 200)})
        for el in base_elements[:9]
    ] + [
        UIElement(
            index=9,
            class_name="Button",
            resource_id="btn_new",
            text="New",
            clickable=True,
            bounds=Bounds(left=0, top=900, right=200, bottom=980),
        )
    ]
    screen_1 = ScreenState(
        package_name="com.example.app",
        activity_name=".MainActivity",
        screen_hash="raw_1",
        elements=base_elements,
    )
    screen_2 = ScreenState(
        package_name="com.example.app",
        activity_name=".MainActivity",
        screen_hash="raw_2",
        elements=scrolled_elements,
    )

    h1 = memory.resolve_canonical_hash(screen_1)
    h2 = memory.resolve_canonical_hash(screen_2)
    assert h1 == "raw_1"
    assert h2 == "raw_1"


def test_login_gatekeeper_not_permanently_blocked_after_leaving_screen() -> None:
    memory = ExplorationMemory("com.example.app")
    login_screen = _make_screen("hash_login", activity_name=".Login")
    home_screen = _make_screen("hash_home", activity_name=".Home")
    login_sig = login_screen.elements[0].signature_key
    login_action = AgentAction(action="tap", element_id=0)

    # Use loginBtn 3 separate times across different flows (leaving screen between them)
    for step in (1, 3, 5):
        memory.record_step(step, login_screen, login_action, login_sig, "Tap login", home_screen, ui_changed=True)
        memory.record_step(step + 1, home_screen, AgentAction(action="back"), None, "BACK", login_screen, ui_changed=True)

    tried_counts, blocked = memory.get_element_markers(login_screen)
    assert tried_counts[0] == 3
    # Gatekeeper button must NOT be permanently blocked!
    assert 0 not in blocked
    prompt = login_screen.to_prompt_text(
        tried_element_ids=set(tried_counts.keys()),
        blocked_element_ids=blocked,
        tried_counts=tried_counts,
    )
    assert "[TRIED x3]" in prompt
