"""Unit tests for UIAutomator XML parser and screen hashing."""

from mobile_qa.android.parser import compute_screen_hash, parse_bounds, parse_ui_xml

SAMPLE_XML = """<?xml version='1.0' encoding='UTF-8' standalone='yes' ?>
<hierarchy rotation="0">
  <node index="0" text="" resource-id="" class="android.widget.FrameLayout" package="com.example.shop" clickable="false" enabled="true" bounds="[0,0][1080,2400]">
    <node index="0" text="" resource-id="com.android.systemui:id/statusBarBackground" class="android.view.View" package="com.android.systemui" clickable="false" enabled="true" bounds="[0,0][1080,80]" />
    <node index="1" text="Welcome to Demo Shop" resource-id="com.example.shop:id/title" class="android.widget.TextView" package="com.example.shop" clickable="false" enabled="true" bounds="[40,120][600,200]" />
    <node index="2" text="" resource-id="com.example.shop:id/email_input" class="android.widget.EditText" package="com.example.shop" hint="Email" clickable="true" enabled="true" bounds="[40,260][1040,380]" />
    <node index="3" text="" resource-id="com.example.shop:id/add_cart_container" class="android.widget.LinearLayout" package="com.example.shop" clickable="true" enabled="true" bounds="[40,420][1040,540]">
      <node index="0" text="Add to Cart" resource-id="" class="android.widget.TextView" package="com.example.shop" clickable="false" enabled="true" bounds="[80,450][400,510]" />
      <node index="1" text="$19.99" resource-id="" class="android.widget.TextView" package="com.example.shop" clickable="false" enabled="true" bounds="[800,450][1000,510]" />
    </node>
    <node index="4" text="Hidden offscreen" resource-id="com.example.shop:id/offscreen" class="android.widget.Button" package="com.example.shop" clickable="true" enabled="true" bounds="[0,2500][1080,2600]" />
  </node>
</hierarchy>
"""


def test_parse_bounds_valid_and_invalid() -> None:
    b = parse_bounds("[10,20][110,220]")
    assert b is not None
    assert b.center == (60, 120)
    assert b.width == 100
    assert b.height == 200
    assert parse_bounds("[100,100][100,200]") is None
    assert parse_bounds("invalid") is None


def test_parse_ui_xml_extracts_interactive_and_aggregates_container_text() -> None:
    state = parse_ui_xml(
        SAMPLE_XML,
        package_name="com.example.shop",
        activity_name=".MainActivity",
        screen_size=(1080, 2400),
    )

    assert state.package_name == "com.example.shop"
    assert state.activity_name == ".MainActivity"
    assert len(state.screen_hash) == 12

    # Only interactive elements should be indexed: EditText + clickable LinearLayout
    # Offscreen button and systemui status bar must be excluded.
    # Informational TextView ("Welcome to Demo Shop") goes into visible_texts (read-only).
    assert len(state.elements) == 2

    email = state.elements[0]
    assert email.class_name == "EditText"
    assert email.resource_id == "email_input"
    assert email.editable is True

    add_btn = state.elements[1]
    assert add_btn.class_name == "LinearLayout"
    assert add_btn.resource_id == "add_cart_container"
    assert add_btn.clickable is True
    assert "Add to Cart" in add_btn.text
    assert "$19.99" in add_btn.text

    assert "Welcome to Demo Shop" in state.visible_texts
    prompt_text = state.to_prompt_text()
    assert "Interactive Elements (2):" in prompt_text
    assert "Visible Texts (read-only, do NOT tap):" in prompt_text
    assert "Welcome to Demo Shop" in prompt_text


def test_screen_hash_ignores_dynamic_numbers() -> None:
    xml_a = """<hierarchy><node class="android.widget.Button" package="com.app" text="Cart (1)" clickable="true" bounds="[0,0][200,100]" /></hierarchy>"""
    xml_b = """<hierarchy><node class="android.widget.Button" package="com.app" text="Cart (99)" clickable="true" bounds="[0,0][200,100]" /></hierarchy>"""

    state_a = parse_ui_xml(xml_a, package_name="com.app", activity_name=".Home")
    state_b = parse_ui_xml(xml_b, package_name="com.app", activity_name=".Home")
    assert state_a.screen_hash == state_b.screen_hash

    other_act_hash = compute_screen_hash("com.app", ".Checkout", state_a.elements)
    assert other_act_hash != state_a.screen_hash


def test_content_hash_changes_on_text_and_counter_updates() -> None:
    xml_a = """<hierarchy>
      <node class="android.widget.Button" package="com.app" resource-id="com.app:id/plus" text="+" clickable="true" bounds="[0,0][100,100]" />
      <node class="android.widget.TextView" package="com.app" text="Qty: 1" clickable="false" bounds="[0,120][200,180]" />
    </hierarchy>"""
    xml_b = """<hierarchy>
      <node class="android.widget.Button" package="com.app" resource-id="com.app:id/plus" text="+" clickable="true" bounds="[0,0][100,100]" />
      <node class="android.widget.TextView" package="com.app" text="Qty: 2" clickable="false" bounds="[0,120][200,180]" />
      <node class="android.widget.TextView" package="com.app" text="Please provide your full name" clickable="false" bounds="[0,200][500,260]" />
    </hierarchy>"""

    state_a = parse_ui_xml(xml_a, package_name="com.app", activity_name=".Cart")
    state_b = parse_ui_xml(xml_b, package_name="com.app", activity_name=".Cart")

    assert state_a.screen_hash == state_b.screen_hash
    assert state_a.content_hash != state_b.content_hash
    assert "Please provide your full name" in state_b.visible_texts
