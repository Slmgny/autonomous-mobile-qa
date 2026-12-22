"""Unit tests for logcat crash, ANR, and native signal detection."""

from mobile_qa.android.logcat import LogcatParser


def test_detects_fatal_java_exception_for_target_package() -> None:
    parser = LogcatParser(target_package="com.example.shop")
    lines = [
        "12-20 01:30:00.100 E/AndroidRuntime( 4321): FATAL EXCEPTION: main",
        "12-20 01:30:00.101 E/AndroidRuntime( 4321): Process: com.example.shop, PID: 4321",
        "12-20 01:30:00.102 E/AndroidRuntime( 4321): java.lang.NullPointerException: Attempt to invoke virtual method",
        "12-20 01:30:00.103 E/AndroidRuntime( 4321): \tat com.example.shop.CartActivity.checkout(CartActivity.java:42)",
        "12-20 01:30:00.200 I/ActivityManager( 1000): Process com.example.shop has died.",
    ]

    events = [ev for line in lines if (ev := parser.feed_line(line)) is not None]
    assert len(events) == 1
    crash = events[0]
    assert crash.kind == "fatal_exception"
    assert crash.package_name == "com.example.shop"
    assert "NullPointerException" in crash.summary
    assert "CartActivity.java:42" in crash.stack_trace
    assert len(crash.signature) == 12


def test_ignores_crash_from_unrelated_package() -> None:
    parser = LogcatParser(target_package="com.example.shop")
    lines = [
        "12-20 01:30:00.100 E/AndroidRuntime( 5555): FATAL EXCEPTION: main",
        "12-20 01:30:00.101 E/AndroidRuntime( 5555): Process: com.other.app, PID: 5555",
        "12-20 01:30:00.102 E/AndroidRuntime( 5555): java.lang.IllegalStateException: boom",
        "12-20 01:30:00.200 I/System( 1000): unrelated line",
    ]

    events = [ev for line in lines if (ev := parser.feed_line(line)) is not None]
    assert events == []


def test_detects_anr_event() -> None:
    parser = LogcatParser(target_package="com.example.shop")
    lines = [
        "12-20 01:31:00.100 E/ActivityManager( 1000): ANR in com.example.shop (.MainActivity)",
        "12-20 01:31:00.101 E/ActivityManager( 1000): Reason: Input dispatching timed out",
        "12-20 01:31:00.200 I/WindowManager( 1000): Done",
    ]

    events = [ev for line in lines if (ev := parser.feed_line(line)) is not None]
    assert len(events) == 1
    assert events[0].kind == "anr"
    assert "Input dispatching timed out" in events[0].summary


def test_detects_native_crash() -> None:
    parser = LogcatParser(target_package="com.example.shop")
    lines = [
        "12-20 01:32:00.100 F/libc    ( 6789): Fatal signal 11 (SIGSEGV), code 1 (SEGV_MAPERR)",
        "12-20 01:32:00.101 F/DEBUG   ( 6790): pid: 6789, tid: 6789, name: main  >>> com.example.shop <<<",
        "12-20 01:32:00.102 F/DEBUG   ( 6790): backtrace:",
        "12-20 01:32:00.200 I/ActivityManager( 1000): Process died",
    ]

    events = [ev for line in lines if (ev := parser.feed_line(line)) is not None]
    assert len(events) == 1
    assert events[0].kind == "native_crash"
    assert "SIGSEGV" in events[0].summary
