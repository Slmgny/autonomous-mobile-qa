"""Background Android logcat monitor for detecting crashes, ANRs, and native signals."""

from __future__ import annotations

import hashlib
import re
import subprocess
import threading
from datetime import datetime, timezone

from mobile_qa.config import find_adb_path
from mobile_qa.models import CrashEvent, CrashKind

_ANDROID_RUNTIME_RE = re.compile(r"AndroidRuntime(?:\(\s*\d+\))?:\s*(.*)$")
_ACTIVITY_MANAGER_RE = re.compile(r"ActivityManager(?:\(\s*\d+\))?:\s*(.*)$")
_FATAL_EXC_RE = re.compile(r"AndroidRuntime(?:\(\s*\d+\))?:\s+FATAL EXCEPTION:")
_PROCESS_RE = re.compile(r"Process:\s+([a-zA-Z0-9_.-]+),\s+PID:")
_ANR_RE = re.compile(r"ActivityManager(?:\(\s*\d+\))?:\s+ANR in\s+([a-zA-Z0-9_.-]+)")
_NATIVE_SIGNAL_RE = re.compile(r"Fatal signal\s+(\d+)\s+\(([^)]+)\)")
_DEBUG_PROCESS_RE = re.compile(r">>>\s+([a-zA-Z0-9_.-]+)\s+<<<")


def compute_crash_signature(kind: CrashKind, package_name: str, summary: str, stack_trace: str) -> str:
    """Compute a deduplication signature from crash kind, package, and top frames."""
    lines = [line.strip() for line in stack_trace.splitlines() if line.strip()]
    key_frames = [
        line for line in lines if "Exception" in line or "Error" in line or line.startswith("at ")
    ][:4]
    raw = "|".join([kind, package_name, summary.strip(), *key_frames])
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:12]


class LogcatParser:
    """Stateful line-by-line parser for Android logcat crash/ANR blocks."""

    def __init__(self, target_package: str | None = None) -> None:
        self.target_package = target_package
        self._mode: CrashKind | None = None
        self._buffer: list[str] = []
        self._detected_package: str = ""
        self._summary: str = ""

    def feed_line(self, line: str) -> CrashEvent | None:
        """Process one logcat line. Returns a completed CrashEvent when a block ends."""
        stripped = line.rstrip("\r\n")

        # Start of Java FATAL EXCEPTION block
        if _FATAL_EXC_RE.search(stripped):
            finished = self.flush()
            self._mode = "fatal_exception"
            self._buffer = [stripped]
            self._detected_package = ""
            self._summary = "FATAL EXCEPTION"
            return finished

        # Start of ANR block
        anr_match = _ANR_RE.search(stripped)
        if anr_match:
            finished = self.flush()
            self._mode = "anr"
            self._buffer = [stripped]
            self._detected_package = anr_match.group(1)
            self._summary = f"ANR in {self._detected_package}"
            return finished

        # Start of Native crash block
        native_match = _NATIVE_SIGNAL_RE.search(stripped)
        if native_match:
            finished = self.flush()
            self._mode = "native_crash"
            self._buffer = [stripped]
            self._detected_package = ""
            self._summary = f"Fatal signal {native_match.group(1)} ({native_match.group(2)})"
            return finished

        # Continuation lines for active block
        if self._mode == "fatal_exception":
            runtime_match = _ANDROID_RUNTIME_RE.search(stripped)
            if runtime_match:
                self._buffer.append(stripped)
                proc_match = _PROCESS_RE.search(stripped)
                if proc_match:
                    self._detected_package = proc_match.group(1)
                else:
                    msg = runtime_match.group(1).strip()
                    if self._summary == "FATAL EXCEPTION" and (
                        "Exception" in msg or "Error" in msg or ":" in msg
                    ):
                        self._summary = msg
                return None
            return self.flush()

        if self._mode == "anr":
            am_match = _ACTIVITY_MANAGER_RE.search(stripped)
            if am_match and len(self._buffer) < 12:
                self._buffer.append(stripped)
                if "Reason:" in stripped:
                    self._summary = stripped.split("Reason:", 1)[1].strip()
                return None
            return self.flush()

        if self._mode == "native_crash":
            if ("DEBUG" in stripped or "libc" in stripped) and len(self._buffer) < 25:
                self._buffer.append(stripped)
                proc_match = _DEBUG_PROCESS_RE.search(stripped)
                if proc_match:
                    self._detected_package = proc_match.group(1)
                return None
            return self.flush()

        return None

    def flush(self) -> CrashEvent | None:
        """Finalize and return any in-progress crash block."""
        if self._mode is None or not self._buffer:
            self._reset()
            return None

        pkg = self._detected_package
        stack_trace = "\n".join(self._buffer)

        # Filter by target_package if specified
        if self.target_package:
            matches_pkg = pkg == self.target_package or self.target_package in stack_trace
            if not matches_pkg:
                self._reset()
                return None

        event = CrashEvent(
            timestamp=datetime.now(timezone.utc),
            kind=self._mode,
            package_name=pkg or (self.target_package or "unknown"),
            summary=self._summary,
            stack_trace=stack_trace,
            signature=compute_crash_signature(
                self._mode,
                pkg or (self.target_package or "unknown"),
                self._summary,
                stack_trace,
            ),
        )
        self._reset()
        return event

    def _reset(self) -> None:
        self._mode = None
        self._buffer = []
        self._detected_package = ""
        self._summary = ""


class LogcatMonitor:
    """Thread-safe background `adb logcat` watcher."""

    def __init__(
        self,
        target_package: str | None = None,
        serial: str | None = None,
        adb_path: str | None = None,
    ) -> None:
        self.adb_path = find_adb_path(adb_path)
        self.serial = serial
        self.target_package = target_package
        self._parser = LogcatParser(target_package=target_package)
        self._process: subprocess.Popen[str] | None = None
        self._thread: threading.Thread | None = None
        self._stop_event = threading.Event()
        self._lock = threading.Lock()
        self._pending_events: list[CrashEvent] = []
        self._all_events: list[CrashEvent] = []

    def _adb_base_cmd(self) -> list[str]:
        cmd = [self.adb_path]
        if self.serial:
            cmd.extend(["-s", self.serial])
        return cmd

    def clear_buffer(self) -> None:
        """Clear existing Android logcat buffer before a test run."""
        subprocess.run(
            [*self._adb_base_cmd(), "logcat", "-c"],
            capture_output=True,
            timeout=5.0,
            check=False,
        )

    def start(self, clear_first: bool = True) -> None:
        """Start streaming logcat in a daemon background thread."""
        if self._thread is not None and self._thread.is_alive():
            return
        if clear_first:
            self.clear_buffer()

        self._stop_event.clear()
        cmd = [*self._adb_base_cmd(), "logcat", "-v", "time", "*:E", "ActivityManager:I", "DEBUG:I"]
        self._process = subprocess.Popen(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            text=True,
            encoding="utf-8",
            errors="replace",
            bufsize=1,
        )
        self._thread = threading.Thread(target=self._reader_loop, name="logcat-monitor", daemon=True)
        self._thread.start()

    def _reader_loop(self) -> None:
        assert self._process is not None and self._process.stdout is not None
        try:
            for line in self._process.stdout:
                if self._stop_event.is_set():
                    break
                event = self._parser.feed_line(line)
                if event is not None:
                    self._record_event(event)
        finally:
            trailing = self._parser.flush()
            if trailing is not None:
                self._record_event(trailing)

    def _record_event(self, event: CrashEvent) -> None:
        with self._lock:
            self._pending_events.append(event)
            self._all_events.append(event)

    def drain_events(self) -> list[CrashEvent]:
        """Return and clear newly captured crash events since the last check."""
        with self._lock:
            events = list(self._pending_events)
            self._pending_events.clear()
            return events

    def get_all_events(self) -> list[CrashEvent]:
        """Return all crash events captured during this monitor session."""
        with self._lock:
            return list(self._all_events)

    def stop(self) -> None:
        """Terminate the background logcat process and join the reader thread."""
        self._stop_event.set()
        if self._process is not None:
            try:
                self._process.terminate()
                self._process.wait(timeout=3.0)
            except Exception:
                try:
                    self._process.kill()
                except Exception:
                    pass
            self._process = None
        if self._thread is not None:
            self._thread.join(timeout=2.0)
            self._thread = None

    def __enter__(self) -> LogcatMonitor:
        self.start()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.stop()
