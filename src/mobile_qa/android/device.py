"""Android device interaction wrapper combining uiautomator2 and adb."""

from __future__ import annotations

import os
import subprocess
import time
from pathlib import Path

import uiautomator2 as u2

from mobile_qa.android.parser import parse_ui_xml
from mobile_qa.config import find_adb_path
from mobile_qa.models import AgentAction, ScreenState


class AndroidDevice:
    """High-level controller for an Android emulator or physical device."""

    def __init__(self, serial: str | None = None, adb_path: str | None = None) -> None:
        self.adb_path = find_adb_path(adb_path)
        self._ensure_adb_on_path()
        self.serial = serial
        self._device: u2.Device | None = None
        self._screen_size: tuple[int, int] | None = None

    def _ensure_adb_on_path(self) -> None:
        """Ensure adbutils/uiautomator2 can discover adb even if not in system PATH."""
        adb_dir = str(Path(self.adb_path).parent)
        current_path = os.environ.get("PATH", "")
        if adb_dir.lower() not in current_path.lower():
            os.environ["PATH"] = f"{adb_dir}{os.pathsep}{current_path}"

    def _adb_base_cmd(self) -> list[str]:
        cmd = [self.adb_path]
        if self.serial:
            cmd.extend(["-s", self.serial])
        return cmd

    def run_adb(self, *args: str, timeout: float = 15.0) -> subprocess.CompletedProcess[str]:
        """Run an adb subcommand and return the CompletedProcess."""
        cmd = [*self._adb_base_cmd(), *args]
        return subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=timeout,
            check=False,
        )

    @classmethod
    def list_devices(cls, adb_path: str | None = None) -> list[dict[str, str]]:
        """List connected Android devices/emulators reported by `adb devices -l`."""
        resolved_adb = find_adb_path(adb_path)
        result = subprocess.run(
            [resolved_adb, "devices", "-l"],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=10.0,
            check=False,
        )
        devices: list[dict[str, str]] = []
        for line in result.stdout.splitlines()[1:]:
            line = line.strip()
            if not line:
                continue
            parts = line.split()
            if len(parts) >= 2:
                devices.append(
                    {
                        "serial": parts[0],
                        "state": parts[1],
                        "details": " ".join(parts[2:]),
                    }
                )
        return devices

    @property
    def u2(self) -> u2.Device:
        if self._device is None:
            self.connect()
        assert self._device is not None
        return self._device

    def connect(self) -> None:
        """Connect to the target device via uiautomator2."""
        if not self.serial:
            online = [d for d in self.list_devices(self.adb_path) if d["state"] == "device"]
            if not online:
                raise RuntimeError(
                    "No online Android emulator/device found. Start an Android Virtual Device (AVD) first."
                )
            self.serial = online[0]["serial"]

        self._device = u2.connect(self.serial)
        info = self._device.window_size()
        self._screen_size = (int(info[0]), int(info[1]))

    @property
    def screen_size(self) -> tuple[int, int]:
        if self._screen_size is None:
            info = self.u2.window_size()
            self._screen_size = (int(info[0]), int(info[1]))
        return self._screen_size

    def get_current_app(self) -> tuple[str, str]:
        """Return (package_name, activity_name) of the foreground app."""
        current = self.u2.app_current()
        pkg = current.get("package", "") or ""
        act = current.get("activity", "") or ""
        return pkg, act

    def dump_hierarchy(self) -> str:
        """Dump the current window UI hierarchy XML."""
        return self.u2.dump_hierarchy(compressed=False)

    def get_screen_state(self, max_elements: int = 80) -> ScreenState:
        """Capture and parse the current UI state into a ScreenState."""
        pkg, act = self.get_current_app()
        xml_content = self.dump_hierarchy()
        return parse_ui_xml(
            xml_content=xml_content,
            package_name=pkg,
            activity_name=act,
            screen_size=self.screen_size,
            max_elements=max_elements,
        )

    def screenshot(self, output_path: Path) -> Path:
        """Save a PNG screenshot of the current device screen."""
        output_path.parent.mkdir(parents=True, exist_ok=True)
        self.u2.screenshot(str(output_path))
        return output_path

    def launch_app(self, package_name: str, clear_data: bool = False, wait_sec: float = 2.0) -> None:
        """Start the target application, optionally clearing app data first."""
        if clear_data:
            self.u2.app_clear(package_name)
        self.u2.app_start(package_name, stop=True)
        if wait_sec > 0:
            time.sleep(wait_sec)

    def stop_app(self, package_name: str) -> None:
        """Force-stop the target application."""
        self.u2.app_stop(package_name)

    def is_app_running(self, package_name: str) -> bool:
        """Check whether the app currently has a live process via `adb shell pidof`."""
        res = self.run_adb("shell", "pidof", package_name, timeout=5.0)
        return res.returncode == 0 and bool(res.stdout.strip())

    def execute_action(
        self,
        action: AgentAction,
        screen: ScreenState,
        target_package: str | None = None,
    ) -> str:
        """Execute a structured AgentAction and return a human-readable step description."""
        d = self.u2
        act = action.action

        if act == "back":
            d.press("back")
            return "Press BACK"

        if act == "enter":
            d.press("enter")
            return "Press ENTER"

        if act == "wait":
            time.sleep(1.5)
            return "Wait 1.5s"

        if act == "restart_app":
            pkg = target_package or screen.package_name
            if not pkg:
                raise ValueError("Cannot restart app: no target package known.")
            self.launch_app(pkg, clear_data=False)
            return f"Restart app ({pkg})"

        if act == "swipe":
            direction = action.direction or "up"
            sw, sh = self.screen_size
            cx, cy = sw // 2, sh // 2
            # Natural finger swipe directions:
            # 'up' scrolls content down (finger moves from bottom to top).
            coords = {
                "up": (cx, int(sh * 0.78), cx, int(sh * 0.22)),
                "down": (cx, int(sh * 0.25), cx, int(sh * 0.78)),
                "left": (int(sw * 0.82), cy, int(sw * 0.18), cy),
                "right": (int(sw * 0.18), cy, int(sw * 0.82), cy),
            }
            x1, y1, x2, y2 = coords[direction]
            d.swipe(x1, y1, x2, y2, duration=0.35)
            return f"Swipe {direction}"

        # Element-targeted actions
        if action.element_id is None:
            raise ValueError(f"Action '{act}' requires an element_id.")
        element = screen.get_element(action.element_id)
        if element is None:
            raise ValueError(f"Element [{action.element_id}] not found on current screen.")

        x, y = element.bounds.center
        visible = (element.text or element.content_desc).strip()
        if element.resource_id and visible:
            label = f"{element.resource_id} ({visible[:32]})"
        else:
            label = element.resource_id or visible or element.class_name

        if act == "tap":
            d.click(x, y)
            return f'Tap [{element.index}] {element.class_name} "{label}" at ({x}, {y})'

        if act == "long_tap":
            d.long_click(x, y, duration=0.8)
            return f'Long-tap [{element.index}] {element.class_name} "{label}" at ({x}, {y})'

        if act in ("input_text", "clear_and_type"):
            text_value = action.text if action.text is not None else ""
            d.click(x, y)
            time.sleep(0.3)
            if act == "clear_and_type":
                try:
                    d.clear_text()
                except Exception:
                    # Fallback: select all + delete via keyevents
                    d.press("move_end")
            if text_value:
                d.send_keys(text_value, clear=False)
            verb = "Clear and type" if act == "clear_and_type" else "Type"
            return f'{verb} "{text_value}" into [{element.index}] {element.class_name} "{label}"'

        raise ValueError(f"Unsupported action type: {act}")
