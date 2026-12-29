"""Interactive device routing. Hold the trial lock throughout editing."""

import curses
import subprocess
import threading
from pathlib import Path

from PIL import Image

from . import bench_devices as bench
from .diagnostics import ERRORS, bench_lock, camera_command, link_info
from .terminal_images import Previews

LABELS = ("Top camera", "Left camera", "Right camera", "Left arm", "Right arm")


def discover():
    cameras = {}
    for folder in ("by-id", "by-path"):
        for path in sorted(Path("/dev/v4l", folder).glob("*-video-index0")):
            try:
                node = path.resolve(strict=True)
                if Path("/sys/class/video4linux", node.name, "device").exists():
                    cameras.setdefault(node, str(path))
            except OSError:
                continue
    ports = {}
    for path in sorted(Path("/sys/class/net").iterdir()):
        try:
            if (path / "type").read_text().strip() == "280":
                link_info(path.name)
                ports[path.name] = bench.port(path.name)
        except ERRORS:
            continue
    return cameras, ports


def cycle(values, index, choices, step):
    """An occupied choice exchanges roles rather than duplicating a device."""
    if not choices:
        return
    old = values[index]
    if old in choices:
        choice = choices[(choices.index(old) + step) % len(choices)]
    else:
        choice = choices[0 if step > 0 else -1]
    if choice in values:
        values[values.index(choice)] = old
    values[index] = choice


class Stream:
    """Keep only the latest frame. Close the old camera before switching."""

    def __init__(self, path):
        self.frame = None
        self.message = "Opening camera …"
        self.process = subprocess.Popen(
            camera_command(path, live=True),
            stdout=subprocess.PIPE,
            stdin=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        self.reader = threading.Thread(target=self.read, daemon=True)
        self.reader.start()

    def read(self):
        size = 640 * 360 * 3
        while True:
            raw = self.process.stdout.read(size)
            if len(raw) != size:
                self.message = "No video · check camera connection and permissions"
                self.frame = None
                return
            self.frame = Image.frombytes("RGB", (640, 360), raw)
            self.message = ""

    def close(self):
        self.process.kill()
        self.process.wait()
        self.reader.join()
        self.process.stdout.close()


def describe(value, index, cameras, ports):
    if index >= 3:
        return f"{value}   ·   {ports.get(value, 'disconnected')}"
    node = Path(value).resolve()
    if node not in cameras:
        return f"{value}   ·   disconnected"
    name = Path(value).name.removesuffix("-video-index0")
    return f"{node.name}   ·   {name}"


def edit(screen, keypress):
    stream = None
    preview = Previews()
    with bench_lock():
        try:
            cameras, ports = discover()
            previous_ports = bench.saved().get("ports", {})
            links, paths = bench.devices()
            values = [cameras.get(Path(p).resolve(), p) for p in paths] + links
            selected = 0
            current = None
            previous = None
            error = ""
            confirm = paste = False
            while True:
                height, width = screen.getmaxyx()
                path = (
                    values[selected]
                    if selected < 3 and values[selected] in cameras.values()
                    else None
                )
                if path != current:
                    if stream:
                        stream.close()
                        stream = None
                    current = path
                    if path:
                        try:
                            stream = Stream(path)
                        except ERRORS as exc:
                            error = str(exc)
                frame = stream.frame if stream else None
                layout = (height, width, selected, id(frame))
                if previous != layout:
                    preview.clear(screen)
                screen.erase()

                def put(y, text, bold=False, width=width):
                    try:
                        safe = "".join(c if c.isprintable() else " " for c in text)
                        screen.addnstr(
                            y, 2, safe, max(1, width - 4), curses.A_BOLD if bold else 0
                        )
                    except curses.error:
                        pass

                put(0, "◆ MrRobo  /  Device mapping   ·   draft", True)
                for i, value in enumerate(values):
                    marker = "▸" if i == selected else " "
                    detail = describe(value, i, cameras, ports)
                    if (
                        i >= 3
                        and value in previous_ports
                        and previous_ports[value] != ports.get(value)
                    ):
                        detail += f"  ·  was {previous_ports[value]}"
                    put(
                        i + 2,
                        f"{marker} {LABELS[i]:13} {detail}",
                        i == selected,
                    )
                if stream:
                    put(8, stream.message or f"Live  /  {LABELS[selected]}", True)
                elif selected >= 3:
                    put(
                        8,
                        "Check the physical USB ports and cable labels before saving.",
                    )
                    put(9, "Mapping changes never send motor commands.")
                put(
                    height - 4,
                    error or "Choosing an assigned device swaps the two roles.",
                )
                put(height - 3, "↑↓ role   ←→ device   Ctrl+S save   Esc discard", True)
                if confirm:
                    put(
                        height - 2,
                        "Both arms disabled and assignments verified? Y save · N back",
                        True,
                    )
                screen.refresh()
                if frame and layout != previous and height >= 15:
                    preview.draw([frame], width - 4, 9, height - 13)
                previous = layout
                key = keypress(screen)
                if key in ("paste", "pasted"):
                    paste = key == "paste"
                elif paste:
                    continue
                elif key in ("esc", 3):
                    return "Changes discarded"
                elif confirm:
                    if key in ("n", "N"):
                        confirm = False
                    elif key in ("y", "Y"):
                        confirm = False
                        try:
                            available, _ = discover()
                            if any(p not in available.values() for p in values[:3]):
                                raise ValueError("Choose three connected cameras")
                            bench.store(values[3:], values[:3], ports)
                            return "Saved · applies to physical trials"
                        except ERRORS as exc:
                            error = str(exc)
                elif key in (curses.KEY_UP, curses.KEY_DOWN):
                    selected = (selected + (1 if key == curses.KEY_DOWN else -1)) % 5
                    error = ""
                elif key in (curses.KEY_LEFT, curses.KEY_RIGHT):
                    choices = list(cameras.values()) if selected < 3 else list(ports)
                    cycle(
                        values, selected, choices, 1 if key == curses.KEY_RIGHT else -1
                    )
                    error = "" if choices else "No connected devices found"
                elif key == 19:
                    confirm = True
        finally:
            if stream:
                stream.close()
            preview.clear(screen)
