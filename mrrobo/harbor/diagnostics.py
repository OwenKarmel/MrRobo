"""Host-only capture checks and CAN diagnostics before an episode."""

import curses
import fcntl
import json
import os
import shutil
import socket
import stat
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from pathlib import Path

from PIL import Image

from mrrobo.rigd.protocol import (
    AUTO_STATUS,
    MODE,
    MODELS,
    READ,
    SIGNATURE,
    STATUS,
    Feedback,
    Frame,
    request,
)
from mrrobo.rigd.wire import allowed

from .bench_devices import check_ports, devices, saved
from .terminal_images import Previews, graphics

IP = "/usr/sbin/ip"
ROLES = ("Top", "Left", "Right")
RATE = 1_000_000
ERRORS = (OSError, ValueError, subprocess.SubprocessError)


@contextmanager
def bench_lock():
    path = "/run/lock/rigd-real.lock"
    try:
        fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    except FileNotFoundError:
        fd = os.open(path, os.O_CREAT | os.O_EXCL | os.O_RDWR, 0o644)
    try:
        if not stat.S_ISREG(os.fstat(fd).st_mode):
            raise ValueError("Invalid bench lock")
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise ValueError("Bench in use. Close the active trial first.") from exc
        yield
    finally:
        os.close(fd)


def link_info(name):
    # Only accept an actual named interface, never an ip option or wildcard.
    if not name or name.startswith("-") or len(name) > 15:
        raise ValueError("Invalid CAN name")
    result = subprocess.run(
        [IP, "-details", "-statistics", "-json", "link", "show", "dev", name],
        capture_output=True,
        text=True,
        timeout=3,
        check=True,
    )
    (info,) = json.loads(result.stdout)
    if info.get("ifname") != name or info.get("linkinfo", {}).get("info_kind") != "can":
        raise ValueError("Not a physical CAN interface")
    return info


def observe(name):
    seen, faults = set(), set()
    with socket.socket(socket.AF_CAN, socket.SOCK_RAW, socket.CAN_RAW) as sock:
        sock.bind((name,))
        deadline = time.monotonic() + 1
        while (remaining := deadline - time.monotonic()) > 0:
            sock.settimeout(remaining)
            try:
                raw, _, flags, _ = sock.recvmsg(72)
            except TimeoutError:
                break
            if flags & socket.MSG_DONTROUTE:
                continue  # Locally generated traffic cannot confirm a motor.
            try:
                frame = Frame.unpack(raw)
            except ValueError:
                continue
            if frame.kind not in (STATUS, AUTO_STATUS) or frame.source not in MODELS:
                continue
            if frame.kind == STATUS and frame.data.startswith(SIGNATURE):
                continue
            seen.add(frame.source)
            if Feedback.decode(frame).faults:
                faults.add(frame.source)
    if not seen:
        return "Passive silence · P to query IDs 1–7"
    ids = ",".join(map(str, sorted(seen)))
    return f"Motor IDs {ids}" + (f" · faults {sorted(faults)}" if faults else "")


def check_link(name):
    try:
        info = link_info(name)
    except subprocess.CalledProcessError:
        return "Missing or inaccessible", None
    problem, identity = link_problem(info)
    if problem:
        return problem, identity
    return "UP 1 Mbps · " + observe(name), None


def link_problem(info):
    data = info["linkinfo"].get("info_data", {})
    state = data.get("state", "unknown")
    rate = data.get("bittiming", {}).get("bitrate")
    identity = (info["ifindex"], info.get("parentdev"))
    if "UP" not in info["flags"]:
        usb = f" · USB {identity[1]}" if identity[1] else ""
        return f"DOWN · {state}{usb}", identity
    if (
        rate != RATE
        or state != "ERROR-ACTIVE"
        or set(data.get("ctrlmode", ())) & {"LOOPBACK", "LISTEN-ONLY"}
    ):
        return (
            f"CHECK · {state} · {rate or 'unknown'} bit/s · {data.get('ctrlmode', '')}",
            None,
        )
    return "", None


def motor_replies(sock, bus):
    """One mode read per motor. Accept only replies to the reserved probe host."""
    seen = set()
    for motor in MODELS:
        query = request(READ, motor, 0xFC, MODE.to_bytes(8, "little"))
        if not allowed(bus, query, real=True, probe=True):
            raise ValueError("Wire gate rejected motor read")
        sock.settimeout(0.05)
        sock.sendall(query.pack())
        deadline = time.monotonic() + 0.05
        expected = request(READ, 0xFC, motor).id
        while (remaining := deadline - time.monotonic()) > 0:
            sock.settimeout(remaining)
            try:
                raw, _, flags, _ = sock.recvmsg(72)
            except TimeoutError:
                break
            if flags & socket.MSG_DONTROUTE:
                continue
            try:
                reply = Frame.unpack(raw)
            except ValueError:
                continue
            if reply.id == expected and reply.data[:4] == query.data[:4]:
                seen.add(motor)
                break
    return seen


def probe_motors():
    """Keep probes exclusive with hardware trials and device remapping."""
    with bench_lock():
        links, _ = devices()
        if len(set(links)) != 2:
            raise ValueError("Map two distinct CAN links first")
        check_ports(links)
        rows = []
        for bus, name in enumerate(links):
            side = ("Left", "Right")[bus]
            try:
                with socket.socket(
                    socket.AF_CAN, socket.SOCK_RAW, socket.CAN_RAW
                ) as sock:
                    sock.bind((name,))
                    problem, _ = link_problem(link_info(name))
                    if problem:
                        summary = f"Skipped · {problem}"
                    else:
                        seen = motor_replies(sock, bus)
                        missing = sorted(set(MODELS) - seen)
                        summary = f"{len(seen)}/{len(MODELS)} replied"
                        if missing:
                            summary += " · missing IDs " + ", ".join(map(str, missing))
            except ERRORS as exc:
                summary = f"Probe failed · {exc}"
            rows.append(f"{side:5} {name}   {summary}")
        return rows


def bring_up(targets):
    """Pin the confirmed devices and leave all already-active links alone."""
    prefix = [] if os.geteuid() == 0 else ["/usr/bin/sudo", "-n"]
    check_ports(targets)
    for name, identity in targets.items():
        if name not in devices()[0]:
            raise ValueError("CAN assignment changed")
        info = link_info(name)
        if (
            identity != (info["ifindex"], info.get("parentdev"))
            or "UP" in info["flags"]
        ):
            raise ValueError(f"{name} changed · refresh before retrying")
        subprocess.run(
            [
                *prefix,
                IP,
                "link",
                "set",
                "dev",
                name,
                "up",
                "type",
                "can",
                "bitrate",
                str(RATE),
            ],
            check=True,
            timeout=5,
        )


def camera_command(path, live=False):
    node = Path(path).resolve(strict=True)
    info = node.stat()
    if not stat.S_ISCHR(info.st_mode) or os.major(info.st_rdev) != 81:
        raise ValueError("Expected a video capture device")
    search = str(Path(sys.executable).parent) + os.pathsep + os.getenv("PATH", "")
    ffmpeg = shutil.which("ffmpeg", path=search)
    if not ffmpeg:
        raise ValueError("Missing ffmpeg")
    # C270 cameras can return dark startup frames for about a second.
    output = (
        ["-vf", "fps=5,scale=640:360"]
        if live
        else ["-frames:v", "4", "-vf", "trim=start_frame=36,scale=1280:720"]
    )
    return [
        ffmpeg,
        "-nostdin",
        "-loglevel",
        "error",
        "-f",
        "v4l2",
        "-input_format",
        "mjpeg",
        "-video_size",
        "1280x720",
        "-framerate",
        "30",
        "-i",
        str(node),
        *output,
        "-pix_fmt",
        "rgb24",
        "-f",
        "rawvideo",
        "pipe:1",
    ]


def camera(path):
    result = subprocess.run(
        camera_command(path), check=False, capture_output=True, timeout=6
    )
    size = 1280 * 720 * 3
    if result.returncode or len(result.stdout) != 4 * size:
        detail = result.stderr.decode(errors="replace").strip().splitlines()
        raise ValueError(detail[0] if detail else "Incomplete stream")
    pixels = result.stdout[-size:]
    frame = Image.frombytes("RGB", (1280, 720), pixels)
    lo, hi = frame.convert("L").getextrema()
    if hi - lo < 8:
        return "Low contrast · check lens", frame
    if pixels == result.stdout[:size]:
        return "Identical frames · check stream", frame
    return "4 frames · 720p requested", frame


def sample():
    links, paths = devices()
    if len(set(links)) != 2:
        raise ValueError("Both arms mapped to the same CAN link")
    nodes = [Path(p).resolve() for p in paths]
    names = list(dict.fromkeys([*links, "can0", "can1"]))
    results = []
    targets = {}
    pictures = []
    unavailable = []
    with ThreadPoolExecutor(max_workers=7) as pool:
        buses = [pool.submit(check_link, n) for n in names]
        captures = [
            pool.submit(camera, p) if nodes.count(node) == 1 else None
            for p, node in zip(paths, nodes)
        ]
        for i, (name, future) in enumerate(zip(names, buses)):
            try:
                message, down = future.result()
                if down and name in links:
                    targets[name] = down
            except ERRORS as exc:
                message = str(exc)
            if name in links and not message.startswith("UP "):
                unavailable.append(f"{name} {message}")
            side = ("Left", "Right")[i] if i < 2 else "Host"
            results.append(f"{side:5} {name}   {message}")
        for role, path, future in zip(ROLES, paths, captures):
            try:
                if future is None:
                    raise ValueError("Duplicate camera mapping")
                message, image = future.result()
            except ERRORS as exc:
                message, image = str(exc), None
            serial = Path(path).name.removesuffix("-video-index0").split("_")[-1]
            results.append(
                f"{role:5} {Path(path).resolve().name}  {serial}   {message}"
            )
            pictures.append(image)
    reason = ""
    try:
        check_ports(links)
    except ERRORS as exc:
        reason = str(exc)
        targets.clear()
    if not targets and not reason:
        reason = (
            unavailable[0]
            if unavailable
            else "Both configured CAN interfaces are already up"
        )
    return results, targets, pictures, reason


def activate(targets):
    curses.def_prog_mode()
    curses.endwin()
    try:
        with bench_lock():
            if os.geteuid() != 0:
                subprocess.run(["/usr/bin/sudo", "-v"], check=True)
            bring_up(targets)
    finally:
        curses.reset_prog_mode()
        curses.flushinp()


def show(screen, keypress, mode):
    previews = Previews()
    try:
        _show(screen, keypress, mode, previews)
    finally:
        previews.clear(screen)


def _show(screen, keypress, mode, previews):
    drawn = None
    refresh = True
    confirm = paste = False
    selected = 0
    notice = ""
    while True:
        height, width = screen.getmaxyx()
        screen.erase()

        def put(row, text, x=2, bold=False, width=width):
            try:
                text = "".join(c if c.isprintable() else " " for c in text)
                screen.addnstr(
                    row, x, text, max(1, width - x - 1), curses.A_BOLD if bold else 0
                )
            except curses.error:
                pass

        put(
            0,
            "◆ MrRobo   /   Bench diagnostics   ·   Physical devices",
            bold=True,
        )
        if refresh:
            probe_rows = []
            previews.clear(screen)
            drawn = None
            put(2, "Checking camera streams and listening for motor feedback …")
            screen.refresh()
            try:
                with bench_lock():
                    rows, targets, images, reason = sample()
            except ERRORS as exc:
                rows, targets, images, reason = [], {}, [], str(exc)
            stamp = time.strftime("%H:%M:%S")
            refresh = False
            continue
        layout = (height, width, selected, confirm)
        if drawn != layout:
            previews.clear(screen)
        details = rows
        if probe_rows:
            # Retain observed fault reports, but replace the passive silence hint.
            details = probe_rows + [row for row in rows if "Passive silence" not in row]
        if selected and not confirm:
            details = []
        for i, row in enumerate(details):
            put(i + 2, row)
        y = 3 + len(details)
        views = [selected - 1] if selected else list(range(len(images)))
        span = (width - 4) // max(1, len(views))
        for col, i in enumerate(views):
            if i >= len(images):
                continue
            x = 2 + col * span
            put(y, f"{i + 1} {ROLES[i]}", x, True)
            if not images[i]:
                put(y + 1, "No frame", x)
        kind = (
            "RGB photo" if graphics() else "Color blocks · mrrobo --graphics for photos"
        )
        put(height - 5, f"Sample {stamp} · {kind}")
        if reason:
            put(height - 4, reason, bold=True)
        elif mode == "rig-real" and not saved():
            put(
                height - 4,
                "Rigd hardware uses rebot_l / rebot_r and explicit camera paths.",
            )
        put(height - 3, notice)
        if confirm:
            put(
                height - 2,
                f"Bring up {', '.join(targets)} at 1 Mbps? Y confirm · Esc cancel",
                bold=True,
            )
        else:
            put(
                height - 2,
                "P probe motors   U CAN up   M map   R refresh   1–3 zoom   0 all   Esc back",
                bold=True,
            )
        screen.refresh()
        if drawn != layout:
            previews.draw(
                [images[i] for i in views if i < len(images)],
                span,
                y + 1,
                height - y - 6,
            )
            drawn = layout
        key = keypress(screen)
        if key in ("paste", "pasted"):
            paste = key == "paste"
        elif paste:
            continue
        elif confirm:
            if key in ("esc", "n", "N", 3):
                confirm = False
            elif key in ("y", "Y"):
                confirm = False
                previews.clear(screen)
                try:
                    activate(targets)
                    notice = "Link setup requested · check refreshed status above"
                except (KeyboardInterrupt, *ERRORS) as exc:
                    notice = "Setup interrupted · " + str(exc)
                refresh = True
        elif key in ("esc", 3):
            return
        elif key in ("p", "P"):
            selected = 0
            drawn = None
            previews.clear(screen)
            put(height - 3, "Reading motor IDs 1–7 on both buses …", bold=True)
            screen.refresh()
            probe_rows = []
            try:
                probe_rows = probe_motors()
                notice = time.strftime(
                    "Motor check %H:%M:%S · replies verify communication only"
                )
            except ERRORS as exc:
                notice = f"Probe blocked · {exc}"
        elif key in ("m", "M"):
            from .mapping import edit

            previews.clear(screen)
            try:
                notice = edit(screen, keypress)
            except ERRORS as exc:
                notice = str(exc)
            selected, refresh = 0, True
        elif key in ("r", "R"):
            refresh, notice = True, ""
        elif key in ("0", "1", "2", "3"):
            selected = int(key)
        elif key in ("u", "U"):
            confirm = bool(targets)
            notice = ""
            if not targets:
                notice = (
                    "M to verify arm cables · Ctrl+S then Y to save · retry U"
                    if "USB port changed" in reason
                    else "R refresh · M review assignments"
                )
