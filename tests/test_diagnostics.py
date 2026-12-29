from contextlib import nullcontext
from unittest.mock import Mock

import pytest

from mrrobo.harbor import diagnostics as d
from mrrobo.rigd.protocol import Feedback


@pytest.fixture(autouse=True)
def isolated_settings(tmp_path, monkeypatch):
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path))


def link(up=False, rate=d.RATE):
    return {
        "ifindex": 21,
        "parentdev": "usb.2",
        "flags": ["UP"] if up else [],
        "linkinfo": {
            "info_kind": "can",
            "info_data": {
                "state": "ERROR-ACTIVE" if up else "STOPPED",
                "bittiming": {"bitrate": rate},
            },
        },
    }


def test_link_states(monkeypatch):
    read = Mock(side_effect=[link(), link(True, 500000), link(True)])
    monkeypatch.setattr(d, "link_info", read)
    listen = Mock(return_value="quiet")
    monkeypatch.setattr(d, "observe", listen)
    assert d.check_link("can0")[1] == (21, "usb.2")
    assert "CHECK" in d.check_link("can0")[0]
    assert "quiet" in d.check_link("can0")[0]
    listen.assert_called_once_with("can0")


def test_feedback_ignores_local_frames(monkeypatch):
    sock = Mock()
    sock.recvmsg.side_effect = [
        (Feedback(0).encode(4, 253).pack(), [], d.socket.MSG_DONTROUTE, None),
        (Feedback(0, faults=1).encode(2, 253).pack(), [], 0, None),
        TimeoutError(),
    ]
    monkeypatch.setattr(d.socket, "socket", lambda *args: nullcontext(sock))
    assert d.observe("can1") == "Motor IDs 2 · faults [2]"
    sock.send.assert_not_called()


def test_bring_up_pins_adapter_and_skips_active(monkeypatch):
    monkeypatch.setattr(d, "devices", lambda: (["can1", "can0"], []))
    monkeypatch.setattr(d, "link_info", Mock(side_effect=[link(), link(True), link()]))
    monkeypatch.setattr(d.os, "geteuid", lambda: 1000)
    run = Mock()
    monkeypatch.setattr(d.subprocess, "run", run)
    d.bring_up({"can0": (21, "usb.2")})
    assert run.call_args.args[0] == [
        "/usr/bin/sudo",
        "-n",
        d.IP,
        "link",
        "set",
        "dev",
        "can0",
        "up",
        "type",
        "can",
        "bitrate",
        "1000000",
    ]
    for target in (
        {"can0": (21, "usb.2")},
        {"can1": (22, "usb.2")},
        {"other": (21, "usb.2")},
    ):
        with pytest.raises(ValueError, match="changed"):
            d.bring_up(target)
    run.assert_called_once()


def test_confirm_and_refresh(monkeypatch):
    screen = Mock()
    screen.getmaxyx.return_value = (24, 80)
    targets = {"can0": (21, "usb.2")}
    sample = Mock(return_value=([], targets, [], ""))
    monkeypatch.setattr(d, "sample", sample)
    monkeypatch.setattr(d, "bench_lock", nullcontext)
    activate = Mock()
    monkeypatch.setattr(d, "activate", activate)
    keys = iter(["u", "esc", "paste", "u", "y", "pasted", "u", "Y", "esc"])
    d.show(screen, lambda _: next(keys), "inspect-real")
    activate.assert_called_once_with(targets)
    assert sample.call_count == 2


def test_camera_failure_does_not_hide_other_views(monkeypatch):
    monkeypatch.setattr(
        d, "devices", lambda: (["can1", "can0"], ["/dev/a", "/dev/b", "/dev/c"])
    )
    monkeypatch.setattr(d, "check_link", lambda _: ("DOWN", (21, "usb.2")))

    def capture(path):
        if path == "/dev/b":
            raise PermissionError("no access")
        return ("sample", d.Image.new("L", (160, 90)))

    monkeypatch.setattr(d, "camera", capture)
    rows, targets, pictures, reason = d.sample()
    assert not reason
    assert len(targets) == 2
    assert "no access" in rows[3]
    assert pictures[1] is None and all(pictures[::2])
    assert pictures[0].size == (160, 90)


def test_kitty_inline_rgb_roundtrip():
    import base64
    import zlib

    from mrrobo.harbor.terminal_images import ST, bitmap

    image = d.Image.effect_noise((120, 90), 50).convert("RGB")
    parts = list(bitmap(image, 123, 30, 8))
    assert len(parts) > 1
    assert "s=120,v=90,i=123,c=30,r=8" in parts[0]
    assert all("q=2,m=1;" in chunk for chunk in parts[:-1])
    assert "q=2,m=0;" in parts[-1]
    payload = [chunk.split(";", 1)[1].removesuffix(ST) for chunk in parts]
    assert max(map(len, payload)) <= 4096
    assert zlib.decompress(base64.b64decode("".join(payload))) == image.tobytes()


def test_terminal_color_blocks():
    from mrrobo.harbor.terminal_images import blocks

    image = d.Image.new("RGB", (1, 2), "red")
    image.putpixel((0, 1), (0, 0, 255))
    assert list(blocks(image, 1, 1)) == ["\033[38;2;255;0;0;48;2;0;0;255m▀\033[0m"]


def test_usb_move_shows_recovery_instead_of_enabling(monkeypatch):
    from mrrobo.harbor import bench_devices

    monkeypatch.setattr(bench_devices, "saved", lambda: {"ports": {"can1": "old"}})
    monkeypatch.setattr(bench_devices, "port", lambda name: "new")
    monkeypatch.setattr(d, "devices", lambda: (["can0", "can1"], []))
    monkeypatch.setattr(d, "check_link", lambda _: ("DOWN", (21, "usb.2")))
    monkeypatch.setattr(d, "bench_lock", nullcontext)
    activate = Mock()
    monkeypatch.setattr(d, "activate", activate)
    screen = Mock()
    screen.getmaxyx.return_value = (24, 80)
    keys = iter(["u", "y", "esc"])
    d.show(screen, lambda _: next(keys), "inspect-real")
    activate.assert_not_called()
    lines = [c.args[2] for c in screen.addnstr.call_args_list]
    assert "can1 USB port changed · old → new" in lines
    assert any("Ctrl+S" in line for line in lines)


def test_probe_filters_unrelated_replies_and_checks_every_id():
    from mrrobo.rigd.protocol import MODE, READ, Frame, emulate, request

    sock = Mock()
    packets = []

    def send(raw):
        frame = Frame.unpack(raw)
        assert frame == request(READ, frame.dest, 0xFC, MODE.to_bytes(8, "little"))
        reply = emulate(0, frame, Feedback(0), 0xFC)
        packets.extend(
            [
                (reply.pack(), [], d.socket.MSG_DONTROUTE, None),
                (raw, [], 0, None),
                (b"short", [], 0, None),
                (request(READ, 0xFD, frame.dest, reply.data).pack(), [], 0, None),
                (request(READ, 0xFC, frame.dest + 1, reply.data).pack(), [], 0, None),
                (
                    request(READ, 0xFC, frame.dest | 0x100, reply.data).pack(),
                    [],
                    0,
                    None,
                ),
                (request(READ, 0xFC, frame.dest, bytes(8)).pack(), [], 0, None),
            ]
        )
        if frame.dest not in (3, 6):
            packets.append((reply.pack(), [], 0, None))

    def receive(size):
        if not packets:
            raise TimeoutError
        return packets.pop(0)

    sock.sendall.side_effect = send
    sock.recvmsg.side_effect = receive
    assert d.motor_replies(sock, 0) == {1, 2, 4, 5, 7}
    assert [Frame.unpack(c.args[0]).dest for c in sock.sendall.call_args_list] == list(
        range(1, 8)
    )


def test_motor_check_skips_down_and_blocks_changed_mapping(monkeypatch):
    monkeypatch.setattr(d, "bench_lock", nullcontext)
    monkeypatch.setattr(d, "devices", lambda: (["can1", "can0"], []))
    monkeypatch.setattr(d, "link_info", Mock(side_effect=[link(), link(True)]))
    sock = Mock()
    monkeypatch.setattr(d.socket, "socket", lambda *args: nullcontext(sock))
    read = Mock(return_value={1, 2, 4, 5, 7})
    monkeypatch.setattr(d, "motor_replies", read)
    left, right = d.probe_motors()
    assert "can1" in left and "Skipped · DOWN" in left
    assert "can0" in right and "5/7 replied · missing IDs 3, 6" in right
    read.assert_called_once_with(sock, 1)
    monkeypatch.setattr(
        d, "check_ports", Mock(side_effect=ValueError("USB port changed"))
    )
    with pytest.raises(ValueError, match="USB port changed"):
        d.probe_motors()
    read.assert_called_once()


def test_probe_enforces_wire_gate(monkeypatch):
    sock = Mock()
    monkeypatch.setattr(d, "allowed", lambda *args, **kw: False)
    with pytest.raises(ValueError, match="Wire gate"):
        d.motor_replies(sock, 0)
    sock.sendall.assert_not_called()


def test_probe_key_replaces_silence_and_retains_faults(monkeypatch):
    screen = Mock()
    screen.getmaxyx.return_value = (24, 80)
    monkeypatch.setattr(d, "bench_lock", nullcontext)
    monkeypatch.setattr(
        d, "sample", lambda: (["Passive silence", "faults [3]"], {}, [], "")
    )
    probe = Mock(return_value=["Left can0 7/7 replied", "Right can1 7/7 replied"])
    monkeypatch.setattr(d, "probe_motors", probe)
    presses = iter(["P", "esc"])

    def keypress(screen):
        key = next(presses)
        if key == "P":
            screen.reset_mock()
        return key

    d.show(screen, keypress, "inspect-real")
    probe.assert_called_once()
    lines = [c.args[2] for c in screen.addnstr.call_args_list]
    assert "Passive silence" not in lines
    assert "faults [3]" in lines
    assert all(row in lines for row in probe.return_value)
