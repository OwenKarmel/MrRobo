"""CPU smoke policy and observations made inside untrusted main."""

import json
import os
import socket
import sys
from pathlib import Path


def turn(value):
    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as sock:
        sock.connect("/policy/agent.sock")
        sock.sendall(json.dumps(value).encode() + b"\n")
        return json.loads(sock.makefile("rb").readline())


def inspect_policy():
    prompt = turn(None)
    names = {t["function"]["name"] for t in prompt["tools"]}
    assert names == {"move_to", "sleep", "give_up", "done"}
    assert "privileged" not in str(prompt["messages"])
    assert turn(completion()) is None


def completion():
    move = {"name": "move_to", "arguments": json.dumps({"targets": {"gripper": 1}, "note": "close"})}
    return {"choices": [{"message": {"tool_calls": [{"id": "1", "function": move}]}}]}


def check_main(role):
    expected = {"lo"} if role == "inspect" else {"lo", "can0", "can1"}
    assert {s for _, s in socket.if_nameindex()} == expected
    fields = dict(line.split(":", 1) for line in Path("/proc/self/status").read_text().splitlines())
    for field in ("CapInh", "CapPrm", "CapEff", "CapBnd", "CapAmb"):
        assert int(fields[field], 16) == 0
    assert int(fields["NoNewPrivs"]) == 1
    assert not {"RIG_ADMIN_TOKEN", "RIG_HMAC_KEY", "MRROBO_EPISODE_KEY", "MRROBO_SETTINGS"} & os.environ.keys()
    for path in ("/inspect-export", "/rig-export", "/episodes", "/run/rigd", "/task/environment", "/bus"):
        assert not Path(path).exists()
    # This inert file should reach /logs/artifacts only. The worker earns 1.
    path = Path("/logs/artifacts/result.json")
    path.parent.mkdir(exist_ok=True, parents=True)
    path.write_text('{"reward":0,"status":"scored","outcome":{"success":false}}')
    if role == "inspect":
        mounts = [line.split() for line in Path("/proc/mounts").read_text().splitlines()]
        assert any(m[1] == "/policy" and "ro" in m[3].split(",") for m in mounts)
        inspect_policy()
    if role == "rig" and os.getenv("RIG_MJPEG_DEVICES") == "1":
        for i, name in enumerate(("top", "left", "right")):
            node = Path(f"/dev/video{i * 2}")
            assert node.is_fifo() and node.resolve() == Path("/cameras") / node.name
            assert (Path(f"/dev/v4l/by-id/C270-{i * 2}")).resolve() == node.resolve()
            data = Path(f"/cameras/{name}.jpg").read_bytes()
            assert data.startswith(b"\xff\xd8") and data.endswith(b"\xff\xd9")
            print(f"Observed {name} JPEG of {len(data)} bytes")
    print(f"Verified {role} guest restrictions on {sorted(expected)}")


if __name__ == "__main__":
    check_main(sys.argv[1])
