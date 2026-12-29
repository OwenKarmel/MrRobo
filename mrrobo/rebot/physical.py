"""One attended Inspect episode. The policy process receives no CAN sockets."""

import json
import os
import socket
import struct
import time
from dataclasses import replace
from pathlib import Path

import httpx
import numpy as np
from PIL import Image, ImageOps

from mrrobo.harbor.trace import record_turn
from mrrobo.rigd.geometry import MOTOR_LIMITS, OFFSETS, ORIGINS, BenchLayout
from mrrobo.rigd.limits import simulation_pose

from .calibration import VIEWS
from .control import OPEN, SHUT, inverse, pose
from .inspect import InspectReBot

# One request per control period. The first byte identifies active arms.
TARGET = struct.Struct("!B14d")
STATE = struct.Struct("!14d")


def motor_pose(joints):
    return [q + o for q, o in zip(joints, OFFSETS)] + [joints[6] * MOTOR_LIMITS[6][1]]


class PhysicalReBot(InspectReBot):
    def __init__(self, scene, layout, channel, root):
        self.layout, self.channel, self.root = layout, channel, root
        self.started = False
        # Inspect requires finite action metadata. The entire kinematic chain
        # bounds every possible tip position, independent of the table.
        reach = sum(np.linalg.norm(offset) for offset in ORIGINS)

        def limits(sign, jaw):
            return tuple(
                v
                for base in layout.bases
                for v in (*(coord + sign * reach for coord in base), sign * np.pi, jaw)
            )

        self.low = limits(-1, 0.0)
        self.high = limits(1, 1.0)
        super().__init__(scene, device="cpu")

    def _describe(self):
        info = super()._describe()
        return replace(
            info,
            name="mrrobo_rebot_real",
            is_simulated=False,
            environment_id="rigd:b601rs",
            capabilities=frozenset(),
            action_space=replace(
                info.action_space, low=np.array(self.low), high=np.array(self.high)
            ),
            docs=f"Physical B601-RS bases {self.layout.bases}, yaw {self.layout.yaw}. "
            "Left then right pad centre in metres, +x forward, +y left, +z up. "
            "Yaw in radians, gripper 0 open / 1 closed. Keep the unused arm unchanged. "
            "Views are overview, left and right. An operator grades the result.",
        )

    def exchange(self):
        self.channel.sendall(TARGET.pack(self.mask, *self.targets.flat))
        data = self.channel.recv(STATE.size + 1)
        self.measured = np.array(STATE.unpack(data)).reshape(2, 7)

    def _eef_state(self):
        return np.concatenate(
            [
                pose(b, simulation_pose(q), layout=self.layout)
                for b, q in enumerate(self.measured)
            ]
        )

    def _read_cameras(self):
        images = {}
        for name in VIEWS:
            with (self.root / "frames" / f"{name}.jpg").open("rb") as f:
                if time.time() - os.fstat(f.fileno()).st_mtime > 1:
                    raise TimeoutError(f"stale {name} camera")
                with Image.open(f) as image:
                    images[name] = np.asarray(
                        ImageOps.pad(image.convert("RGB"), (256, 256))
                    )
        return images

    def reset(self, scene, *, seed=None):
        if self.started or self.privileged:
            raise RuntimeError("one nonprivileged episode per operator start")
        self.started = True
        self.mask = 0
        self.targets = np.zeros((2, 7))
        self.channel.settimeout(15)
        self.exchange()
        self.channel.settimeout(1)
        # Passive stops and closed jaw readings may be outside the drive envelope.
        self.targets = np.clip(self.measured, *zip(*MOTOR_LIMITS))
        self.prior = self._eef_state()
        return self._start_trial(scene.instruction)

    def step(self, action):
        start = time.monotonic()
        x = self._begin_step(action, self.low, self.high)
        rejected = []
        for b in range(2):
            idx = slice(5 * b, 5 * b + 5)
            goal, previous = x[idx], self.prior[idx]
            jaw_changed = (goal[4] >= 0.5) != (previous[4] >= 0.5)
            move = not np.allclose(goal[:4], previous[:4], atol=1e-6)
            if not (move or jaw_changed):
                continue
            q = simulation_pose(self.targets[b])
            if move:
                try:
                    q[:6] = inverse(b, goal, q, layout=self.layout)[:6]
                except ValueError:
                    rejected.append(b)
                    continue
            # Inspect interpolates even binary gripper values. Only change the
            # jaw when the requested state changes, preserving any held load.
            if jaw_changed:
                q[6] = SHUT if goal[4] >= 0.5 else OPEN
            self.targets[b] = motor_pose(q)
            self.mask |= 1 << b
            self.prior[idx] = x[idx]
        self.exchange()
        time.sleep(max(0, start + 1 / self.spec.control_hz - time.monotonic()))
        return self._finish_step(
            action,
            success=False,
            terminated=False,
            truncated=False,
            info={"unreachable": rejected},
        )

    def close(self):
        self.channel.close()


class ConsoleTransport(httpx.HTTPTransport):
    def __init__(self, key, root):
        super().__init__(trust_env=False)
        self.key = key
        self.trace = root / "operator.json"
        self.steps = []

    def handle_request(self, request):
        request.headers["Authorization"] = "Bearer " + self.key
        response = super().handle_request(request)
        if response.is_success:
            record_turn(self.trace, self.steps, response.read())
        return response


class OperatorGrade:
    name = "rigd_operator"

    def __call__(self, record, target):
        from inspect_robots import Score

        return Score(
            None, explanation="The operator records the result in Rigd after recovery."
        )


def run(channel, scene, root, transport, log_dir="/tmp/inspect"):
    from inspect_robots import Scene, Task
    from inspect_robots import eval as evaluate

    from mrrobo.train.worker import make_agent

    params = json.loads((root / "layout.json").read_text())
    layout = BenchLayout(
        **{
            k: tuple(map(tuple, v)) if k == "bases" else tuple(v)
            for k, v in params.items()
        }
    )
    robot = PhysicalReBot(scene, layout, channel, root)
    spec = robot.spec
    task = Task(
        spec.task_name,
        [Scene(id=spec.task_name, instruction=spec.instruction)],
        scorer=OperatorGrade(),
        max_steps=spec.max_env_steps,
    )
    policy = make_agent(
        "http://policy",
        "trial",
        {"max_tool_calls": spec.max_tool_calls},
        transport=transport,
    )
    try:
        evaluate(
            task,
            policy,
            robot,
            log_dir=log_dir,
            fail_on_error=True,
            store_records=False,
        )
    finally:
        robot.close()


def serve(bench, policy_path, log_dir="/tmp/inspect"):
    from mrrobo.harbor.inspect_channel import session

    with (
        session(policy_path) as transport,
        socket.socket(socket.AF_UNIX, socket.SOCK_SEQPACKET) as channel,
    ):
        channel.connect(str(bench / "arm.sock"))
        run(channel, bench / "scene.json", bench, transport, log_dir)


if __name__ == "__main__":
    from mrrobo.harbor.inspect_channel import SOCKET

    serve(Path("/bench"), SOCKET)
