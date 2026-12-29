"""Offline B601-RS compatibility checks. Never open a CAN interface."""

from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from mrrobo.harbor.agentic_tasks import generate
from mrrobo.harbor.recipes import verify_sources
from mrrobo.rigd.geometry import BenchLayout
from mrrobo.rigd.protocol import (
    AUTO_STATUS,
    ENABLE,
    MODE,
    READ,
    STOP,
    WRITE,
    Control,
    Feedback,
    Frame,
    request,
)
from mrrobo.rigd.safety import Guard


def test_sdk_runtime_recipe(tmp_path):
    task = tmp_path / "arm"
    generate(task, "rig-real")
    assert verify_sources(task) == "rig-real"
    recipe = (task / "environment/Dockerfile").read_text()
    assert "8e185f1225c3e7f2f95a74673aec2a4875088ad0" in recipe
    assert "git -C /tmp/seeed archive HEAD" in recipe
    assert "PYTHONPATH=/opt/rebot_control:/opt/rebot" in recipe
    assert "/opt/seeed/bin/python" in recipe


def physical_guard():
    guard = Guard(lambda *a, **kw: None, BenchLayout(), real=True)
    for motor in guard.motors.values():
        motor.last_feedback = motor.mit_confirmed = 1.0
    return guard


@pytest.mark.parametrize("bus", [0, 1])
def test_motorbridge_setup_and_stop(bus):
    guard = physical_guard()
    for joint in range(1, 8):
        for register in (MODE, 0x7019):
            read = request(READ, joint, data=register.to_bytes(8, "little"))
            assert guard.filter(bus, read, 1) == read
        for mode in (0, 1, 2):
            frame = request(
                WRITE,
                joint,
                data=MODE.to_bytes(4, "little") + mode.to_bytes(4, "little"),
            )
            assert guard.filter(bus, frame, 1) == (frame if mode == 0 else None)
        # MotorBridge 0.6.1 RobStride set_active_report, on and off.
        for flag in (0, 1):
            frame = request(AUTO_STATUS, joint, data=bytes([1, 2, 3, 4, 5, 6, flag, 0]))
            assert guard.filter(bus, frame, 1) is None
        assert guard.filter(bus, request(6, joint), 1) is None  # set zero
        clear = request(STOP, joint, data=bytes([1]) + bytes(7))
        assert guard.filter(bus, clear, 1) is None
        enable = request(ENABLE, joint)
        assert guard.filter(bus, enable, 1) == enable
        guard.observe((bus, joint), Feedback(0, mode=2), 1.005)
        cmd = Control(0.02 if joint in (2, 3) else 0, kp=10, kd=1).encode(joint)
        assert guard.filter(bus, cmd, 1.01) == cmd
    stop = request(STOP, 1)
    gripper = guard.motors[bus, 7]
    gripper.state.position = 0.1
    assert guard.filter(bus, stop, 1.02) != stop
    assert guard.motors[bus, 1].enabled
    gripper.state.position = 0
    assert guard.filter(bus, stop, 1.03) == stop
    assert not guard.motors[bus, 1].enabled


@pytest.mark.parametrize("joint", [2, 3])
def test_stock_zero_target_allowed(joint):
    guard = physical_guard()
    enable = request(ENABLE, joint)
    guard.motors[0, joint].mit_confirmed = 0
    assert guard.filter(0, enable, 1) == enable
    guard.observe((0, joint), Feedback(0, mode=2), 1.005)
    target = Control(0, kp=10).encode(joint)
    assert guard.filter(0, target, 1.01) == target
    assert guard.phase == "running"


def test_seeed_controller_with_fake_transport(monkeypatch):
    """Run with the pinned SDK root on PYTHONPATH. Replace its CAN constructor."""
    sdk = pytest.importorskip("reBotArm_control_py.actuator.rebotarm")
    controller = Mock()
    monkeypatch.setattr(sdk, "Controller", Mock(return_value=controller))
    motors = {}

    def register(joint, host, model):
        assert host == 0xFD
        assert model == ("rs-06" if joint <= 3 else "rs-00")
        motor = motors[joint] = Mock()
        motor.get_state_snapshot.return_value = None
        return motor

    controller.add_robstride_motor.side_effect = register
    robot = sdk.RebotArm("rebotarm_rs.yaml")
    robot.connect()
    try:
        assert len(motors) == 7
        for motor in motors.values():
            motor.robstride_set_active_report.assert_called_once_with(True)
        with pytest.raises(RuntimeError):
            robot.arm.enable(strict=True)
        for motor in motors.values():
            motor.enable.assert_not_called()
            motor.get_state_snapshot.return_value = SimpleNamespace(
                feedback_age_s=0,
                feedback_sequence=1,
                state=SimpleNamespace(t_mos=25, arbitration_id=0),
            )
        assert robot.arm.mode_mit() and robot.gripper.mode_mit()
        robot.arm.enable(strict=True)
        robot.gripper.enable(strict=True)
        robot.arm.send_mit([0, 0.02, 0.02, 0, 0, 0])
        robot.gripper.send_mit([0])
        guard = physical_guard()
        for joint, motor in motors.items():
            motor.ensure_mode.assert_called_once_with(sdk.Mode.MIT, 1000)
            motor.enable.assert_called_once()
            guard.filter(0, request(ENABLE, joint), 1)
            frame = Control(*motor.send_mit.call_args.args).encode(joint)
            assert guard.filter(0, frame, 1.01) == frame
    finally:
        robot.disconnect()
    controller.disable_all.assert_called()
    controller.close.assert_called_once()


def test_rebot_control_shutdown_with_fake_transport(monkeypatch):
    controller = pytest.importorskip("rebot.controller")
    bus = Mock()
    monkeypatch.setattr(controller, "Controller", Mock(return_value=bus))
    monkeypatch.setattr(
        controller, "time", Mock(perf_counter=lambda: 1.0, monotonic=lambda: 1.0)
    )
    motors = [Mock() for _ in range(7)]
    bus.add_robstride_motor.side_effect = motors
    for motor in motors:
        motor.robstride_get_param_f32.return_value = 0.0
    arm = controller.ReBotRSMITController()
    arm.connect()
    bus.enable_all.assert_called_once()
    for motor in motors:
        motor.ensure_mode.assert_called_once_with(controller.Mode.MIT, 1000)
        motor.robstride_get_param_f32.assert_called_once_with(0x7019, timeout_ms=500)
    arm._safe_return_to_zero()
    for joint in (2, 3):
        guard = physical_guard()
        guard.filter(0, request(ENABLE, joint), 1)
        frame = Control(*motors[joint - 1].send_mit.call_args.args).encode(joint)
        assert guard.filter(0, frame, 1.01) == frame
        assert guard.phase == "running"
    arm._disable_and_close()
    bus.disable_all.assert_called()


@pytest.mark.parametrize(
    ("joint", "model", "velocity", "torque"),
    [(1, "rs-06", 50 / 20, 36 / 60), (7, "rs-00", 33 / 50, 14 / 17)],
)
def test_robstride_sample_scaling(joint, model, velocity, torque):
    sdk = pytest.importorskip("robstride_dynamics.bus")
    bus = sdk.RobstrideBus("mock", {"joint": sdk.Motor(joint, model)})
    bus.channel_handler = Mock()
    try:
        bus.write_operation_frame(
            "joint", position=0.03, kp=10, kd=1, velocity=1, torque=1
        )
        msg = bus.channel_handler.send.call_args.args[0]
        decoded = Control.decode(Frame(msg.arbitration_id, bytes(msg.data)))
        assert decoded.position == pytest.approx(0.03, abs=0.001)
        assert decoded.velocity == pytest.approx(velocity, abs=0.002)
        assert decoded.torque == pytest.approx(torque, abs=0.002)
    finally:
        bus.disconnect(disable_torque=False)
