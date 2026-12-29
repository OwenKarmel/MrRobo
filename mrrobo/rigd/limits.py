"""B601-RS bench calibration and per-drive raw torque history."""

from collections import deque

from .geometry import MOTOR_LIMITS, OFFSETS

WATCHDOG = 0.100


def simulation_pose(q):
    return [p - o for p, o in zip(q, OFFSETS)] + [q[6] / MOTOR_LIMITS[6][1]]


class Load:
    def __init__(self):
        self.samples = deque()
        self.total = 0.0

    def clear(self):
        self.samples.clear()
        self.total = 0.0

    def update(self, joint, torque, now):
        value = abs(torque)
        if joint <= 3:
            instant, sustained = value >= 30.6, value >= 11
        elif joint <= 6:
            instant, sustained = value >= 11.9, value >= 5
        else:
            instant, sustained = value > 7, value > 5
        if instant:
            return "instantaneous torque"
        q = self.samples
        if q and not 0 <= now - q[-1][0] <= WATCHDOG + 1e-9:
            self.clear()
        if not sustained:
            self.clear()
            return
        cutoff = now - (3 if joint == 7 else 20)
        q.append((now, value * value))
        self.total += value * value
        while len(q) > 1 and q[1][0] <= cutoff:
            self.total -= q.popleft()[1]
        if q[0][0] <= cutoff and (joint > 3 or self.total >= 13**2 * len(q)):
            return "sustained torque"
