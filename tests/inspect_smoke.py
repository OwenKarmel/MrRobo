"""CPU test double for the Isaac backend. Closing the gripper is the entire task."""

from types import SimpleNamespace

import numpy as np

from mrrobo.embodiments.confinement import Trial
from mrrobo.embodiments.embodiment import ArenaEmbodiment


class SmokeEmbodiment(ArenaEmbodiment):
    """Exercise the real Inspect policy, embodiment step, worker and scorers without Isaac."""

    def reset(self, scene, *, seed=None):
        self._trial = Trial()
        self.applied = []
        self.position = np.array([0.5, 0.0, 0.3, 0.0, 0.0])
        self._tracker = SimpleNamespace(update=lambda world: {})
        self._progress = SimpleNamespace(update=lambda world, tracker: {})
        return self._start_trial(scene.instruction)

    def _read_cameras(self):
        return {c.name: np.zeros((c.px, c.px, 3), dtype=np.uint8) for c in self.spec.cameras}

    def _eef_state(self):
        return self.position.copy()

    def _world_state(self):
        return None

    def _ensure_env(self):
        return SimpleNamespace(step=self._simulate)

    def _native_action(self, target):
        return target

    def _simulate(self, target):
        self.applied.append(target)
        self.position = target
        return None, None, np.array([target[4] >= 0.5]), np.array([False]), {}

    def _success(self, terminated):
        return bool(terminated[0])


if __name__ == "__main__":
    # The Harbor smoke worker substitutes this one simulator class. No GPU.
    from unittest.mock import patch

    from mrrobo.harbor.inspect_channel import serve

    with patch("mrrobo.embodiments.embodiment.ArenaEmbodiment", SmokeEmbodiment):
        serve()
