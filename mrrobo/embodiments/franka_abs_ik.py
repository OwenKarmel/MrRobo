"""``franka_abs_ik``: Arena's ``franka_ik`` with an absolute differential IK arm command.

The arm action is ``[x, y, z, qx, qy, qz, qw]``, the TCP pose in the robot root frame. Importing
this module registers the embodiment with Arena. It imports Isaac Lab, so import it only after the
simulator app has started.
"""

from __future__ import annotations

from typing import Any

from isaaclab_arena.assets.register import register_asset
from isaaclab_arena.embodiments.franka.franka import FrankaIKEmbodiment


@register_asset
class FrankaAbsIKEmbodiment(FrankaIKEmbodiment):
    registry_name = "franka_abs_ik"
    tags = ["embodiment"]

    def __init__(self, *args: Any, **kwargs: Any):
        super().__init__(*args, **kwargs)
        arm = self.action_config.arm_action
        arm.controller.use_relative_mode = False
        arm.scale = 1.0
