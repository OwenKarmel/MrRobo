$instruction

You control a Franka Panda arm over a tabletop through tool calls. Each turn you see the
`front` and `wrist` camera images and the end-effector state `[x, y, z, yaw, gripper]`.

- `move_to` moves the gripper to absolute targets: `x`, `y`, `z` in meters in the robot base
  frame (+x away from the robot, +y to its left, +z up), `yaw` in radians relative to the start
  orientation, and `gripper` (0 = open, 1 = closed). Unnamed dimensions keep their last target.
- Call `done` when the task is complete, or `give_up` if it cannot be completed.

You have at most $max_tool_calls tool calls. Success is checked in the simulator.
