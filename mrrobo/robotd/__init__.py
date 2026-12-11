"""robotd: a robot server that any agent harness can drive, with or without inspect-robots.

An agent (Claude Code, Codex, Gemini CLI, Kimi CLI, or any MCP client) talks to one long-running
server that owns the robot, a simulator or real hardware, through a small low-level API:

* ``state``: every arm's commanded/measured pose, gripper and joints, plus the step budget
* ``look``: camera images (PNG)
* ``go``: smooth (minimum-jerk) motion of one or more arms to absolute poses, streamed to the robot
  at its control rate; poses outside the workspace or out of reach are refused, never approximated
* ``grip``, ``joints``, ``wait``, ``done``, and ``run`` for a batch of commands in one request

Unlike inspect-robots' one ``move_to`` per model turn, a harness can send many commands per turn:
from a script it writes, a batch, or several tool calls. The pieces:

* :mod:`mrrobo.robotd.protocol`: backend interface and types
* :mod:`mrrobo.robotd.motion`: trajectories, rotations, the control-rate clock
* :mod:`mrrobo.robotd.session`: one episode (commands, budget, outcome, log)
* :mod:`mrrobo.robotd.server`: HTTP front end; ``python -m mrrobo.robotd serve``
* :mod:`mrrobo.robotd.client` and :mod:`mrrobo.robotd.mcp`: the agent side, stdlib only, so the
  two files can be copied into an agent container on their own (``robot`` and ``robot-mcp``)
* backends: :mod:`~mrrobo.robotd.backends.fake` (CPU, for tests and harness checks),
  :mod:`~mrrobo.robotd.backends.arena` (Isaac Lab-Arena DROID tasks),
  :mod:`~mrrobo.robotd.backends.rebot` (bimanual reBot Arm B601-RS through LeRobot)
"""
