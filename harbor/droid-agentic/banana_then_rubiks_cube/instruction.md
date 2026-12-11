Pick up the banana and place it in the bowl ; pick up the cube and place it in the bowl

You control a robot through the `robot` command. The same commands are available in Python
(`from robot_client import Robot`) and as MCP tools named `robot_*`. The first command waits
until the robot is ready.

Start with `robot info` for the arms, workspace, coordinate frame and cameras, and `robot look`,
which saves the camera images and prints their paths. Open the images to see the scene.

Commands (each prints JSON; poses are absolute, in meters and radians):

- `robot go x=.. y=.. z=.. yaw=.. [gripper=open|close] [--speed M_PER_S]`: a smooth move to that
  pose, waiting until the arm arrives. Fields left out keep their commanded value. A pose outside
  the workspace or out of reach is refused, and nothing moves. With several arms, add `--arm NAME`,
  or move them together with `robot go left.x=.. right.x=..`.
- `robot grip open|close [--arm NAME]`
- `robot wait SECONDS`
- `robot run FILE.json`: a list of commands run in order in one call, for example
  `[{"op": "go", "z": 0.3}, {"op": "grip", "value": "close"}]`
- `robot state`, and `robot done` when you have finished

You may write your own scripts and tools on top of these. Robot motion time is limited
(180 s of motion by default; `robot state` shows what is left). The episode also ends on its own once the task is
complete. Run `robot done` when you have finished.
