"""``python -m mrrobo.robotd`` (also ``mrrobo robotd``): serve a robot, or act as its operator.

    # simulated DROID task (Arena runtime, GPU):
    python -m mrrobo.robotd serve --backend arena --task-dir /task --seed 0 --port 7311
    # CPU stand-in, for checking a harness:
    python -m mrrobo.robotd serve --backend fake --fake-arms bimanual
    # the bimanual reBot rig:
    MRROBO_ROBOTD_ADMIN_TOKEN=... python -m mrrobo.robotd serve --backend rebot \
        --config configs/rebot_b601_rs_bimanual.yaml --task fold_towel --instruction "Fold the towel"
    # operator, on hardware: reset for the next episode, judge the last one
    python -m mrrobo.robotd reset --url http://rig:7311 --seed 1
    python -m mrrobo.robotd judge --url http://rig:7311 --success yes --notes "towel folded"
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import signal
import sys
import threading
import urllib.error
import urllib.request
from pathlib import Path

TOKEN_ENV = "MRROBO_ROBOTD_ADMIN_TOKEN"


def serve(args: argparse.Namespace) -> int:
    from mrrobo.robotd.backends import make_backend
    from mrrobo.robotd.owner import OwnerThread
    from mrrobo.robotd.server import RobotServer
    from mrrobo.robotd.session import Session

    # This (main) thread owns the robot: Isaac Sim must start and step here. HTTP runs on threads.
    owner = OwnerThread()

    if args.backend == "arena":
        if not args.task_dir:
            raise SystemExit("--backend arena needs --task-dir")
        backend = make_backend("arena", task_dir=args.task_dir, device=args.device, view=args.view)
        task = backend.spec.task_name
    elif args.backend == "rebot":
        if not args.config:
            raise SystemExit("--backend rebot needs --config")
        backend = make_backend("rebot", config=args.config)
        task = args.task or "rebot"
    else:
        backend = make_backend("fake", arms=args.fake_arms, orientation=args.fake_orientation,
                               control_hz=args.fake_hz)
        task = args.task or "fake-touch"

    session = Session(backend, seed=args.seed, max_steps=args.max_steps, task=task, instruction=args.instruction or "",
                      log_path=args.log, default_speed=args.default_speed, owner=owner)
    server = RobotServer(session, args.host, args.port, os.environ.get(TOKEN_ENV))
    logging.getLogger("mrrobo.robotd").info("robotd (%s) on %s:%d", args.backend, args.host, args.port)
    server.start_episode()  # queued: the first thing the owner runs
    http = threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.2}, name="robotd-http", daemon=True)
    http.start()
    if args.ready_file:
        def write_ready() -> None:
            session.ready.wait()
            if session.start_error is None:
                Path(args.ready_file).write_text(json.dumps({"instruction": session.instruction}))

        threading.Thread(target=write_ready, daemon=True).start()

    stopping = threading.Event()
    signal.signal(signal.SIGTERM, lambda *_: stopping.set())  # finish the call in progress, then stop
    try:
        owner.serve(stopping)
    except KeyboardInterrupt:
        pass
    finally:
        owner.close()
        server.shutdown()
        server.server_close()
        session.end(session.end_reason or "server_stopped")
        try:
            backend.close()
        finally:
            if args.backend == "arena":  # Isaac Sim can hang in interpreter shutdown
                logging.shutdown()
                os._exit(0)
    return 0


def _admin(url: str, path: str, body: dict) -> int:
    token = os.environ.get(TOKEN_ENV)
    if not token:
        raise SystemExit(f"set {TOKEN_ENV} to the token the server was started with")
    req = urllib.request.Request(url.rstrip("/") + path, data=json.dumps(body).encode(), method="POST",
                                 headers={"Content-Type": "application/json", "Authorization": f"Bearer {token}"})
    try:
        with urllib.request.urlopen(req, timeout=600) as resp:
            out = json.loads(resp.read())
    except urllib.error.HTTPError as exc:
        out = json.loads(exc.read() or b"{}")
    print(json.dumps(out, indent=1))
    return 0 if out.get("ok") else 1


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="mrrobo robotd")
    sub = parser.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("serve", help="serve one robot over HTTP")
    p.add_argument("--backend", choices=("fake", "arena", "rebot"), required=True)
    p.add_argument("--task-dir", help="arena: the task directory (holds environment/scene.json)")
    p.add_argument("--config", help="rebot: the rig's YAML config")
    p.add_argument("--task", help="task name for the log (arena: the scene's)")
    p.add_argument("--instruction", help="override the task instruction shown by 'robot info'")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--max-steps", type=int, default=None, help="control steps the episode may use (None: no limit)")
    p.add_argument("--default-speed", type=float, default=0.15, help="peak TCP speed (m/s) when 'go' names none")
    p.add_argument("--host", default="0.0.0.0")
    p.add_argument("--port", type=int, default=7311)
    p.add_argument("--log", default=None, help="JSONL episode log")
    p.add_argument("--ready-file", default=None, help="written once the robot is ready")
    p.add_argument("--view", default=None, help="arena: scene camera mode (nominal, random, held_out)")
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--fake-arms", choices=("single", "bimanual"), default="single")
    p.add_argument("--fake-orientation", choices=("yaw", "rpy"), default="yaw")
    p.add_argument("--fake-hz", type=float, default=15.0)
    p = sub.add_parser("reset", help="operator: start a new episode")
    p.add_argument("--url", required=True)
    p.add_argument("--seed", type=int, required=True)
    p = sub.add_parser("judge", help="operator: record whether the last episode succeeded")
    p.add_argument("--url", required=True)
    p.add_argument("--success", choices=("yes", "no"), required=True)
    p.add_argument("--notes", default="")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")
    if args.cmd == "serve":
        return serve(args)
    if args.cmd == "reset":
        return _admin(args.url, "/admin/reset", {"seed": args.seed})
    return _admin(args.url, "/admin/judge", {"success": args.success == "yes", "notes": args.notes})


if __name__ == "__main__":
    sys.exit(main())
