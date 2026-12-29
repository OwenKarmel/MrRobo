"""``mrrobo`` command line.

    mrrobo gen-tasks [--image mrrobo-worker:<tag>] [--verify]
    mrrobo droid-rollout build/droid-tasks/banana_in_bowl --video
    mrrobo train configs/main.yaml
    mrrobo eval  configs/main.yaml --adapter runs/main/adapters/step040 --out results/main.jsonl
    mrrobo eval  --compare results/base.jsonl results/main.jsonl
    mrrobo proxy configs/main.yaml --adapter runs/main/adapters/step040   (serve a frozen checkpoint)
    mrrobo worker --proxy http://127.0.0.1:8400 --worker-id g0w0
    mrrobo rigd serve --backend fake --seed 0   (robot server for agent harnesses)
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def cmd_gen_tasks(args: argparse.Namespace) -> None:
    if args.spec is None:
        from mrrobo.embodiments.embodiment import arena_root
        from mrrobo.tasks.droid import generate_native, verify_catalog

        root = Path(args.arena_root) if args.arena_root else arena_root()
        out = Path(args.out or "build/droid-tasks")
        dirs = generate_native(root, out, args.image)
        print(f"wrote {len(dirs)} native DROID tasks to {out}")
        if args.verify:
            import os
            import sys
            from mrrobo.tasks.inspect_task import parse_seeds

            os.environ.update(CUDA_DEVICE_ORDER="PCI_BUS_ID", CUDA_VISIBLE_DEVICES=str(args.gpu))
            seeds = tuple(parse_seeds(args.seeds))
            if not seeds or len(seeds) != len(set(seeds)):
                raise ValueError("Verification requires a nonempty list of distinct seeds")
            results = verify_catalog(dirs, out / "_verification", seeds, args.host, args.port,
                                     root=root, python=args.arena_python or sys.executable)
            if any(not row["success"] for row in results):
                raise SystemExit("Native DROID verification failed. See the verification results above.")
        return

    from mrrobo.tasks.generate import generate

    out = Path(args.out or "build/tasks")
    dirs = generate(args.spec, out, args.image)
    print(f"wrote {len(dirs)} tasks to {out}")
    if args.verify:
        from mrrobo.tasks.verify import verify_all

        def report(results: list[dict]) -> None:
            rejected = [r["task"] for r in results if not r["accepted"]]
            print(f"accepted {len(results) - len(rejected)}/{len(results)}; rejected: {rejected}", flush=True)

        verify_all(out, report)


def cmd_droid_rollout(args: argparse.Namespace) -> None:
    import os
    import sys

    from mrrobo.tasks.droid import rollout

    os.environ.update(CUDA_DEVICE_ORDER="PCI_BUS_ID", CUDA_VISIBLE_DEVICES=str(args.gpu))
    out = Path(args.out)
    result = out / "result.json"
    result.unlink(missing_ok=True)
    row = rollout(Path(args.task), out, args.seed, args.host, args.port,
                  root=Path(args.arena_root) if args.arena_root else None,
                  python=args.arena_python or sys.executable, video=args.video)
    result.write_text(json.dumps(row, indent=2) + "\n")
    print(f"{row['task']} seed={args.seed} {'PASS' if row['success'] else 'FAIL'}")


def cmd_train(args: argparse.Namespace) -> None:
    from mrrobo.config import load_config
    from mrrobo.train.loop import run

    cfg = load_config(args.config)
    run(cfg)


def cmd_eval(args: argparse.Namespace) -> None:
    if args.compare:
        from mrrobo.eval.paired import compare_files

        print(json.dumps(compare_files(Path(args.compare[0]), Path(args.compare[1])), indent=2))
        return
    from mrrobo.config import load_config
    from mrrobo.eval.paired import run_checkpoint

    cfg = load_config(args.config)
    adapter = None if args.adapter in (None, "base") else args.adapter
    run_checkpoint(cfg, adapter, Path(args.out), all_tasks=args.all_tasks)


def cmd_proxy(args: argparse.Namespace) -> None:
    import asyncio

    from mrrobo.config import load_config
    from mrrobo.train.loop import RLRun

    cfg = load_config(args.config)

    async def serve() -> None:
        run = RLRun(cfg)
        run._build()
        if args.adapter:
            await run.proxy.sampler.load_adapter(Path(args.adapter).name, args.adapter)
        await run._serve()

    asyncio.run(serve())


def cmd_worker(args: argparse.Namespace) -> None:
    from mrrobo.train.worker import main as worker_main

    worker_main(["--proxy", args.proxy, "--worker-id", args.worker_id])


def main(argv: list[str] | None = None) -> None:
    import os
    import sys

    argv = sys.argv[1:] if argv is None else argv
    if argv and argv[0] == "--graphics":
        import shutil

        local = Path.home() / ".local/opt/mrrobo-kitty/usr/bin/kitty"
        kitty = shutil.which("kitty") or (str(local) if local.is_file() else None)
        if not kitty:
            raise SystemExit("Install Kitty to open a graphics terminal.")
        os.execv(kitty, [kitty, "--config", "NONE", "--title", "MrRobo",
                         "--override", "initial_window_width=120c",
                         "--override", "initial_window_height=40c",
                         "--override", "remember_window_size=no",
                         sys.executable, "-m", "mrrobo.cli", *argv[1:]])
    if not argv:
        root = Path(__file__).resolve().parents[1]
        from mrrobo.harbor.physical_tasks import initialize

        default = os.environ.get("MRROBO_TASK") or initialize(root / "build/rig/physical")
        argv = ["ui", str(default or root / "harbor/droid/banana_on_plate")]
    parser = argparse.ArgumentParser(prog="mrrobo")
    parser.add_argument("--graphics", action="store_true", help="open MrRobo in Kitty with inline camera photos")
    sub = parser.add_subparsers(dest="command", required=True)

    def droid_flags(p: argparse.ArgumentParser) -> None:
        p.add_argument("--arena-root")
        p.add_argument("--arena-python")
        p.add_argument("--host", default="127.0.0.1")
        p.add_argument("--port", type=int, default=8000)
        p.add_argument("--gpu", type=int, default=0, help="simulator GPU")

    p = sub.add_parser("gen-tasks", help="generate native RoboLab DROID tasks or an explicit legacy YAML spec")
    p.add_argument("spec", nargs="?")
    p.add_argument("--out")
    p.add_argument("--image", default="mrrobo-worker:latest")
    p.add_argument("--verify", action="store_true", help="verify on 10 seeds per task (GPU)")
    p.add_argument("--seeds", default="0-9", help="native verification seeds, such as 0-9 or 42")
    droid_flags(p)
    p.set_defaults(fn=cmd_gen_tasks)

    p = sub.add_parser("droid-rollout", help="run a native RoboLab DROID task with OpenPI")
    p.add_argument("task")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--out", default="runs/droid-rollout")
    p.add_argument("--video", action="store_true")
    droid_flags(p)
    p.set_defaults(fn=cmd_droid_rollout)

    p = sub.add_parser("train", help="run the RL loop for a config")
    p.add_argument("config")
    p.set_defaults(fn=cmd_train)

    p = sub.add_parser("eval", help="paired final eval, or compare two result files")
    p.add_argument("config", nargs="?")
    p.add_argument("--adapter", default=None)
    p.add_argument("--out", default="results/eval.jsonl")
    p.add_argument("--compare", nargs=2, metavar=("BASE", "NEW"))
    p.add_argument("--all-tasks", action="store_true", help="evaluate all 36 Phase 1 tasks")
    p.set_defaults(fn=cmd_eval)

    p = sub.add_parser("proxy", help="serve the policy proxy for a frozen checkpoint")
    p.add_argument("config")
    p.add_argument("--adapter", default=None)
    p.set_defaults(fn=cmd_proxy)

    p = sub.add_parser("droid", help="DROID warm start and GRPO stages: demos, sft, rates, plan, grpo",
                       add_help=False)
    p.add_argument("rest", nargs=argparse.REMAINDER)
    p.set_defaults(fn=lambda a: __import__("mrrobo.train.droid_pipeline", fromlist=["main"]).main(a.rest))

    p = sub.add_parser("ui", help="review and supervise a guarded Harbor hardware trial")
    p.add_argument("task")
    p.add_argument("rest", nargs=argparse.REMAINDER)
    p.set_defaults(fn=lambda a: __import__("mrrobo.harbor.console", fromlist=["main"]).main([a.task, *a.rest]))

    p = sub.add_parser("rigd", help="robot server for agent harnesses (serve, reset, park, judge, estop)", add_help=False)
    p.add_argument("rest", nargs=argparse.REMAINDER)
    p.set_defaults(fn=lambda a: __import__("mrrobo.rigd.__main__", fromlist=["main"]).main(a.rest))

    p = sub.add_parser("worker", help="run one simulator worker (inside the Arena runtime)")
    p.add_argument("--proxy", required=True)
    p.add_argument("--worker-id", required=True)
    p.set_defaults(fn=cmd_worker)

    args = parser.parse_args(argv)
    args.fn(args)


if __name__ == "__main__":
    main()
