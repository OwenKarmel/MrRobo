"""Least-privilege defaults shared by the two Harbor task generators."""

import tomllib
from pathlib import Path

import yaml


def offline() -> dict:
    # A fresh dict for each service also avoids YAML references across services.
    return {
        "network_mode": "none",
        "cap_drop": ["ALL"],
        "security_opt": ["no-new-privileges:true"],
    }


def camera_environment() -> dict:
    keys = [f"RIG_{kind}_{i}" for kind in ("ID", "PATH") for i in (0, 2, 4)]
    return {key: "${" + key + ":-}" for key in keys}


def write_verifier(directory: Path, script: str) -> None:
    """Harbor 0.30 expects the separate verifier image to contain its own tests."""
    directory.mkdir(exist_ok=True)
    test = directory / "test.sh"
    test.write_text(script)
    test.chmod(0o755)
    (directory / "Dockerfile").write_text(
        "FROM python:3.12-slim-bookworm\nCOPY test.sh /tests/test.sh\nRUN chmod +x /tests/test.sh\n"
    )
    (directory / "docker-compose.yaml").write_text(yaml.safe_dump({"services": {"main": offline()}}))


def require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def validate(task: Path) -> str:
    """Admit only known task topologies. Host overrides are outside this check.

    The proof separately reads the *merged* Harbor and task definitions, and
    checks the resulting privileges, mounts, network and evidence paths.
    """
    config = tomllib.loads((task / "task.toml").read_text())
    require(set(config) == {"schema_version", "metadata", "agent", "environment", "verifier", "artifacts"},
            "unexpected task sections")
    require(config["schema_version"] == "1.4", "unsupported task schema")
    tags = config["metadata"]["tags"]
    modes = set(tags) & {"inspect-robots", "rig-sim", "rig-fake", "rig-real", "rig-direct"}
    require(len(modes) == 1, "expected one MrRobo profile")
    mode = modes.pop()
    inspect = mode == "inspect-robots"
    hardware = mode in ("rig-real", "rig-direct")
    virtual = mode in ("rig-fake", "rig-sim")
    worker = "inspect" if inspect else "rig"

    env = config["environment"]
    require(set(env) <= {"gpus", "healthcheck", "build_timeout_sec", "cpus", "memory_mb"}
            and env.get("gpus") == 0, "unexpected agent resources")
    require(set(config["agent"]) == {"timeout_sec"}, "unexpected agent settings")
    verifier = config["verifier"]
    require(set(verifier) <= {"environment_mode", "environment", "timeout_sec", "collect"}
            and verifier.get("environment_mode") == "separate"
            and verifier.get("environment") == {"gpus": 0}, "expected separate offline verifier")
    require(config["artifacts"] == [{"service": worker, "source": f"/{worker}-export"}],
            "verifier evidence must come from the trusted service")
    hook = "python -I -S /srv/collect.py" if hardware else "python -m mrrobo.rigd collect"
    expected = [] if inspect else [{"service": worker, "command": hook, "timeout_sec": 390 if hardware else 90}]
    require(verifier.get("collect", []) == expected, "unexpected collector")
    check = yaml.safe_load((task / "tests/docker-compose.yaml").read_text())
    require(check == {"services": {"main": offline()}}, "unexpected verifier topology")

    compose = yaml.safe_load((task / "environment/docker-compose.yaml").read_text())
    services = {"main", worker, "bus"} if virtual else {"main", worker}
    require(set(compose) <= {"services", "volumes"} and set(compose["services"]) == services,
            "unexpected service or Compose option")
    main, server = (compose["services"][k] for k in ("main", worker))
    require(all(server.get(k) == v for k, v in offline().items()), "worker must run offline")
    require(set(server) <= {"network_mode", "security_opt", "cap_drop", "build", "command",
                            "devices", "volumes", "environment", "deploy", "shm_size", "depends_on", "labels"},
            "unexpected worker option")
    require(server.get("depends_on", []) == (["bus"] if virtual else []), "unexpected worker dependencies")
    expected_main = offline()
    if not hardware:
        expected_main["depends_on"] = [worker]
    if inspect:
        require(server["volumes"] == ["policy:/policy"], "unexpected Inspect mount")
    elif hardware:
        from mrrobo.rigd.scene import valid_task_name

        require(valid_task_name(config["metadata"].get("rig_task")), "missing hardware task")
        require(server["volumes"] == ["${RIG_COLLECT_DIR:?}:/run/rigd:ro"], "unexpected collector mount")
    else:
        helper = compose["services"]["bus"]
        require(helper == {
            **offline(), "build": {"context": "${CONTEXT_DIR}/bus"}, "cap_add": ["NET_ADMIN"],
            "command": ["python", "-I", "/srv/bus.py", "provide"], "volumes": ["bus:/bus"],
        }, "unexpected bus helper")
        expected_main["network_mode"] = "service:bus"
        expected_main["depends_on"] = ["bus", "rig"]
        mounts = ["${RIG_LOG:?}:/episodes", "bus:/bus:ro"]
        if "cameras" in compose.get("volumes", {}):
            mounts.append("cameras:/cameras")
        require(server["volumes"] == mounts, "unexpected Rigd mount")
    shared = "policy" if inspect else "cameras" if "cameras" in compose.get("volumes", {}) else None
    volumes = {"bus": {}} if virtual else {}
    if shared:
        volumes[shared] = {}
        expected_main["volumes"] = [f"{shared}:/{shared}:ro"]
    require(compose.get("volumes", {}) == volumes, "shared volumes must be project-local")
    if not inspect and ("devices" in main or shared):
        expected_main["environment"] = camera_environment()
        if shared:
            require(mode == "rig-sim", "unexpected camera volume")
            expected_main["environment"]["RIG_MJPEG_DEVICES"] = "1"
        else:
            expected_main["devices"] = [
                f"${{RIG_CAM_{name}:?}}:/dev/video{2 * i}:rw" for i, name in enumerate(("TOP", "LEFT", "RIGHT"))
            ]
    label = {"mrrobo.trial": "${RIG_TRIAL:?}"}
    if "devices" in expected_main:
        expected_main["labels"] = label
    require(server.get("labels") == (label if "devices" in expected_main and not hardware else None),
            "unexpected worker labels")
    require(main == expected_main, "unexpected agent grants")
    return mode


if __name__ == "__main__":
    import sys

    from mrrobo.harbor.recipes import verify_sources

    print(verify_sources(Path(sys.argv[1])))
