"""Regression controls on the files actually used by Harbor."""

from pathlib import Path

import pytest
import yaml

from mrrobo.harbor.agentic_tasks import generate
from mrrobo.harbor.droid_tasks import harborize
from mrrobo.harbor.isolation import validate
from mrrobo.harbor.recipes import verify_sources

SCENE = Path(__file__).parents[1] / "harbor/droid/banana_in_bowl"


@pytest.fixture
def task(tmp_path):
    return harborize(SCENE, tmp_path / "task", "worker:latest")


@pytest.mark.parametrize(
    "extra",
    [
        {"network_mode": "host"},
        {"cap_drop": []},
        {"cap_add": ["NET_ADMIN"]},
        {"security_opt": []},
        {"privileged": True},
        {"pid": "host"},
        {"ipc": "host"},
        {"volumes": ["policy:/policy"]},
        {"volumes": ["policy:/policy:ro", "/private:/private:ro"]},
        {"environment": {"RIG_ADMIN_TOKEN": "placeholder"}},
        {"devices": ["/dev/other"]},
        {"ports": ["7400"]},
    ],
)
def test_agent_grants(task, extra):
    path = task / "environment/docker-compose.yaml"
    compose = yaml.safe_load(path.read_bytes())
    compose["services"]["main"].update(extra)
    path.write_text(yaml.safe_dump(compose))
    with pytest.raises(ValueError, match="agent grants"):
        validate(task)


@pytest.mark.parametrize(
    ("option", "value"), [("external", True), ("name", "other_trial")]
)
def test_trial_local_volume(task, option, value):
    path = task / "environment/docker-compose.yaml"
    compose = yaml.safe_load(path.read_bytes())
    compose["volumes"]["policy"][option] = value
    path.write_text(yaml.safe_dump(compose))
    with pytest.raises(ValueError, match="project-local"):
        validate(task)


@pytest.mark.parametrize(
    ("old", "new"),
    [
        ('service = "inspect"', 'service = "main"'),
        ("/inspect-export", "/logs/artifacts"),
        ('environment_mode = "separate"', 'environment_mode = "shared"'),
        ("python3 -I -S /opt/preflight.py inspect-robots none", "true"),
        ("gpus = 0", "gpus = 1"),
    ],
)
def test_verifier_and_startup_authority(task, old, new):
    path = task / "task.toml"
    path.write_text(path.read_text().replace(old, new))
    with pytest.raises(ValueError):
        verify_sources(task)


@pytest.mark.parametrize(
    "file",
    ["tests/test.sh", "tests/Dockerfile", "environment/Dockerfile.inspect", "environment/Dockerfile",
     "environment/docker-compose.yaml", "tests/docker-compose.yaml", "environment/.env", "environment/preflight.py", ".env"],
)
def test_recipe_drift(task, file):
    assert verify_sources(task) == "inspect-robots"
    with (task / file).open("a") as out:
        out.write("\n# stale recipe\n")
    with pytest.raises(ValueError):
        verify_sources(task)


@pytest.mark.parametrize(
    ("mode", "copied"),
    [
        ("rig-fake", "src/mrrobo/rigd/wire.py"),
        ("rig-sim", "src/mrrobo/rigd/endpoints.py"),
        ("rig-real", "collect.py"),
        ("rig-direct", "Dockerfile"),
    ],
)
def test_stale_rig_service(tmp_path, mode, copied):
    generate(tmp_path, mode)
    assert verify_sources(tmp_path) == mode
    with (tmp_path / "environment/rig" / copied).open("a") as out:
        out.write("# another revision\n")
    with pytest.raises(ValueError, match="stale task"):
        verify_sources(tmp_path)


def test_check_preserves_untrusted_solution_boundary(task):
    (task / "solution/solve.sh").write_text("exit 0\n")
    assert verify_sources(task) == "inspect-robots"
    (task / "tests/link").symlink_to("../solution/solve.sh")
    with pytest.raises(ValueError, match="link"):
        verify_sources(task)
