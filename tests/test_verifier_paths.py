"""Check extraction on real generated scripts and in-memory mutations."""

from pathlib import Path

import pytest

from mrrobo.harbor.agentic_tasks import generate
from verification.scorers import operations

INSPECT = Path(__file__).parents[1] / "harbor/droid/banana_in_bowl/tests/test.sh"
OUTPUT = (("logs", "verifier", "reward.json"),)


def test_inspect_io():
    assert operations(INSPECT, "inspect") == ((("inspect-export", "result.json"),), OUTPUT)


@pytest.mark.parametrize("backend", ["rig-sim", "rig-fake", "rig-real", "rig-direct"])
def test_rig_io_includes_inactive_paths(tmp_path, backend):
    generate(tmp_path, backend)
    script = tmp_path / "tests/test.sh"
    reads = (("rig-export", "result.json"), ("rig-export", "episode.jsonl"))
    assert operations(script, "rig") == (reads, OUTPUT)
    script.write_text(script.read_text().replace('root / "episode.jsonl"', 'root / task'))
    with pytest.raises(ValueError):
        operations(script, "rig")


@pytest.mark.parametrize(("old", "new"), [
    ("python3 -I -S", "python3"),
    ("<<'PYTHON'", "<<PYTHON"),
    ("import json", "import json\nimport os"),
    ("outcome = result", "PYTHON\ntrue\noutcome = result"),
    ("\nPYTHON\n", "\nPYTHON\ntrue\n"),
    ('Path("/inspect-export/result.json")', "Path(key)"),
    ("/inspect-export/result.json", "/inspect-export/../logs/artifacts/result.json"),
    ("read_bytes()", 'open("w")'),
    ("read_bytes()", "read_text()"),
    ("outcome = result", "key = Path\noutcome = result"),
    ("outcome = result", "key = json.load\noutcome = result"),
    ("json.loads", "json.load"),
    ("json.dumps(rewards", "json.dumps(rewards, default=key"),
    ("**rewards}))", "**rewards}), file=key)"),
])
def test_refuse_unknown_scorer_syntax(tmp_path, old, new):
    script = tmp_path / "test.sh"
    src = INSPECT.read_text()
    assert old in src
    script.write_text(src.replace(old, new))
    with pytest.raises(ValueError):
        operations(script, "inspect")


def test_literal_agent_paths_are_extracted_for_lean_to_reject(tmp_path):
    script = tmp_path / "test.sh"
    src = INSPECT.read_text().replace("/inspect-export", "/logs/artifacts")
    script.write_text(src.replace("/logs/verifier", "/logs/artifacts"))
    reads, writes = operations(script, "inspect")
    assert reads == (("logs", "artifacts", "result.json"),)
    assert writes == (("logs", "artifacts", "reward.json"),)
