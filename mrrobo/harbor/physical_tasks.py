"""Host-only starter prompts and Inspect configuration for the physical bench."""

from pathlib import Path
from tempfile import TemporaryDirectory

from mrrobo.embodiments.scene_spec import SceneSpec

# Visible outcomes in vr-leader-bench recordings. No recording data goes to workers.
PROMPTS = {
    # 20261223T213153.533008Z
    "lift-tube": "Lift the green-capped tube completely clear of the green rack and hold it upright.",
    "uncap-tube": "Remove the green cap from the tube. Leave the open tube upright in the green rack and the cap on the table.",
    # 20261227T210045.251679Z
    "uncap-bottle": "Remove the orange cap from the clear bottle. Leave the bottle upright and the cap on the table beside it.",
    # 20261227T211018.309481Z
    "replace-bottle-cap": "Pick up the loose orange cap and place it on the mouth of the upright clear bottle. Release the cap so it stays in place.",
}


def initialize(root: Path) -> Path | None:
    """Publish the complete starter set once. Never overwrite operator edits."""
    from .agentic_tasks import generate

    if not root.exists() or not any(root.iterdir()):
        root.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=root.parent) as tmp:
            draft = Path(tmp) / "physical"
            for name, prompt in PROMPTS.items():
                generate(draft / name, "rig-real", name, instruction=prompt)
            try:
                draft.rename(root)
            except OSError:
                if not root.is_dir():
                    raise
    return next((p.parent for p in sorted(root.glob("*/task.toml"))), None)


def inspect_scene(task: Path) -> SceneSpec:
    from .physical_prompt import task_text
    from .recipes import verify_sources

    if verify_sources(task) != "rig-real":
        raise ValueError("Expected a guarded physical task")
    prompt = task_text((task / "instruction.md").read_text()).strip()
    if not prompt:
        raise ValueError("Missing physical instructions")
    return SceneSpec(
        task_name=task.name,
        instruction=prompt,
        arena_env="physical",
        arena_args=(),
        goals=(),
        embodiment="mrrobo_rebot_real",
        control_hz=15.0,
        max_env_steps=750,
    )
